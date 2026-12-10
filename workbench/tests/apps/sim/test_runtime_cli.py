from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import elesim_sim.runtime as runtime
from elesim_sim.config import load_app_config
from elesim_sim.main import _configure_gpu_render_environment, _configure_video_encoder_environment


REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "payload").is_dir())
CONFIG_ROOT = REPO_ROOT / "payload" / "config" / "sim"


@pytest.mark.parametrize("value", [None, "", "  "])
@pytest.mark.parametrize("use_gpu,expected", [(True, "auto"), (False, "cpu")])
def test_empty_compose_encoder_override_uses_sim_backend(monkeypatch, value, use_gpu, expected):
    if value is None:
        monkeypatch.delenv("ELESIM_WEBRTC_ENCODER", raising=False)
    else:
        monkeypatch.setenv("ELESIM_WEBRTC_ENCODER", value)
    _configure_video_encoder_environment(use_gpu=use_gpu)
    assert os.environ["ELESIM_WEBRTC_ENCODER"] == expected


@pytest.mark.parametrize("value", ["cpu", "nvenc"])
def test_explicit_encoder_override_is_preserved(monkeypatch, value):
    monkeypatch.setenv("ELESIM_WEBRTC_ENCODER", value)
    _configure_video_encoder_environment(use_gpu=True)
    assert os.environ["ELESIM_WEBRTC_ENCODER"] == value


def test_headless_gpu_render_remaps_single_selected_device_for_egl(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("EGL_DEVICE_ID", raising=False)

    _configure_gpu_render_environment(use_gpu=True, viewer=False)

    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert os.environ["PYOPENGL_PLATFORM"] == "egl"
    assert os.environ["EGL_DEVICE_ID"] == "0"


def test_viewer_does_not_force_headless_egl(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("EGL_DEVICE_ID", raising=False)

    _configure_gpu_render_environment(use_gpu=True, viewer=True)

    assert "PYOPENGL_PLATFORM" not in os.environ
    assert "EGL_DEVICE_ID" not in os.environ


def test_macos_gpu_render_leaves_egl_unset(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("EGL_DEVICE_ID", raising=False)

    _configure_gpu_render_environment(use_gpu=True, viewer=False)

    assert "PYOPENGL_PLATFORM" not in os.environ
    assert "EGL_DEVICE_ID" not in os.environ
    assert "CUDA_DEVICE_ORDER" not in os.environ


@pytest.mark.parametrize("use_gpu", [False, True])
@pytest.mark.parametrize("performance_mode", [False, True])
def test_genesis_static_arrays_require_explicit_gpu_opt_in(monkeypatch, use_gpu, performance_mode) -> None:
    captured = {}

    class InitObserved(Exception):
        pass

    def observe_init(**kwargs) -> None:
        captured.update(kwargs)
        raise InitObserved

    monkeypatch.setattr(runtime.gs, "init", observe_init)
    app = SimpleNamespace(cfg=SimpleNamespace(
        use_go2=False, use_gpu=use_gpu, genesis_performance_mode=performance_mode,
    ))

    with pytest.raises(InitObserved):
        runtime.RuntimePrep(app).init_genesis("")

    assert captured["backend"] is (runtime.gs.gpu if use_gpu else runtime.gs.cpu)
    assert captured["logging_level"] == "warning"
    assert captured["performance_mode"] is (use_gpu and performance_mode)


def test_physics_morph_preserves_named_fixed_links_without_deprecated_ik_option(
    monkeypatch,
) -> None:
    captured = {}

    class Morphs:
        @staticmethod
        def URDF(**kwargs):
            captured.update(kwargs)
            return object()

    monkeypatch.setattr(runtime, "gs", SimpleNamespace(morphs=Morphs()))

    runtime._make_urdf_morph(
        "/model/robot.urdf",
        (0.0, 0.0, 0.32),
        (0.0, 0.0, 0.0),
        fixed=False,
        merge_fixed_links=False,
    )

    assert "requires_jac_and_IK" not in captured
    assert captured["merge_fixed_links"] is False


@pytest.mark.parametrize("observer_available", [True, False])
def test_async_runtime_overlaps_controller_and_passes_gate_after_both_frames(monkeypatch, observer_available) -> None:
    captured = {"order": []}

    class FakeAssetProcessor:
        def __init__(self, _app) -> None:
            pass

        def prepare_assets(self) -> str:
            return "/model/robot.urdf"

    class FakeRuntimePrep:
        def __init__(self, _app) -> None:
            pass

        def camera_render_spec(self, urdf_path: str):
            assert urdf_path == "/model/robot.urdf"
            return object()

        def init_genesis(self, urdf_path: str, *, attach_scene_cameras: bool, after_scene_build) -> None:
            captured["urdf_path"] = urdf_path
            captured["attach_scene_cameras"] = attach_scene_cameras
            captured["order"].append("physics")
            after_scene_build()
            captured["order"].append("controller")

    class Worker:
        failure = ""

        def wait_ready(self, *, timeout_s) -> bool:
            assert 0 < timeout_s <= 180
            captured["order"].append("worker_ready")
            return True

    class Scene:
        camera_render_worker = None
        hand_eye_enabled = True
        observer_enabled = True

        def configure_camera_render_worker(self, _spec, streams, *, wait) -> None:
            assert not wait
            assert streams == {"hand_eye_preview": (640, 480), "observer": (640, 480)}
            self.camera_render_worker = Worker()
            captured["order"].append("visual")

        def configure_frame_dispatchers(self) -> None:
            pass

        def start_frame_dispatchers(self) -> None:
            pass

        def maybe_publish_camera(self, **_kwargs) -> bool:
            captured["order"].append("submit_hand_eye")
            return True

        def maybe_publish_observer_camera(self, **_kwargs) -> bool:
            captured["order"].append("submit_observer")
            return True

        def flush_video_frame(self, stream, *, timeout_s) -> bool:
            assert timeout_s == 30
            captured["order"].append(f"frame_{stream}")
            return stream != "observer" or observer_available

        def close_frame_dispatchers(self) -> None:
            captured["order"].append("closed")

        def close_camera_publishers(self) -> None:
            captured["order"].append("publishers_closed")

    app = SimpleNamespace(
        cfg=SimpleNamespace(
            camera_execution="async_process",
            sim_camera_enable=True,
            hand_eye_config="/config/hand-eye.json",
            sim_observer_camera_enable=True,
            sim_camera_width=640,
            sim_camera_height=480,
            sim_observer_camera_width=640,
            sim_observer_camera_height=480,
            camera_worker_start_timeout_s=180.0,
            sim_camera_max_hz=30,
            sim_camera_rgb=True,
            sim_camera_depth=True,
            sim_observer_camera_max_hz=30,
        ),
        sim_scene=Scene(),
        runtime_ready_event=SimpleNamespace(set=lambda: captured["order"].append("gate")),
    )
    monkeypatch.setattr(runtime, "AssetProcessor", FakeAssetProcessor)
    monkeypatch.setattr(runtime, "RuntimePrep", FakeRuntimePrep)
    monkeypatch.setattr(
        runtime, "SimRuntime",
        lambda _app: SimpleNamespace(run=lambda: captured["order"].append("loop")),
    )

    expected_order = ["physics", "visual", "controller", "worker_ready",
                      "submit_hand_eye", "submit_observer", "frame_hand_eye_preview", "frame_observer"]
    if observer_available:
        runtime.GenesisApp.run(app)
        expected_order += ["gate", "loop", "closed"]
    else:
        with pytest.raises(RuntimeError, match="initial observer camera frame unavailable"):
            runtime.GenesisApp.run(app)
        expected_order += ["closed", "publishers_closed"]
    assert captured["urdf_path"] == "/model/robot.urdf"
    assert captured["attach_scene_cameras"] is False
    assert captured["order"] == expected_order


def test_viewer_flag_overrides_remote_profile(monkeypatch) -> None:
    captured = {}

    class FakeGenesisApp:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self) -> None:
            return None

    monkeypatch.setattr(runtime, "GenesisApp", FakeGenesisApp)
    runtime.run_runtime(
        config_path=str(CONFIG_ROOT / "config.yaml"),
        config_mode="remote",
        argv=["--viewer"],
    )

    remote = load_app_config(str(CONFIG_ROOT / "config.yaml"), mode="remote")
    assert remote.sim_config.enable_viewer is False
    assert captured["cfg"].enable_viewer is True


def test_no_viewer_flag_keeps_remote_profile_headless(monkeypatch) -> None:
    captured = {}

    class FakeGenesisApp:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self) -> None:
            return None

    monkeypatch.setattr(runtime, "GenesisApp", FakeGenesisApp)
    runtime.run_runtime(
        config_path=str(CONFIG_ROOT / "config.yaml"),
        config_mode="remote",
        argv=["--no-viewer"],
    )

    assert captured["cfg"].enable_viewer is False
    assert captured["cfg"].sim_camera_enable is True
    assert captured["cfg"].sim_observer_camera_enable is True


def test_required_sim_target_spawn_failure_is_not_silenced(monkeypatch) -> None:
    class FailingMorphs:
        @staticmethod
        def Sphere(**_kwargs):
            raise ValueError("Genesis rejected target morph")

    fake_genesis = SimpleNamespace(morphs=FailingMorphs())
    monkeypatch.setattr(runtime, "gs", fake_genesis)

    app = SimpleNamespace(
        sim_scene=SimpleNamespace(scene=object()),
        spawn=SimpleNamespace(
            sim_target_xyz=(0.8, 0.0, 0.2),
            sim_target_radius=0.025,
            sim_target_color_rgba=(0.85, 0.15, 0.15, 1.0),
            sim_target_collision=True,
            sim_target_gravity=False,
        ),
    )

    with pytest.raises(RuntimeError, match="sim target spawn failed"):
        runtime.RuntimePrep(app)._spawn_perception_target()
