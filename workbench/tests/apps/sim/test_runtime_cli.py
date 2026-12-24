from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import elesim_sim.runtime as runtime
from elesim_sim.config import load_app_config
from elesim_sim.main import _configure_gpu_render_environment, _configure_video_encoder_environment


REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "payload").is_dir())
CONFIG_ROOT = REPO_ROOT / "payload" / "config" / "sim"


@pytest.mark.parametrize("value", [None, "", "  "])
@pytest.mark.parametrize("use_gpu,expected", [(True, "auto"), (False, "cpu")])
def test_empty_compose_encoder_override_uses_sim_backend(monkeypatch, value, use_gpu, expected):
    monkeypatch.setattr(os, "environ", os.environ.copy())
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
    monkeypatch.setattr(os, "environ", os.environ.copy())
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
    monkeypatch.delenv("GALLIUM_DRIVER", raising=False)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("EGL_DEVICE_ID", raising=False)

    _configure_gpu_render_environment(use_gpu=True, viewer=True)

    assert "PYOPENGL_PLATFORM" not in os.environ
    assert "EGL_DEVICE_ID" not in os.environ


def test_macos_gpu_render_leaves_egl_unset(monkeypatch) -> None:
    monkeypatch.setattr(os, "environ", os.environ.copy())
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


@pytest.mark.parametrize("mode,mirror,warm_armature", [
    ("pympc", False, True), ("convex_mpc", False, True),
    ("pympc", True, False), ("raibert", False, False),
])
def test_go2_warmup_uses_configured_leg_joints_only(monkeypatch, mode, mirror, warm_armature):
    entity = Mock()
    dofs = [8, 9, 10, 14, 15, 16, 3, 4, 5, 18, 19, 20]
    pose = np.linspace(-1., 1., 12)
    kin = SimpleNamespace(all_leg_dof_idx=dofs, stand_q=pose)
    monkeypatch.setattr(runtime.Go2KinematicsModel, "from_entity", lambda obj: kin)
    config = SimpleNamespace(mode=mode, mirror_from_host=mirror, mpc_joint_armature=0.037)
    runtime._warm_go2_startup(entity, config)
    entity.set_dofs_position.assert_called_once_with(pose, dofs_idx_local=dofs)
    entity.control_dofs_position.assert_called_once_with(pose, dofs_idx_local=dofs)
    if warm_armature:
        entity.set_dofs_armature.assert_called_once()
        args, kwargs = entity.set_dofs_armature.call_args
        np.testing.assert_array_equal(args[0], np.full(12, 0.037))
        assert kwargs == {"dofs_idx_local": dofs}
    else:
        entity.set_dofs_armature.assert_not_called()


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


@pytest.mark.parametrize("missing", [None, "observer", "hand_eye_preview"])
@pytest.mark.parametrize("gpu,manifest", [(False, ""), (True, ""), (True, "recipe")])
def test_async_runtime_overlaps_controller_and_passes_gate_after_both_frames(monkeypatch, missing, gpu, manifest) -> None:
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
        def allow_scene_build(self):
            captured["order"].append("visual")

        failure = ""

        def wait_ready(self, *, timeout_s) -> bool:
            assert 0 < timeout_s <= 180
            captured["order"].append("worker_ready")
            return True

    class Scene:
        camera_render_worker = None
        hand_eye_enabled = True
        observer_enabled = True

        def configure_camera_render_worker(self, _spec, streams, *, wait, defer_build=False) -> None:
            assert not wait
            assert streams == {"hand_eye_preview": (640, 480), "observer": (640, 480)}
            self.camera_render_worker = Worker()
            captured["order"].append("imports" if defer_build else "visual")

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
            return stream != missing

        def close_frame_dispatchers(self) -> None:
            captured["order"].append("closed")

        def close_camera_publishers(self) -> None:
            captured["order"].append("publishers_closed")

    app = SimpleNamespace(
        state_source=None,
        cfg=SimpleNamespace(
            camera_execution="async_process", use_gpu=gpu, scene_manifest=manifest,
            use_go2=False,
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
                      "submit_hand_eye", "submit_observer", "frame_hand_eye_preview"]
    if gpu and not manifest:
        expected_order.insert(0, "imports")
    if missing != "hand_eye_preview":
        expected_order.append("frame_observer")
    if missing is None:
        runtime.GenesisApp.run(app)
        expected_order += ["gate", "loop", "closed", "publishers_closed"]
    else:
        label = "observer" if missing == "observer" else "hand-eye"
        with pytest.raises(RuntimeError, match=f"initial {label} camera frame unavailable"):
            runtime.GenesisApp.run(app)
        expected_order += ["closed", "publishers_closed"]
    assert captured["urdf_path"] == "/model/robot.urdf"
    assert captured["attach_scene_cameras"] is False
    assert captured["order"] == expected_order


@pytest.mark.parametrize("mode,flag,expected", [
    ("remote", "--viewer", True),
    ("remote", "--no-viewer", False),
    ("pc", "--no-viewer", False),
])
def test_viewer_cli_selects_display_without_disabling_remote_cameras(monkeypatch, mode, flag, expected):
    config = str(CONFIG_ROOT / "config.yaml")
    assert load_app_config(config, mode=mode).sim_config.enable_viewer is (mode == "pc")
    started = []

    class FakeGenesisApp:
        def __init__(self, **kwargs):
            self.cfg = kwargs["cfg"]

        def run(self):
            started.append(self.cfg)

    monkeypatch.setattr(runtime, "GenesisApp", FakeGenesisApp)
    runtime.run_runtime(config_path=config, config_mode=mode, argv=[flag])
    cfg, = started
    assert cfg.enable_viewer is expected
    if mode == "remote":
        assert cfg.sim_camera_enable is True
        assert cfg.sim_observer_camera_enable is True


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

    with pytest.raises(RuntimeError, match="sim target spawn failed: Genesis rejected target morph"):
        runtime.RuntimePrep(app)._spawn_perception_target()


def test_parallel_optimizer_uses_control_parameters_unchanged(monkeypatch):
    import elesim_sim.robot.go2.pympc_jax as jax_mppi

    config = SimpleNamespace(
        mpc_optimization_friction=0.42, mpc_fz_max_n=185.0,
        mpc_gpu_samples=1024, mpc_gpu_iterations=3, mpc_gpu_seed=73,
    )
    monkeypatch.setattr(jax_mppi, "JaxMppiSolver", lambda **kwargs: kwargs)
    assert runtime._prepare_mppi(config) == dict(
        horizon=12, dt=0.02, friction=0.42, max_normal_force_n=185.0,
        samples=1024, iterations=3, seed=73,
    )


@pytest.mark.parametrize("fails", [True, False])
def test_parallel_optimizer_handoff_respects_startup_barrier(monkeypatch, fails):
    from threading import Event

    started = Event()
    release = Event()
    solver = object()
    events = []

    def prepare(cfg):
        started.set()
        assert release.wait(3)
        if fails:
            raise RuntimeError("optimizer failed")
        return solver

    def init(self, path, *, before_build, after_scene_build, attach_scene_cameras):
        assert not started.is_set()
        before_build(None)
        assert started.wait(3)
        assert not attach_scene_cameras
        after_scene_build()
        release.set()
        assert self.optimizer_factory() is solver
        raise RuntimeError("stop after handoff")

    monkeypatch.setattr(runtime, "_prepare_mppi", prepare)
    monkeypatch.setattr(runtime.RuntimePrep, "init_genesis", init)
    monkeypatch.setattr(runtime.RuntimePrep, "camera_render_spec", lambda *_: object())
    monkeypatch.setattr(runtime.AssetProcessor, "prepare_assets", lambda *_: "robot.urdf")
    app = SimpleNamespace(
        state_source=None,
        cfg=SimpleNamespace(
            camera_execution="async_process", use_gpu=True, use_go2=True,
            sim_camera_enable=False, sim_observer_camera_enable=True,
            sim_observer_camera_width=640, sim_observer_camera_height=480,
            scene_manifest="",
        ),
        go2_locomotion_config=SimpleNamespace(
            mirror_from_host=False, mode="pympc", mpc_solver_backend="jax_mppi",
        ),
        sim_scene=SimpleNamespace(
            configure_camera_render_worker=lambda *a, **kw: events.append("imports"),
            camera_render_worker=SimpleNamespace(allow_scene_build=lambda: events.append("build")),
            close_frame_dispatchers=lambda: events.append("dispatch closed"),
            close_camera_publishers=lambda: events.append("worker closed"),
        ),
        runtime_ready_event=SimpleNamespace(set=lambda: pytest.fail("premature readiness")),
    )
    with pytest.raises(RuntimeError, match="optimizer failed" if fails else "stop after handoff"):
        runtime.GenesisApp.run(app)
    assert events == ["imports", "build", "dispatch closed", "worker closed"]


@pytest.mark.parametrize("viewer,platform", [(True, "glx"), (False, "egl")])
def test_wslg_render_context_matches_window_type(monkeypatch, viewer, platform):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("GALLIUM_DRIVER", "d3d12")
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    _configure_gpu_render_environment(use_gpu=True, viewer=viewer)
    assert os.environ["PYOPENGL_PLATFORM"] == platform
    monkeypatch.setenv("PYOPENGL_PLATFORM", "explicit")
    _configure_gpu_render_environment(use_gpu=True, viewer=viewer)
    assert os.environ["PYOPENGL_PLATFORM"] == "explicit"


@pytest.mark.parametrize("override", [None, "3"])
def test_spawn_entry_point_is_light_and_parent_respects_blas_override(override):
    import subprocess

    env = os.environ.copy()
    env.pop("OPENBLAS_NUM_THREADS", None)
    if override:
        env["OPENBLAS_NUM_THREADS"] = override
    subprocess.run(
        [sys.executable, "-c", """
import os, sys
from elesim_sim import main
assert 'elesim_sim.endpoint' not in sys.modules
assert 'elesim_sim.vision.webrtc' not in sys.modules
assert 'elesim_sim.runtime' not in sys.modules
from unittest.mock import patch
with patch.object(main, '_run'), patch('elesim_protocol.tracing.configure_tracing'), patch('elesim_protocol.tracing.shutdown_tracing'):
    main.main()
assert os.environ['OPENBLAS_NUM_THREADS'] == sys.argv[1]
""", override or "1"],
        env=env, check=True, timeout=15,
    )
