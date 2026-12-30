#!/usr/bin/env python3
"""Genesis Sim with direct ROS 2/DDS control and WebRTC video."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from elesim_sim.shutdown import graceful_sigterm

if TYPE_CHECKING:
    from elesim_protocol import MediaStreamDescriptor


def _default_config_root() -> Path:
    for root in Path(__file__).resolve().parents:
        candidate = root / "payload/config/sim"
        if candidate.is_dir():
            return candidate
    return Path("/opt/elesim/config")


_CONFIG_ROOT = _default_config_root()


def _configure_video_encoder_environment(*, use_gpu: bool) -> None:
    # Compose emits an empty value for an unset override. Respect intentional
    # selections while making the default follow the actual Sim backend.
    if not os.environ.get("ELESIM_WEBRTC_ENCODER", "").strip():
        os.environ["ELESIM_WEBRTC_ENCODER"] = "auto" if use_gpu else "cpu"


def _configure_gpu_render_environment(*, use_gpu: bool, viewer: bool) -> None:
    """Keep headless OpenGL and CUDA on the operator-selected GPU."""

    if not bool(use_gpu):
        return
    # macOS renders through Metal/CGL.  There is no CUDA device order to pin
    # and no EGL library to load, so forcing PYOPENGL_PLATFORM=egl below would
    # only make pyrender fail to import.
    if sys.platform == "darwin":
        return
    # Make numeric CUDA indices match the PCI/nvidia-smi order.  General
    # inherit-mode exposes every GPU and narrows CUDA with this variable.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if bool(viewer):
        if os.environ.get("GALLIUM_DRIVER") == "d3d12":
            os.environ.setdefault("PYOPENGL_PLATFORM", "glx")
        return
    # Headless pyrender must use EGL.  Otherwise DISPLAY can select a separate
    # graphics GPU and every camera render crosses the device boundary.
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if os.environ.get("GALLIUM_DRIVER") == "d3d12":
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible.isdecimal() and "," not in visible:
        # CUDA_VISIBLE_DEVICES is a host-facing selection, but CUDA and EGL
        # enumerate the selected devices again inside the container.  When a
        # single host GPU (for example ``2``) is exposed, it is device 0 in
        # that namespace; passing the host index to EGL makes it reject a
        # valid one-GPU allocation as "Invalid device ID".
        os.environ.setdefault("EGL_DEVICE_ID", "0")


def _rgbd_descriptor(
    *,
    topic: str,
    secure: bool,
    format: str = "",
) -> MediaStreamDescriptor:
    from elesim_protocol import (
        MEDIA_KIND_RGBD, MEDIA_SECURITY_DDS, MEDIA_SECURITY_NONE, MEDIA_TRANSPORT_DDS,
        MediaStreamDescriptor,
    )

    return MediaStreamDescriptor(
        transport=MEDIA_TRANSPORT_DDS,
        media_kind=MEDIA_KIND_RGBD,
        endpoint=str(topic),
        security=MEDIA_SECURITY_DDS if secure else MEDIA_SECURITY_NONE,
        format=str(format),
    )


def _webrtc_descriptor(endpoint_id: str, stream: str) -> MediaStreamDescriptor:
    from elesim_protocol import (
        MEDIA_KIND_RGB, MEDIA_SECURITY_DTLS_SRTP, MEDIA_TRANSPORT_WEBRTC, MediaStreamDescriptor,
    )

    return MediaStreamDescriptor(
        transport=MEDIA_TRANSPORT_WEBRTC,
        media_kind=MEDIA_KIND_RGB,
        endpoint=f"webrtc://{endpoint_id}/{stream}",
        security=MEDIA_SECURITY_DTLS_SRTP,
    )


def exhibition_scene(bundle, role):
    from dataclasses import replace
    from elesim_protocol.exhibition import motion_target

    mirror = "" if motion_target(role.dds.system_id) == "sim-default" else "robot-go2"
    if role.mirror_robot_id and role.mirror_robot_id != mirror:
        raise ValueError("Configured mirror conflicts with the D100 instance")
    locomotion = replace(bundle.go2_locomotion_config, mirror_from_host=bool(mirror), home_gait_enabled=False)
    return replace(bundle, go2_locomotion_config=locomotion), replace(role, mirror_robot_id=mirror)


def _run() -> None:
    startup_begin = time.perf_counter()
    from elesim_sim.config import load_app_config, load_runtime_role_config
    from elesim_sim.control_state import SimulationStateSource
    from elesim_sim.endpoint import SimEndpoint
    from elesim_sim.model_bundle import resolve_camera_profile_bundle
    from elesim_sim.media import (
        MediaWorkerClient,
        MediaWorkerUnavailable,
        VideoStreamSpec,
    )
    from elesim_sim.simulation.operator_control import SimulationOperatorMailbox
    from elesim_sim.simulation.mock_objects import MockObjectCatalog, resolve_mock_object_catalog_root
    from elesim_sim.simulation.mock_object_state import MockObjectState
    from elesim_sim.telemetry import RuntimeTelemetry
    from elesim_sim.turn import load_turn_credential_provider
    from elesim_sim.vision.frame_hub import FrameHub

    parser = argparse.ArgumentParser(description="EleSim distributed Genesis agent")
    parser.add_argument("--config", default=str(_CONFIG_ROOT / "config.yaml"))
    parser.add_argument("--mode", default="remote", help="select a profile from the application YAML")
    parser.add_argument("--runtime-config", default=str(_CONFIG_ROOT / "runtime.yaml"))
    parser.add_argument("--model-bundle", default="")
    parser.add_argument("--id", default="")
    args, sim_args = parser.parse_known_args()

    bundle = load_app_config(args.config, mode=args.mode)
    role = load_runtime_role_config(args.runtime_config)
    if role.role != "sim":
        raise ValueError(f"runtime role must be sim, got {role.role!r}")
    endpoint_id = str(args.id).strip() or role.endpoint_id
    bundle, role = exhibition_scene(bundle, role)
    sim_only = not role.mirror_robot_id
    if (endpoint_id != "sim-default" or "--viewer" in sim_args or bundle.sim_config.enable_viewer
            or not bundle.sim_config.sim_camera_enable or not bundle.sim_config.sim_observer_camera_enable
            or bundle.sim_config.hug_cylinder_mm != 100):
        parser.error("D100 requires sim-default, remote cameras and the 100 mm cylinder")
    turn_provider = load_turn_credential_provider(role.turn)

    # aiortc defaults to software libx264.  Tie the media-worker default to
    # the same Sim backend policy while still allowing an explicit operator
    # override through ELESIM_WEBRTC_ENCODER.
    _configure_video_encoder_environment(
        use_gpu=bool(bundle.sim_config.use_gpu) and "--cpu" not in sim_args,
    )

    _configure_gpu_render_environment(
        use_gpu=bool(bundle.sim_config.use_gpu) and "--cpu" not in sim_args,
        viewer="--no-viewer" not in sim_args and (
            "--viewer" in sim_args or bundle.sim_config.enable_viewer
        ),
    )

    development_rebuild = os.environ.get("ELESIM_SIM_DEV_REBUILD", "").strip() == "1"
    model_bundle = ""
    if not development_rebuild:
        model_bundle = str(
            resolve_camera_profile_bundle(
                bundle.sim_config.camera_profile,
                args.model_bundle or None,
            )
        )

    frame_hub = FrameHub(("rgbd", "observer", "hand_eye_preview"))
    operator_mailbox = SimulationOperatorMailbox(max_pending=128)
    video_specs: dict[str, VideoStreamSpec] = {}
    if bool(bundle.sim_config.sim_observer_camera_enable):
        video_specs["observer"] = VideoStreamSpec(
            name="observer",
            fps=float(bundle.sim_config.sim_observer_camera_max_hz),
            width=int(bundle.sim_config.sim_observer_camera_width),
            height=int(bundle.sim_config.sim_observer_camera_height),
        )
    if bool(bundle.sim_config.sim_camera_enable):
        video_specs["hand_eye_preview"] = VideoStreamSpec(
            name="hand_eye_preview",
            fps=float(bundle.sim_config.sim_camera_max_hz),
            width=int(bundle.sim_config.sim_camera_width),
            height=int(bundle.sim_config.sim_camera_height),
        )

    media: MediaWorkerClient | None = None
    # The worker checks aiortc and PyAV before reporting ready.
    if video_specs:
        try:
            media = MediaWorkerClient(video_specs)
            media.start()
        except MediaWorkerUnavailable as exc:
            print(f"[sim-media] WebRTC worker unavailable; RGB-D remains enabled: {exc}")
            media = None
    print(f"[sim-startup] config and media setup={time.perf_counter() - startup_begin:.2f}s",
          flush=True)

    streams: dict[str, MediaStreamDescriptor] = {}
    # Keep these defined even when the optional hand-eye camera is disabled;
    # runtime construction should not depend on that feature flag's branch.
    rgbd_topic = ""
    rgbd_format = "raw-rgbd-v1"
    if bool(bundle.sim_config.sim_camera_enable):
        rgbd_runtime_topic = str(role.streams.get("rgbd_topic", "")).strip()
        rgbd_section = dict(getattr(role, "rgbd", {}) or {})
        rgbd_wire = rgbd_section.get("wire", {})
        if not isinstance(rgbd_wire, dict):
            raise ValueError("runtime rgbd.wire must be an object")
        rgbd_broker_topic = str(rgbd_wire.get("topic", "")).strip()
        rgbd_topic = rgbd_runtime_topic or rgbd_broker_topic
        rgbd_format = str(rgbd_wire.get("format", "raw-rgbd-v1")).strip().lower()
        if rgbd_format not in {"raw-rgbd-v1", "encoded-rgbd-v1"}:
            raise ValueError(f"runtime rgbd.wire.format is unsupported: {rgbd_format!r}")
        if not rgbd_topic:
            raise ValueError(
                "runtime.streams.rgbd_topic is required when the hand-eye camera is enabled"
            )
        streams["rgbd"] = _rgbd_descriptor(
            topic=rgbd_topic,
            secure=role.dds.security_profile == "sros2",
            format=rgbd_format,
        )
    if media is not None:
        for stream in video_specs:
            streams[stream] = _webrtc_descriptor(endpoint_id, stream)

    mock_object_state = MockObjectState(
        MockObjectCatalog(resolve_mock_object_catalog_root(_CONFIG_ROOT), hug_cylinder_mm=bundle.sim_config.hug_cylinder_mm)
    )
    clearance = None
    if (model_bundle and bundle.sim_config.use_go2 and not bundle.go2_locomotion_config.mirror_from_host
            and bundle.sim_config.camera_profile == "zed_mini"):
        from elesim_sim.simulation.arm_clearance import ArmClearance
        model = Path(model_bundle).parents[1] / "planning" / "zed-mini"
        clearance = ArmClearance(model, bundle.spawn_config, assembly=Path(model_bundle))
    state_type = SimulationStateSource
    if sim_only:
        from .demo import DemoSimState
        if clearance is None:
            parser.error("Sim-only requires a verified ZED Mini arm clearance model")
        state_type = DemoSimState
    state = state_type(bundle.mapping_config, mock_object_state=mock_object_state,
                                  arm_clearance=clearance,
                                  home_gait_enabled=bundle.go2_locomotion_config.home_gait_enabled,
                                  linear_velocity_enabled=bundle.sim_config.arm_control_mode in {"ideal", "position"})
    runtime_ready_event = threading.Event()

    def simulation_session_ready() -> tuple[bool, str]:
        if not runtime_ready_event.is_set():
            return False, "scene is still building"
        if media is not None and not media.ready:
            return False, media.failure or "media worker is not ready"
        return True, "ready"

    endpoint = SimEndpoint(
        endpoint_id=endpoint_id,
        state=state,
        streams=streams,
        settings=role.dds,
        mirror_robot_id=role.mirror_robot_id,
        operator_mailbox=operator_mailbox,
        webrtc_offer_handler=None if media is None else media.accept_offer,
        webrtc_session_close_handler=None if media is None else media.close_session,
        simulation_session_ready_provider=simulation_session_ready,
        turn_credential_provider=turn_provider,
        demo=True,
        scene_rebuild_enabled=False,
    )
    telemetry = RuntimeTelemetry(endpoint.publish_telemetry)
    try:
        dds_begin = time.perf_counter()
        endpoint.start()
        if endpoint.peer_identity is None:
            raise RuntimeError("sim DDS endpoint did not establish a boot identity")
        print(f"[sim-startup] DDS endpoint start={time.perf_counter() - dds_begin:.2f}s", flush=True)
        runtime_import_begin = time.perf_counter()
        from elesim_sim.vision.sim_camera.async_worker import start_camera_imports

        start_camera_imports(bundle.sim_config, sim_args)
        from elesim_sim.runtime import run_runtime

        print(f"[sim-startup] Genesis runtime import={time.perf_counter() - runtime_import_begin:.2f}s",
              flush=True)
        run_runtime(
            config_path=args.config,
            config_mode=args.mode,
            exhibition_bundle=bundle,
            argv=sim_args,
            model_bundle=model_bundle,
            state_source=state,
            feedback_publisher=telemetry,
            frame_hub=frame_hub,
            video_mailboxes=None if media is None else media.mailboxes,
            operator_mailbox=operator_mailbox,
            simulation_status_publisher=endpoint.publish_simulation_status,
            dds_settings=role.dds,
            rgbd_topic=rgbd_topic,
            rgbd_wire_format=rgbd_format,
            rgbd_endpoint_id=endpoint_id,
            rgbd_boot_id=endpoint.peer_identity.boot_id,
            runtime_ready_event=runtime_ready_event,
            mock_object_state=mock_object_state,
        )
    finally:
        endpoint.close()
        if media is not None:
            media.close()


@graceful_sigterm()
def main() -> None:
    # Spawn imports this entry point in every child. Keep parent-only imports
    # local, and set the inherited BLAS policy before NumPy starts its pool.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from elesim_protocol.tracing import configure_tracing, shutdown_tracing, span

    configure_tracing("elesim-sim-agent", local_log=True)
    try:
        with span(
            "elesim_sim.main.main",
            attributes={
                "code.function.name": "elesim_sim.main.main",
                "elesim.flow.id": "sim.lifecycle",
            },
        ):
            _run()
    finally:
        shutdown_tracing()


if __name__ == "__main__":
    main()
