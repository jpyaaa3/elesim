#!/usr/bin/env python3
"""Jetson-side motor, GO2, sensor and RGB-D endpoint process."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from elesim_protocol import (
    CAPABILITY_ARM_WITHOUT_CLAW,
    CAPABILITY_GO2_SIT,
    CAPABILITY_MOTION_ARM,
    CAPABILITY_MOTION_GO2,
    CAPABILITY_ROBOT_STATE_MIRROR,
    CAPABILITY_STREAM_RGBD,
    DdsTransportError,
    EndpointDescriptor,
    MEDIA_KIND_RGBD,
    MEDIA_SECURITY_DDS,
    MEDIA_SECURITY_NONE,
    MEDIA_TRANSPORT_DDS,
    MediaStreamDescriptor,
    PeerAmbiguityError,
    PeerClient,
)
from elesim_protocol.messages import CAPABILITY_LIDAR
from elesim_robot.camera.process import CameraPublisherProcess
from elesim_robot.config import load_config
from elesim_robot.go2 import create_go2_client_if_enabled
from elesim_robot.go2.lidar_joints import LidarJoints
from elesim_robot.go2.lidar_relay import RobotLidar
from elesim_robot.go2.unitree_ipc import resolve_user_uid
from elesim_robot.runtime import RobotRuntime
from elesim_protocol.tracing import (
    configure_tracing,
    current_trace_context,
    shutdown_tracing,
    span,
)


def _default_config() -> Path:
    for root in Path(__file__).resolve().parents:
        candidate = root / "payload/config/robot/default.yaml"
        if candidate.is_file():
            return candidate
    return Path("/etc/elesim/robot.yaml")


PROJECT_CONFIG = _default_config()
_last_mirror_warning_at = 0.0
_last_mirror_warning = ""


def publish_mirror_telemetry(client: PeerClient, state: dict[str, object]) -> None:
    """A disappearing read-only viewer must not affect physical authority."""
    global _last_mirror_warning_at, _last_mirror_warning
    for peer in client.node.discover(role="sim", capability=CAPABILITY_ROBOT_STATE_MIRROR):
        try:
            client.send("telemetry", target_id=peer.identity.endpoint_id, payload=state)
        except PeerAmbiguityError as exc:
            # Duplicate Sim boots invalidate only this read-only mirror target.
            # Keep the Robot endpoint (and independent RGB-D publisher) alive.
            detail = str(exc)
            now = time.monotonic()
            if detail != _last_mirror_warning or now - _last_mirror_warning_at >= 5.0:
                print(f"[robot-mirror] telemetry skipped: {detail}", flush=True)
                _last_mirror_warning = detail
                _last_mirror_warning_at = now
        except DdsTransportError:
            continue


def _format_failures(failures: list[tuple[str, Exception]]) -> str:
    return "; ".join(f"{operation}: {exc!r}" for operation, exc in failures)


def _close_resources(
    camera: CameraPublisherProcess | None,
    runtime: RobotRuntime | None,
    client: PeerClient | None,
    lidar: RobotLidar | None = None,
) -> list[tuple[str, Exception]]:
    failures: list[tuple[str, Exception]] = []
    for operation, resource, method in (
        ("camera stop", camera, "stop"),
        ("robot runtime close", runtime, "close"),
        ("LiDAR close", lidar, "close"),
        ("DDS peer close", client, "close"),
    ):
        if resource is None:
            continue
        try:
            getattr(resource, method)()
        except Exception as exc:
            failures.append((operation, exc))
    return failures


def hardware_report(config, *, device="", camera=None, library_path=None):
    """Inspect configuration and OS metadata only. Do not open buses or start DDS."""
    from importlib.util import find_spec
    from elesim_robot.arm.dynamixel import _load_library

    issues = []
    arm = config.arm
    active = config.go2.is_active(use_go2=config.use_go2)
    camera = config.camera.enabled if camera is None else camera
    report = dict(motor_ids=list(range(1, 6 if arm.claw_enabled else 5)),
                  baudrate=arm.baudrate, device=device or config.device,
                  imu_device=config.imu_device, camera=config.camera.backend if camera else None,
                  go2=active, issues=issues)
    for key in ("device", "imu_device"):
        name = report[key]
        if name and (not Path(name).is_char_device() or not os.access(name, os.R_OK | os.W_OK)):
            issues.append(f"{key}: missing serial device or insufficient permissions")
    try:
        library = _load_library(library_path)
        if not arm.claw_enabled and not hasattr(library, "elesim_arm_set_claw_enabled"):
            issues.append("native controller lacks four-motor support")
    except (RuntimeError, OSError, AttributeError) as exc:
        issues.append(str(exc))
    if active:
        go2 = config.go2
        report.update(unitree_interface=go2.network_interface, unitree_domain=go2.ros_domain_id)
        if go2.lidar is not None:
            report.update(lidar_frame=go2.lidar.frame_id, lidar_calibration=go2.lidar.calibration_id)
        link = Path("/sys/class/net") / go2.network_interface / "carrier"
        try:
            if link.read_text().strip() != "1":
                issues.append("Unitree interface has no carrier")
        except OSError:
            issues.append("Unitree interface carrier unavailable")
        if not (Path(go2.ros_workspace)/"install/setup.bash").is_file():
            issues.append("Unitree ROS overlay missing")
    if camera:
        module = "pyzed" if config.camera.backend == "zed" else "pyrealsense2"
        if find_spec(module) is None:
            issues.append(f"camera SDK missing: {module}")
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EleSim physical robot agent")
    parser.add_argument(
        "--config",
        default=os.environ.get("ELESIM_ROBOT_CONFIG", str(PROJECT_CONFIG)),
    )
    parser.add_argument("--check-hardware", action="store_true", help="inspect without opening devices or DDS")
    parser.add_argument("--id", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--rgbd-topic", default="")
    parser.add_argument("--camera", action=argparse.BooleanOptionalAction, default=None)
    return parser


def _run() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    if getattr(args, "check_hardware", False):
        report = hardware_report(config, device=args.device, camera=args.camera)
        print(json.dumps(report, ensure_ascii=False))
        if report["issues"]:
            raise SystemExit(1)
        return
    endpoint_id = str(args.id).strip() or config.endpoint_id
    camera_enabled = config.camera.enabled if args.camera is None else bool(args.camera)
    # The Robot advertises/publishes its source topic. Pilot relays the
    # already-encoded sample to the broker topic from the generated rgbd
    # section, so no raw source is exposed as the public stream.
    rgbd_topic = str(args.rgbd_topic).strip() or config.camera.topic
    right_rgbd_topic = (
        config.camera.right_topic
        if config.camera.backend == "zed"
        else ""
    )

    streams = {}
    if camera_enabled:
        streams["rgbd"] = MediaStreamDescriptor(
            transport=MEDIA_TRANSPORT_DDS,
            media_kind=MEDIA_KIND_RGBD,
            endpoint=rgbd_topic,
            security=(
                MEDIA_SECURITY_DDS
                if config.dds.security_profile == "sros2"
                else MEDIA_SECURITY_NONE
            ),
            format=config.rgbd.format,
        )
        if right_rgbd_topic:
            streams["rgbd_right"] = MediaStreamDescriptor(
                transport=MEDIA_TRANSPORT_DDS,
                media_kind=MEDIA_KIND_RGBD,
                endpoint=right_rgbd_topic,
                security=(
                    MEDIA_SECURITY_DDS
                    if config.dds.security_profile == "sros2"
                    else MEDIA_SECURITY_NONE
                ),
                format=config.rgbd.format,
            )

    from elesim_protocol.payloads import ARM_PATH_CAPABILITY, ARM_STREAM_CAPABILITY
    capabilities = [CAPABILITY_MOTION_ARM]
    if str(args.device).strip() or config.device:
        capabilities.extend((ARM_STREAM_CAPABILITY, ARM_PATH_CAPABILITY))
    if not config.arm.claw_enabled:
        capabilities.append(CAPABILITY_ARM_WITHOUT_CLAW)
    if camera_enabled:
        capabilities.append(CAPABILITY_STREAM_RGBD)
    if config.use_go2:
        capabilities.append(CAPABILITY_MOTION_GO2)
    if config.go2.is_active(use_go2=config.use_go2):
        capabilities.append(CAPABILITY_GO2_SIT)
        if config.go2.lidar is not None:
            capabilities.append(CAPABILITY_LIDAR)
    client: PeerClient | None = None
    runtime: RobotRuntime | None = None
    camera: CameraPublisherProcess | None = None
    lidar: RobotLidar | None = None
    primary_error: BaseException | None = None
    try:
        client = PeerClient(
            EndpointDescriptor(
                endpoint_id,
                "robot",
                tuple(capabilities),
                streams=streams,
            ),
            settings=config.dds,
            trace_context_provider=current_trace_context,
        )
        runtime = RobotRuntime(
            mapping=config.mapping,
            hardware_config=config.arm,
            safety_config=config.safety,
            device=str(args.device).strip() or config.device,
            imu_device=getattr(config, "imu_device", ""),
            go2_bridge=create_go2_client_if_enabled(
                config.go2,
                config.safety,
                use_go2=config.use_go2,
            ),
        )
        camera = (
            CameraPublisherProcess(
                rgbd_topic,
                backend=config.camera.backend,
                endpoint_id=endpoint_id,
                boot_id=client.node.identity.boot_id,
                dds_settings=config.dds,
                width=config.camera.width,
                height=config.camera.height,
                fps=config.camera.fps,
                right_topic=right_rgbd_topic,
                rotate_180=config.camera.rotate_180,
                wire_format=config.rgbd.format,
            )
            if camera_enabled
            else None
        )

        runtime.open()
        if CAPABILITY_LIDAR in capabilities:
            bridge = runtime.go2
            pinned = bridge.bridge_boot_id
            lidar = RobotLidar(
                config.go2.lidar, config.go2.lidar_socket_path, settings=config.dds,
                endpoint_id=endpoint_id, boot_id=client.node.identity.boot_id,
                bridge_boot_id=pinned, expected_uid=resolve_user_uid(config.go2.ipc_bridge_user),
                connected=lambda: bridge.connected and bridge.bridge_boot_id == pinned,
            )
            lidar.start()
        lidar_joints = LidarJoints() if lidar is not None else None
        if camera is not None:
            camera.start()
        last_state = 0.0
        last_transport_error = ""
        last_transport_log_at = 0.0
        while True:
            try:
                client.heartbeat()
                messages = tuple(client.receive(timeout_ms=20))
                for message in messages:
                    with span(
                        "elesim_robot.main._run.message",
                        attributes={
                            "code.function.name": "elesim_robot.main._run",
                            "elesim.flow.id": f"robot.receive.{message.message_type}",
                            "messaging.message.type": message.message_type,
                        },
                        kind="consumer",
                        trace_context=message.trace_context,
                    ):
                        if message.message_type == "lease_granted":
                            runtime.grant_lease(
                                str((message.payload or {}).get("pilot_id", "")),
                                message.lease_id,
                            )
                        elif message.message_type == "lease_revoked":
                            runtime.revoke_lease()
                        elif message.message_type == "motion_command":
                            ok, reason = runtime.apply(message)
                            client.send(
                                "ack",
                                target_id=message.source_id,
                                payload={
                                    "reply_to": message.message_id,
                                    "ok": ok,
                                    "reason": reason,
                                },
                                lease_id=message.lease_id,
                            )
                runtime.tick()
                if camera is not None or lidar_joints is not None:
                    measurement = runtime.camera_arm_measurement()
                    if camera is not None:
                        camera.submit_arm(measurement)
                    if lidar_joints is not None:
                        lidar_joints.submit(measurement)
                now = time.monotonic()
                if now - last_state >= config.safety.telemetry_period_s:
                    last_state = now
                    state = runtime.state()
                    if camera is not None:
                        status = camera.status()
                        gravity = status.pop("slam_gravity", None)
                        state["camera"] = status
                        if gravity is not None:
                            state["slam_gravity"] = gravity
                    if lidar_joints is not None:
                        lidar_joints.attach(state)
                    publish_mirror_telemetry(client, state)
                    if runtime.pilot_id:
                        client.send(
                            "telemetry",
                            target_id=runtime.pilot_id,
                            payload=state,
                            lease_id=runtime.active_lease,
                        )
            except DdsTransportError as exc:
                # A lost DDS peer must not stop the local safety loop.  Revoke
                # the motion lease so arm safe-hold runs, keep ticking the
                # deadman/telemetry monitor, and let DDS discovery recover.
                if lidar_joints is not None:
                    lidar_joints.clear()
                if runtime.active_lease:
                    runtime.revoke_lease()
                runtime.tick()
                now = time.monotonic()
                detail = str(exc).strip() or exc.__class__.__name__
                if detail != last_transport_error or now - last_transport_log_at >= 5.0:
                    print(
                        f"[robot-dds] transport unavailable; motion lease revoked: {detail}",
                        flush=True,
                    )
                    last_transport_error = detail
                    last_transport_log_at = now
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    except BaseException as exc:
        primary_error = exc
    finally:
        cleanup_failures = _close_resources(camera, runtime, client, lidar)

    if primary_error is not None:
        if cleanup_failures:
            raise RuntimeError(
                f"robot agent failed: {primary_error!r}; cleanup failed: "
                f"{_format_failures(cleanup_failures)}"
            ) from primary_error
        raise primary_error
    if cleanup_failures:
        raise RuntimeError(
            f"robot agent cleanup failed: {_format_failures(cleanup_failures)}"
        ) from cleanup_failures[0][1]


def main() -> None:
    configure_tracing("elesim-robot-agent")
    try:
        with span(
            "elesim_robot.main.main",
            attributes={
                "code.function.name": "elesim_robot.main.main",
                "elesim.flow.id": "robot.lifecycle",
            },
        ):
            _run()
    finally:
        shutdown_tracing()


if __name__ == "__main__":
    main()
