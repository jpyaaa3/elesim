"""Strict configuration schema for the physical robot endpoint."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

from elesim_protocol import DdsRuntimeSettings, SimMappingConfig, LINEAR_U_MAX_DEG
from elesim_protocol.arm_speed import PhysicalArmLimits
from elesim_robot.go2.config import Go2HardwareConfig


SCHEMA_VERSION = 5


def validate_goal_current_ma(value: int) -> None:
    # An explicit zero disables restoring effort. Never round a positive request to zero.
    if type(value) is not int or not (value == 0 or 3 <= value <= 5506):
        raise ValueError("goal_current_ma must be 0 or an integer in 3..5506")


@dataclass(frozen=True)
class MotorGains:
    position_p: int = 1200
    position_i: int = 0
    position_d: int = 0
    velocity_p: int = 100
    velocity_i: int = 1920
    goal_current_ma: int | None = None

    def __post_init__(self) -> None:
        for name in ("position_p", "position_i", "position_d", "velocity_p", "velocity_i"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 16383:
                raise ValueError(f"{name} must be an integer in 0..16383")
        if self.goal_current_ma is not None:
            validate_goal_current_ma(self.goal_current_ma)


def _motor_gains(raw: object) -> tuple[MotorGains, ...]:
    if not isinstance(raw, Mapping) or len(raw) != 4 or any(
        type(key) not in (int, str) or str(key) not in ("1", "2", "3", "4") for key in raw
    ):
        raise ValueError("arm.motor_gains requires motor IDs 1..4")
    motors = {int(key): value for key, value in raw.items()}
    if len(motors) != 4:
        raise ValueError("arm.motor_gains requires distinct motor IDs")
    result = []
    for motor_id in range(1, 5):
        name = f"arm.motor_gains.{motor_id}"
        entry = _mapping(motors[motor_id], context=name)
        if set(entry) - {"goal_current_ma"} != {"position", "velocity"}:
            raise ValueError(f"{name} requires position and velocity")
        position = _mapping(entry["position"], context=f"{name}.position")
        velocity = _mapping(entry["velocity"], context=f"{name}.velocity")
        if set(position) != {"p", "i", "d"} or set(velocity) != {"p", "i"}:
            raise ValueError(f"{name} requires position PID and velocity PI")
        try:
            if "goal_current_ma" in entry and entry["goal_current_ma"] is None:
                raise ValueError("goal_current_ma cannot be null")
            result.append(MotorGains(position["p"], position["i"], position["d"],
                                     velocity["p"], velocity["i"], entry.get("goal_current_ma")))
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return tuple(result)


@dataclass(frozen=True)
class HardwareConfig(PhysicalArmLimits):
    motor_gains: tuple[MotorGains, ...] = (
        MotorGains(), MotorGains(), MotorGains(position_d=4), MotorGains(position_d=2),
    )
    command_direction: tuple[int, int, int, int] = (1, 1, 1, -1)
    motor_direction: tuple[int, int, int, int] = (1, 1, 1, -1)
    baudrate: int = 1_000_000
    linear_u_max_deg: float = LINEAR_U_MAX_DEG
    linear_u_limit_deg: float = LINEAR_U_MAX_DEG
    current_limit_ma: int = 4400
    roll_current_limit_ma: int | None = None
    claw_contact_load_permille: int = 250
    claw_contact_stall_s: float = 0.05
    claw_stall_position_ticks: int = 3
    claw_open_deg: float = 340.0
    claw_closed_deg: float = 230.0
    claw_enabled: bool = True

    def __post_init__(self) -> None:
        if len(self.motor_gains) != 4 or not all(isinstance(g, MotorGains) for g in self.motor_gains):
            raise ValueError("arm.motor_gains requires four MotorGains")
        if type(self.claw_enabled) is not bool:
            raise ValueError("arm.claw_enabled must be a boolean")
        if type(self.current_limit_ma) is not int or not 0 < self.current_limit_ma <= 2**31 - 1:
            raise ValueError("arm.current_limit_ma must be a positive 32-bit integer")
        roll_limit = self.roll_current_limit_ma
        if roll_limit is not None and (type(roll_limit) is not int or not 0 < roll_limit <= 2**31 - 1):
            raise ValueError("arm.roll_current_limit_ma must be a positive 32-bit integer")
        for motor_id, gain in enumerate(self.motor_gains, 1):
            limit = roll_limit if motor_id == 2 and roll_limit is not None else self.current_limit_ma
            if gain.goal_current_ma is not None and gain.goal_current_ma > limit:
                raise ValueError(f"arm.motor_gains.{motor_id}.goal_current_ma exceeds current limit")


@dataclass(frozen=True)
class CameraConfig:
    enabled: bool = True
    backend: str = "realsense"
    topic: str = "/elesim/robot_go2/rgbd/frame"
    right_topic: str = ""
    rotate_180: bool = False
    width: int = 640
    height: int = 480
    fps: int = 30


@dataclass(frozen=True)
class RgbdWireConfig:
    """External RGB-D contract; raw camera ownership remains local."""

    broker_role: str = "pilot"
    source_role: str = "robot"
    format: str = "raw-rgbd-v1"
    topic: str = ""
    latest_only: bool = True


@dataclass(frozen=True)
class SafetyConfig:
    command_deadman_s: float = 0.5
    monitor_period_s: float = 0.05
    read_failure_limit: int = 3
    telemetry_period_s: float = 0.1
    max_go2_vx_m_s: float = 0.8
    max_go2_vy_m_s: float = 0.5
    max_go2_wz_rad_s: float = 1.5


@dataclass(frozen=True)
class RobotConfig:
    endpoint_id: str
    dds: DdsRuntimeSettings
    device: str
    use_go2: bool
    arm: HardwareConfig
    mapping: SimMappingConfig
    go2: Go2HardwareConfig
    camera: CameraConfig
    rgbd: RgbdWireConfig
    safety: SafetyConfig
    imu_device: str = ""


def _mapping(raw: object, *, context: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{context} config must be a mapping")
    return {str(key): value for key, value in raw.items()}


def _values(cls: type, raw: object, *, context: str) -> dict[str, Any]:
    source = _mapping(raw, context=context)
    allowed = {item.name for item in fields(cls)}
    unknown = sorted(set(source) - allowed)
    if unknown:
        raise ValueError(f"unknown {context} config keys: {', '.join(unknown)}")
    result = dict(source)
    tuple_fields = {"command_direction", "motor_direction", "world_frame_offset_xyz"}
    for key in tuple_fields.intersection(result):
        value = result[key]
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{context}.{key} must be a list")
        result[key] = tuple(value)
    return result


def _finite(value: object, *, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _bool(value: object, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"{name} must be a boolean")


def _positive(value: object, *, name: str, allow_zero: bool = False) -> float:
    number = _finite(value, name=name)
    invalid = number < 0.0 if allow_zero else number <= 0.0
    if invalid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return number


def _validate_direction(value: tuple[int, ...], *, name: str) -> None:
    if len(value) != 4 or any(isinstance(item, bool) or int(item) not in {-1, 1} for item in value):
        raise ValueError(f"{name} must contain four values, each -1 or 1")


def _validate_arm(config: HardwareConfig) -> None:
    _validate_direction(config.command_direction, name="arm.command_direction")
    _validate_direction(config.motor_direction, name="arm.motor_direction")
    _positive(config.baudrate, name="arm.baudrate")
    _positive(config.linear_u_max_deg, name="arm.linear_u_max_deg")
    _positive(config.linear_u_limit_deg, name="arm.linear_u_limit_deg")
    if float(config.linear_u_limit_deg) > float(config.linear_u_max_deg):
        raise ValueError("arm.linear_u_limit_deg must not exceed linear_u_max_deg")
    _positive(config.current_limit_ma, name="arm.current_limit_ma")
    if (
        type(config.claw_contact_load_permille) is not int
        or not 1 <= config.claw_contact_load_permille <= 1000
    ):
        raise ValueError("arm.claw_contact_load_permille must be between 1 and 1000")
    _positive(config.claw_contact_stall_s, name="arm.claw_contact_stall_s")
    _positive(config.claw_stall_position_ticks, name="arm.claw_stall_position_ticks")
    for name in ("max_linear_m_s", "max_roll_rad_s", "max_bend_rad_s"):
        _positive(getattr(config, name), name=f"arm.{name}")
    for name in ("claw_open_deg", "claw_closed_deg"):
        value = _finite(getattr(config, name), name=f"arm.{name}")
        if not 230.0 <= value <= 340.0:
            raise ValueError(f"arm.{name} must be within the motor range 230..340")
    if config.claw_open_deg == config.claw_closed_deg:
        raise ValueError("arm claw open/closed positions must differ")
    for field in fields(config):
        if field.name.startswith("profile_"):
            _positive(getattr(config, field.name), name=f"arm.{field.name}")


def _validate_mapping(config: SimMappingConfig) -> None:
    _validate_direction(tuple(config.command_direction), name="mapping.command_direction")
    bounds = (
        ("linear_u", config.linear_u_min, config.linear_u_max),
        ("roll_u", config.roll_u_min, config.roll_u_max),
        ("seg_u", config.seg_u_min, config.seg_u_max),
        ("linear_q", config.linear_q_min_m, config.linear_q_max_m),
        ("roll_q", config.roll_q_min_rad, config.roll_q_max_rad),
        ("seg1_q", config.seg1_q_min_rad, config.seg1_q_max_rad),
        ("seg2_q", config.seg2_q_min_rad, config.seg2_q_max_rad),
    )
    for name, lower, upper in bounds:
        if _finite(lower, name=f"mapping.{name}_min") >= _finite(upper, name=f"mapping.{name}_max"):
            raise ValueError(f"mapping.{name} minimum must be less than maximum")
    if (config.roll_u_min < 0 or config.roll_u_max > 360 or
            config.roll_q_min_rad < -math.pi/2 or config.roll_q_max_rad > math.pi/2):
        if (config.roll_u_min, config.roll_u_max, config.roll_q_min_rad,
                config.roll_q_max_rad) != (-180., 540., -math.pi, math.pi):
            raise ValueError("multi-turn Roll requires -180..540 motor and -pi..pi joint bounds")
    limit = _finite(config.linear_u_limit, name="mapping.linear_u_limit")
    if not float(config.linear_u_min) <= limit <= float(config.linear_u_max):
        raise ValueError("mapping.linear_u_limit must lie inside linear_u bounds")


def _validate_go2(
    config: Go2HardwareConfig,
    *,
    dds: DdsRuntimeSettings,
    active: bool,
    safety: SafetyConfig,
) -> None:
    if str(config.backend).strip().lower() != "unitree_ros2":
        raise ValueError("go2.backend must be 'unitree_ros2'")
    if str(config.pose_source).strip().lower() not in {"odom", "sportmodestate"}:
        raise ValueError("go2.pose_source must be 'odom' or 'sportmodestate'")
    _positive(config.cmd_hz, name="go2.cmd_hz")
    _positive(config.vel_deadband, name="go2.vel_deadband", allow_zero=True)
    if len(tuple(config.world_frame_offset_xyz)) != 3:
        raise ValueError("go2.world_frame_offset_xyz must contain three values")
    for value in config.world_frame_offset_xyz:
        _finite(value, name="go2.world_frame_offset_xyz")
    _finite(config.world_frame_yaw_deg, name="go2.world_frame_yaw_deg")
    if config.ros_domain_id is not None:
        if (
            isinstance(config.ros_domain_id, bool)
            or int(config.ros_domain_id) < 0
            or int(config.ros_domain_id) > 232
        ):
            raise ValueError("go2.ros_domain_id must be in 0..232")
    socket_path = str(config.ipc_socket_path).strip()
    if not socket_path or not Path(socket_path).is_absolute():
        raise ValueError("go2.ipc_socket_path must be an absolute path")
    if len(socket_path.encode("utf-8")) > 100:
        raise ValueError("go2.ipc_socket_path is too long for a Unix socket")
    ipc_users: list[str] = []
    for name in ("ipc_robot_user", "ipc_bridge_user"):
        value = str(getattr(config, name)).strip()
        if (
            not value
            or len(value) > 64
            or any(character.isspace() or character in ":/" for character in value)
        ):
            raise ValueError(f"go2.{name} must be a safe local account name")
        ipc_users.append(value)
    if ipc_users[0] == ipc_users[1]:
        raise ValueError("go2 Robot and bridge IPC users must differ")
    heartbeat = _positive(
        config.ipc_heartbeat_interval_s,
        name="go2.ipc_heartbeat_interval_s",
    )
    if heartbeat >= float(safety.command_deadman_s):
        raise ValueError(
            "go2.ipc_heartbeat_interval_s must be less than "
            "safety.command_deadman_s"
        )
    if config.lidar is not None and not active:
        raise ValueError("go2.lidar requires an active Unitree bridge")
    if not active:
        return
    workspace = str(config.ros_workspace).strip()
    if not workspace or not Path(workspace).is_absolute():
        raise ValueError(
            "go2.ros_workspace must be an absolute path when GO2 is enabled"
        )
    unitree_interface = str(config.network_interface).strip()
    elesim_interface = str(dds.network_interface).strip()
    if not unitree_interface:
        raise ValueError("go2.network_interface is required when GO2 is enabled")
    if (
        len(unitree_interface) > 128
        or any(
            character.isspace() or character == "/"
            for character in unitree_interface
        )
    ):
        raise ValueError("go2.network_interface must be one interface name")
    if not elesim_interface:
        raise ValueError(
            "dds.network_interface is required when GO2 is enabled so the "
            "Unitree and EleSim graphs cannot overlap"
        )
    if unitree_interface == elesim_interface:
        raise ValueError(
            "go2.network_interface must differ from dds.network_interface"
        )
    if config.ros_domain_id is None:
        raise ValueError("go2.ros_domain_id is required when GO2 is enabled")
    if int(config.ros_domain_id) == int(dds.domain_id):
        raise ValueError("go2.ros_domain_id must differ from dds.domain_id")


def _validate_camera(config: CameraConfig) -> None:
    if config.backend not in {"zed", "realsense"}:
        raise ValueError("camera.backend must be zed or realsense")
    for name in ("width", "height", "fps"):
        _positive(getattr(config, name), name=f"camera.{name}")
    topic = str(config.topic).strip()
    if config.enabled and (not topic or not topic.startswith("/")):
        raise ValueError("camera.topic must be an absolute ROS topic when camera is enabled")
    right_topic = str(config.right_topic).strip()
    if right_topic and (config.backend != "zed" or not right_topic.startswith("/")):
        raise ValueError("camera.right_topic must be an absolute topic for the zed backend")
    if not isinstance(config.rotate_180, bool):
        raise ValueError("camera.rotate_180 must be a boolean")


def _default_right_topic(topic: str) -> str:
    base = str(topic).strip().rstrip("/")
    if base.endswith("/frame"):
        return f"{base[:-len('/frame')]}/right"
    return f"{base}/right"


def _validate_safety(config: SafetyConfig) -> None:
    _positive(config.command_deadman_s, name="safety.command_deadman_s")
    _positive(config.monitor_period_s, name="safety.monitor_period_s", allow_zero=True)
    if isinstance(config.read_failure_limit, bool) or int(config.read_failure_limit) < 1:
        raise ValueError("safety.read_failure_limit must be at least 1")
    _positive(config.telemetry_period_s, name="safety.telemetry_period_s")
    _positive(config.max_go2_vx_m_s, name="safety.max_go2_vx_m_s")
    _positive(config.max_go2_vy_m_s, name="safety.max_go2_vy_m_s")
    _positive(config.max_go2_wz_rad_s, name="safety.max_go2_wz_rad_s")


def load_config(path: str | Path) -> RobotConfig:
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    root = _mapping(raw, context="robot")
    allowed_top = {
        "schema_version",
        "runtime",
        "arm",
        "mapping",
        "go2",
        "camera",
        "rgbd",
        "safety",
        "dds",
    }
    unknown_top = sorted(set(root) - allowed_top)
    if unknown_top:
        raise ValueError(f"unknown robot config keys: {', '.join(unknown_top)}")
    schema_version = root.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or type(schema_version) is not int
        or schema_version not in {4, SCHEMA_VERSION}
    ):
        raise ValueError(f"schema_version must be 4 or {SCHEMA_VERSION}")

    runtime = _mapping(root.get("runtime"), context="runtime")
    runtime_allowed = {"endpoint_id", "device", "use_go2", "imu_device"}
    runtime_unknown = sorted(set(runtime) - runtime_allowed)
    if runtime_unknown:
        raise ValueError(f"unknown runtime config keys: {', '.join(runtime_unknown)}")
    imu_device = runtime.get("imu_device", "")
    if not isinstance(imu_device, str) or (imu_device and not imu_device.startswith("/dev/")):
        raise ValueError("runtime.imu_device must be empty or an absolute /dev/ path")
    if imu_device and imu_device == runtime.get("device"):
        raise ValueError("runtime.imu_device must differ from the motor device")

    arm_values = _mapping(root.get("arm"), context="arm")
    if schema_version == 4:
        # v4 called address 126 a current value. On the installed XL430 claw
        # it is estimated load, so discard that legacy threshold and use the
        # explicit load-based default instead.
        arm_values.pop("claw_contact_current_ma", None)
    if "motor_gains" in arm_values:
        arm_values["motor_gains"] = _motor_gains(arm_values["motor_gains"])
    arm = HardwareConfig(**_values(HardwareConfig, arm_values, context="arm"))
    mapping_values = _values(SimMappingConfig, root.get("mapping"), context="mapping")
    mapping_values.setdefault("linear_u_max", arm.linear_u_max_deg)
    mapping_values.setdefault("linear_u_limit", arm.linear_u_limit_deg)
    mapping_values.setdefault("command_direction", arm.command_direction)
    mapping = SimMappingConfig(**mapping_values)
    go2_values = _values(Go2HardwareConfig, root.get("go2"), context="go2")
    if go2_values.get("lidar") is not None:
        from elesim_robot.go2.lidar_cloud import LidarConfig
        if schema_version != SCHEMA_VERSION:
            raise ValueError("go2.lidar requires Robot schema 5")
        profile = _values(LidarConfig, go2_values["lidar"], context="go2.lidar")
        try:
            go2_values["lidar"] = LidarConfig(**profile)
        except TypeError as exc:
            raise ValueError(f"invalid go2.lidar calibration: {exc}") from exc
    go2 = Go2HardwareConfig(**go2_values)
    camera_values = _values(CameraConfig, root.get("camera"), context="camera")
    if str(camera_values.get("backend", CameraConfig.backend)).strip().lower() == "zed":
        camera_values.setdefault(
            "right_topic",
            _default_right_topic(
                str(camera_values.get("topic", CameraConfig.topic))
            ),
        )
    camera = CameraConfig(**camera_values)
    rgbd_root = _mapping(root.get("rgbd"), context="rgbd")
    wire_root = _mapping(rgbd_root.get("wire"), context="rgbd.wire")
    rgbd = RgbdWireConfig(
        broker_role=str(rgbd_root.get("broker_role", "pilot")),
        source_role=str(rgbd_root.get("source_role", "robot")),
        format=str(wire_root.get("format", "raw-rgbd-v1")).strip().lower(),
        topic=str(wire_root.get("topic", "")).strip(),
        latest_only=_bool(wire_root.get("latest_only", True), name="rgbd.wire.latest_only"),
    )
    if rgbd.broker_role != "pilot" or rgbd.source_role != "robot":
        raise ValueError("rgbd broker_role/source_role must be pilot/robot")
    if rgbd.format not in {"raw-rgbd-v1", "encoded-rgbd-v1"}:
        raise ValueError("rgbd.wire.format must be raw-rgbd-v1 or encoded-rgbd-v1")
    if rgbd.format == "encoded-rgbd-v1" and (
        not rgbd.topic or not rgbd.topic.startswith("/")
    ):
        raise ValueError("rgbd.wire.topic is required for encoded RGB-D")
    if rgbd.topic and not rgbd.topic.startswith("/"):
        raise ValueError("rgbd.wire.topic must be an absolute topic")
    safety = SafetyConfig(**_values(SafetyConfig, root.get("safety"), context="safety"))

    endpoint_id = str(runtime.get("endpoint_id", "robot-go2")).strip()
    if not endpoint_id:
        raise ValueError("runtime.endpoint_id must not be empty")
    dds_raw = _mapping(root.get("dds"), context="dds")
    vendor_config = str(dds_raw.get("vendor_config", "")).strip()
    if vendor_config:
        candidate = Path(vendor_config).expanduser()
        dds_raw["vendor_config"] = str(
            candidate
            if candidate.is_absolute()
            else (source.parent / candidate).resolve()
        )
    keystore = str(dds_raw.get("keystore", "")).strip()
    if keystore:
        candidate = Path(keystore).expanduser()
        dds_raw["keystore"] = str(
            candidate
            if candidate.is_absolute()
            else (source.parent / candidate).resolve()
        )
    dds = DdsRuntimeSettings.from_mapping(dds_raw, endpoint_id=endpoint_id)
    use_go2 = runtime.get("use_go2", True)
    if not isinstance(use_go2, bool):
        raise ValueError("runtime.use_go2 must be boolean")

    _validate_arm(arm)
    _validate_mapping(mapping)
    _validate_camera(camera)
    _validate_safety(safety)
    _validate_go2(
        go2,
        dds=dds,
        active=go2.is_active(use_go2=use_go2),
        safety=safety,
    )
    return RobotConfig(
        endpoint_id=endpoint_id,
        dds=dds,
        device=str(runtime.get("device", "")),
        use_go2=use_go2,
        arm=arm,
        mapping=mapping,
        go2=go2,
        camera=camera,
        rgbd=rgbd,
        safety=safety,
        imu_device=imu_device,
    )


__all__ = [
    "CameraConfig",
    "RgbdWireConfig",
    "HardwareConfig",
    "MotorGains",
    "RobotConfig",
    "SafetyConfig",
    "load_config",
]
