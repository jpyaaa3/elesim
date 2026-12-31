"""Strict YAML mapping for sim-owned configuration only."""

from __future__ import annotations

import os
import types
from dataclasses import fields, replace
from typing import Any, Mapping, Union, get_args, get_origin, get_type_hints

from elesim_protocol.arm_speed import PhysicalArmLimits
from elesim_sim.robot.arm.rates import command_rates
from elesim_sim.config.defaults import build_mapping_config, default_app_config_bundle
from elesim_sim.config.schema import (
    AppConfigBundle,
    ArmMappingConfig,
    JointLimit,
    SimConfig,
    SimParam,
    SpawnConfig,
    UrdfExportConfig,
)
from elesim_sim.robot.go2.locomotion.config import Go2LocomotionConfig
from elesim_sim.vision.camera_profile import (
    CameraProfileError,
    camera_profile,
    validate_bundle_path,
    validate_calibration_path,
)


class ConfigValidationError(ValueError):
    pass


_COMPONENT_TYPES: dict[str, type[Any]] = {
    "sim_param": SimParam,
    "sim_config": SimConfig,
    "arm_mapping_config": ArmMappingConfig,
    "joint_limit": JointLimit,
    "spawn_config": SpawnConfig,
    "urdf_export_config": UrdfExportConfig,
    "go2_locomotion_config": Go2LocomotionConfig,
}


class _Leaf:
    __slots__ = ("component", "field")

    def __init__(self, component: str, field: str) -> None:
        self.component = component
        self.field = field


_LEAVES: dict[str, _Leaf] = {}
_ASSIGNED: dict[str, set[str]] = {name: set() for name in _COMPONENT_TYPES}


def _field_names(cls: type[Any]) -> set[str]:
    return {item.name for item in fields(cls)}


def _prefixed(cls: type[Any], prefix: str) -> set[str]:
    return {name for name in _field_names(cls) if name.startswith(prefix)}


def _register(
    component: str,
    path: str,
    names: set[str],
    *,
    strip_prefix: str = "",
    aliases: Mapping[str, str] | None = None,
) -> None:
    aliases = dict(aliases or {})
    for name in sorted(names):
        key = aliases.get(
            name,
            name[len(strip_prefix) :] if strip_prefix and name.startswith(strip_prefix) else name,
        )
        dotted = f"{path}.{key}"
        if dotted in _LEAVES:
            raise RuntimeError(f"duplicate YAML config path: {dotted}")
        if name in _ASSIGNED[component]:
            raise RuntimeError(f"duplicate config field: {component}.{name}")
        _LEAVES[dotted] = _Leaf(component, name)
        _ASSIGNED[component].add(name)



_register("sim_param", "robot.arm.speed", _field_names(PhysicalArmLimits))
_register("sim_param", "simulation.physics", _field_names(SimParam) - _field_names(PhysicalArmLimits))
_register('sim_config','simulation.arm',{'arm_motor_profile','arm_position_pid','arm_goal_current_ma','arm_control_mode','arm_kp','arm_kv','arm_ki','arm_linear_ki',
    'arm_linear_kp','arm_linear_kv','arm_force_limit','arm_friction'},strip_prefix='arm_')
_register('sim_config','simulation.physics',{'floor_friction'})
_register(
    "sim_config",
    "simulation.runtime",
    {
        "hug_cylinder_mm",
        "use_gpu",
        "cpu_physics",
        "physics_core",
        "physics_isolate_workers",
        "genesis_performance_mode",
        "genesis_warm_nonconvex",
        "camera_gpu_convert",
        "camera_execution",
        "camera_worker_start_timeout_s",
        "camera_first_frame_timeout_s",
        "enable_viewer",
        "visualizer_max_hz",
        "telemetry_max_hz",
        "floor",
        "use_hardware",
        "use_go2",
        "scene_manifest",
        "scene_import_root",
        "lidar_hz",
        "lidar_stride",
        "lidar_process",
    },
)
_register(
    "sim_config",
    "simulation.assembly",
    {"build_dir", "assy_build_json", "urdf_name", "arm_urdf_name"},
)
_register(
    "sim_config",
    "simulation.cameras.hand_eye",
    _prefixed(SimConfig, "sim_camera_") | {"camera_profile", "hand_eye_config"},
    strip_prefix="sim_camera_",
    aliases={"camera_profile": "profile", "hand_eye_config": "config"},
)
_register(
    "sim_config",
    "simulation.cameras.observer",
    _prefixed(SimConfig, "sim_observer_camera_"),
    strip_prefix="sim_observer_camera_",
)
_register(
    "sim_config",
    "simulation.performance",
    _prefixed(SimConfig, "perf_"),
    strip_prefix="perf_",
)

_register("arm_mapping_config", "robot.arm.mapping", _field_names(ArmMappingConfig))
_register("joint_limit", "robot.arm.model", _field_names(JointLimit))
_register(
    "spawn_config",
    "robot.arm.spawn",
    {"pitch", "n_seg", "spawn_xyz", "spawn_euler_deg"},
    aliases={"spawn_xyz": "xyz", "spawn_euler_deg": "euler_deg"},
)
_register(
    "spawn_config",
    "robot.go2.spawn",
    {"go2_spawn_height", "go2_mount_offset_m", "go2_spawn_euler_deg"},
    strip_prefix="go2_",
)
_register(
    "spawn_config",
    "robot.go2.teleop",
    _prefixed(SpawnConfig, "go2_teleop_"),
    strip_prefix="go2_teleop_",
)
_register(
    "spawn_config",
    "world.target",
    _prefixed(SpawnConfig, "sim_target_"),
    strip_prefix="sim_target_",
)
_register(
    "spawn_config",
    "world.debug",
    {"draw_debug_markers"},
    aliases={"draw_debug_markers": "markers"},
)
_register(
    "urdf_export_config",
    "robot.arm.urdf",
    _field_names(UrdfExportConfig),
    aliases={"part_color_rgba_by_name": "colors"},
)

_go2_pitch = _prefixed(Go2LocomotionConfig, "mpc_pitch_trim_")
_go2_payload = _prefixed(Go2LocomotionConfig, "mpc_payload_")
_go2_mpc = _prefixed(Go2LocomotionConfig, "mpc_") - _go2_pitch - _go2_payload
_register(
    "go2_locomotion_config",
    "robot.go2.locomotion.pitch_trim",
    _go2_pitch,
    strip_prefix="mpc_pitch_trim_",
)
_register(
    "go2_locomotion_config",
    "robot.go2.locomotion.payload",
    _go2_payload,
    strip_prefix="mpc_payload_",
)
_register(
    "go2_locomotion_config",
    "robot.go2.locomotion.mpc",
    _go2_mpc,
    strip_prefix="mpc_",
)
_register(
    "go2_locomotion_config",
    "robot.go2.locomotion.general",
    _field_names(Go2LocomotionConfig) - _go2_pitch - _go2_payload - _go2_mpc,
)

for _component, _cls in _COMPONENT_TYPES.items():
    _missing = _field_names(_cls) - _ASSIGNED[_component]
    if _missing:
        raise RuntimeError(f"YAML schema does not map {_component}: {sorted(_missing)}")


_PATH_ALIASES = {
    "simulation.cameras.hand_eye.camera_profile": "simulation.cameras.hand_eye.profile",
}


_TYPE_HINTS = {name: get_type_hints(cls) for name, cls in _COMPONENT_TYPES.items()}


def _coerce_scalar(value: Any, expected: type[Any], path: str) -> Any:
    if expected is bool:
        if type(value) is not bool:
            raise ConfigValidationError(f"{path}: expected boolean")
        return value
    if expected is int:
        if type(value) is not int:
            raise ConfigValidationError(f"{path}: expected integer")
        return value
    if expected is float:
        if type(value) not in (int, float):
            raise ConfigValidationError(f"{path}: expected number")
        return float(value)
    if expected is str:
        if type(value) is not str:
            raise ConfigValidationError(f"{path}: expected string")
        return value
    return value


def _coerce(value: Any, annotation: Any, path: str) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        for choice in args:
            if choice is type(None):
                continue
            try:
                return _coerce(value, choice, path)
            except ConfigValidationError:
                continue
        raise ConfigValidationError(f"{path}: value does not match any allowed type")
    if origin is tuple:
        if not isinstance(value, list):
            raise ConfigValidationError(f"{path}: expected YAML sequence")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(item, args[0], f"{path}[{index}]") for index, item in enumerate(value))
        if len(value) != len(args):
            raise ConfigValidationError(f"{path}: expected {len(args)} items, got {len(value)}")
        return tuple(
            _coerce(item, expected, f"{path}[{index}]")
            for index, (item, expected) in enumerate(zip(value, args))
        )
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigValidationError(f"{path}: expected mapping")
        key_type, value_type = args
        return {
            _coerce(key, key_type, f"{path}.<key>"): _coerce(item, value_type, f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(annotation, type):
        return _coerce_scalar(value, annotation, path)
    return value


def _flatten_values(node: Any, prefix: str = "") -> dict[str, Any]:
    if prefix in _LEAVES:
        return {prefix: node}
    if not isinstance(node, dict):
        raise ConfigValidationError(f"{prefix or '<root>'}: expected mapping")
    out: dict[str, Any] = {}
    for raw_key, value in node.items():
        if not isinstance(raw_key, str):
            raise ConfigValidationError(f"{prefix or '<root>'}: keys must be strings")
        path = f"{prefix}.{raw_key}" if prefix else raw_key
        path = _PATH_ALIASES.get(path, path)
        if path not in _LEAVES and not any(leaf.startswith(f"{path}.") for leaf in _LEAVES):
            raise ConfigValidationError(f"{path}: unknown config key")
        out.update(_flatten_values(value, path))
    return out


def build_bundle_from_yaml(data: Mapping[str, Any], *, config_dir: str) -> AppConfigBundle:
    values = _flatten_values(dict(data))
    defaults = default_app_config_bundle()
    updates: dict[str, dict[str, Any]] = {name: {} for name in _COMPONENT_TYPES}
    for path, raw_value in values.items():
        leaf = _LEAVES[path]
        annotation = _TYPE_HINTS[leaf.component][leaf.field]
        updates[leaf.component][leaf.field] = _coerce(raw_value, annotation, path)

    components: dict[str, Any] = {}
    for component in _COMPONENT_TYPES:
        components[component] = replace(getattr(defaults, component), **updates[component])

    locomotion = components["go2_locomotion_config"]
    supports_home = (locomotion.mode == "pympc" and locomotion.mpc_solver_backend == "jax_mppi"
                     and not locomotion.mirror_from_host and not locomotion.flat_cts_policy_path)
    if "home_gait_enabled" not in updates["go2_locomotion_config"]:
        locomotion = replace(locomotion, home_gait_enabled=supports_home)
        components["go2_locomotion_config"] = locomotion
    if locomotion.home_gait_enabled and not supports_home:
        raise ConfigValidationError("Home gait needs exclusive local PyMPC with JAX MPPI")
    if locomotion.flat_cts_policy_path and (locomotion.mode != "pympc" or locomotion.mirror_from_host
            or locomotion.mpc_solver_backend != "jax_mppi"):
        raise ConfigValidationError("flat CTS requires local PyMPC with JAX MPPI")
    if locomotion.mpc_solver_backend not in {"acados", "jax_mppi"}:
        raise ConfigValidationError(
            "robot.go2.locomotion.mpc.solver_backend must be acados or jax_mppi"
        )
    for name, lower, upper in (("gpu_samples", 64, 32768), ("gpu_iterations", 1, 8),
                               ("gpu_seed", 0, 2**31 - 1)):
        if not lower <= getattr(locomotion, "mpc_" + name) <= upper:
            raise ConfigValidationError(
                f"robot.go2.locomotion.mpc.{name} must be in [{lower}, {upper}]"
            )

    sim_config = components["sim_config"]
    if type(sim_config.physics_core) is not int or sim_config.physics_core < -1:
        raise ConfigValidationError("simulation.runtime.physics_core must be -1 or a nonnegative integer")
    if sim_config.physics_isolate_workers and sim_config.physics_core < 0:
        raise ConfigValidationError("simulation.runtime.physics_isolate_workers requires an explicit physics_core")
    if type(sim_config.lidar_stride) is not int or not 1 <= sim_config.lidar_stride <= 4:
        raise ConfigValidationError("simulation.runtime.lidar_stride must be an integer in 1..4")
    if sim_config.lidar_hz != 0 and (not sim_config.use_go2 or not 1. <= sim_config.lidar_hz <= 30.):
        raise ConfigValidationError(
            "simulation.runtime.lidar_hz must be zero or 1..30 Hz with use_go2 enabled"
        )
    if type(sim_config.hug_cylinder_mm) is not int or sim_config.hug_cylinder_mm not in range(50,201,5):
        raise ConfigValidationError('simulation.runtime.hug_cylinder_mm must be 50..200 in 5 mm steps')
    if sim_config.arm_control_mode not in {'ideal','position','kinematic'}:
        raise ConfigValidationError('simulation.arm.control_mode must be ideal, position or kinematic')
    from elesim_sim.robot.arm.actuation import PositionGains
    try:
        from elesim_sim.robot.arm.xm540 import MotorSettings
        MotorSettings.from_config(sim_config)
        PositionGains(sim_config.arm_kp,sim_config.arm_kv,sim_config.arm_linear_kp,
            sim_config.arm_linear_kv,sim_config.arm_force_limit,sim_config.arm_ki,sim_config.arm_linear_ki)
        if not all(.01<=x<=5 for x in (sim_config.arm_friction,sim_config.floor_friction)):
            raise ValueError('friction must be in .01..5')
    except ValueError as exc:raise ConfigValidationError(str(exc)) from exc
    execution = str(sim_config.camera_execution).strip().lower()
    if execution not in {"async_process", "sync_legacy"}:
        raise ConfigValidationError(
            "simulation.runtime.camera_execution must be async_process or sync_legacy"
        )
    if float(sim_config.camera_worker_start_timeout_s) <= 0.0:
        raise ConfigValidationError(
            "simulation.runtime.camera_worker_start_timeout_s must be positive"
        )
    if float(sim_config.camera_first_frame_timeout_s) <= 0.0:
        raise ConfigValidationError(
            "simulation.runtime.camera_first_frame_timeout_s must be positive"
        )
    if float(sim_config.visualizer_max_hz) < 0.0:
        raise ConfigValidationError(
            "simulation.runtime.visualizer_max_hz must be non-negative"
        )
    components["sim_config"] = replace(
        sim_config,
        camera_execution=execution,
    )
    sim_config = components["sim_config"]
    resolved: dict[str, str] = {}
    for name in ("build_dir", "hand_eye_config", "scene_manifest", "scene_import_root"):
        value = getattr(sim_config, name)
        if value and not os.path.isabs(value):
            resolved[name] = os.path.abspath(os.path.join(config_dir, value))
    if resolved:
        components["sim_config"] = replace(sim_config, **resolved)

    try:
        selected = camera_profile(components["sim_config"].camera_profile)
        validate_bundle_path(selected.name, components["sim_config"].build_dir)
        if components["sim_config"].hand_eye_config:
            validate_calibration_path(selected.name, components["sim_config"].hand_eye_config)
    except CameraProfileError as exc:
        raise ConfigValidationError(str(exc)) from exc

    if selected.name == "d435":
        # This independent bundle still has its original single-turn Roll.
        limit = components["joint_limit"]
        components["joint_limit"] = replace(limit, roll_min_deg=max(-90., limit.roll_min_deg),
                                             roll_max_deg=min(90., limit.roll_max_deg))
    mapping = build_mapping_config(components["joint_limit"], components["arm_mapping_config"])
    try:
        command_rates(components["sim_param"], mapping)
    except ValueError as exc:
        raise ConfigValidationError(str(exc)) from exc
    return AppConfigBundle(mapping_config=mapping, **components)


def _yaml_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_yaml_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _yaml_value(item) for key, item in value.items()}
    return value


def bundle_to_yaml_data(
    bundle: AppConfigBundle,
    *,
    baseline: AppConfigBundle | None = None,
    config_dir: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path, leaf in _LEAVES.items():
        value = getattr(getattr(bundle, leaf.component), leaf.field)
        if baseline is not None and value == getattr(getattr(baseline, leaf.component), leaf.field):
            continue
        if (
            config_dir is not None
            and leaf.component == "sim_config"
            and leaf.field in {"build_dir", "hand_eye_config", "scene_manifest", "scene_import_root"}
            and isinstance(value, str)
            and value
            and os.path.isabs(value)
        ):
            value = os.path.relpath(value, config_dir)
        cursor = out
        parts = path.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = _yaml_value(value)
    return out
