"""Generate deployment-owned YAML and DDS middleware configuration."""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import yaml

from .robot_profile import RobotProfile

from .state import DdsSettings, InstallState, RobotHostSettings
from .instances import InstanceState


GENERATED_CONFIG = "installed.yaml"
GENERATED_RUNTIME = "runtime.installed.yaml"
GENERATED_APP = "app.installed.yaml"
GENERATED_DDS = "cyclonedds.xml"
_INVALID_ROS_NAME = re.compile(r"[^a-z0-9_]+")
PUBLIC_CONFIG_TEMPLATES = {
    "pilot": "runtime.public.example.yaml",
    "sim": "runtime.public.example.yaml",
    "ui": "public.example.yaml",
    "robot": "public.example.yaml",
}


def app_directory(state: InstallState, role: str) -> Path:
    return state.prefix_path / "apps" / role


def copy_app_config_tree(source: Path, destination: Path, role: str) -> None:
    try:
        excluded = PUBLIC_CONFIG_TEMPLATES[role]
    except KeyError as exc:
        raise ValueError(f"unknown role: {role!r}") from exc
    _reject_symlink_path(source, name="role config source")
    if not source.is_dir():
        raise FileNotFoundError(source)
    _reject_symlink_tree(source, name="role config source")
    _reject_symlink_ancestors(destination, name="role config destination")
    if destination.exists():
        _reject_symlink_tree(destination, name="role config destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    excluded_destination = destination / excluded
    if excluded_destination.is_symlink():
        raise ValueError(
            f"role config destination must not contain a symlink: {excluded_destination}"
        )
    if excluded_destination.is_file():
        excluded_destination.unlink()
    elif excluded_destination.exists():
        raise ValueError(
            f"public config template destination must not be a directory: {excluded_destination}"
        )
    source_root = source.resolve()

    def ignore(directory: str, names: list[str]) -> set[str]:
        if Path(directory).resolve() == source_root and excluded in names:
            return {excluded}
        return set()

    shutil.copytree(source, destination, dirs_exist_ok=True, ignore=ignore)


def bind_installed_data_paths(
    config_root: Path,
    role: str,
    *,
    runtime_data_root: Path,
) -> None:
    """Point copied app configuration at the shared installed data tree."""

    if role not in {"pilot", "sim"}:
        return
    config_path = config_root / "config.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    simulation = raw.setdefault("simulation", {})
    cameras = simulation.setdefault("cameras", {})
    hand_eye = cameras.setdefault("hand_eye", {})
    hand_eye["config"] = str(
        runtime_data_root / "calibration/cameras/zed_mini.hand_eye.json"
    )
    if role == "sim":
        simulation.setdefault("assembly", {})["build_dir"] = str(
            runtime_data_root / "models/assemblies/zed-mini"
        )
    if role == "pilot":
        ik = raw.setdefault("robot", {}).setdefault("arm", {}).setdefault("ik", {})
        if ik.get("curobo_model") in {
            "../../data/models/planning/zed-mini", "../data/models/planning/zed-mini",
        }:
            ik["curobo_model"] = str(runtime_data_root / "models/planning/zed-mini")
    config_path.write_text(
        yaml.safe_dump(raw, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    wrap = config_root / "wrap_grasp.yaml"
    if role == "pilot" and wrap.is_file():
        policy = _read_yaml(wrap)
        for key, filename in (("policy_path", "policy.pt"), ("manifest_path", "interface.json")):
            if policy.get(key) in {f"../../data/policies/wrap-grasp/{filename}", f"../data/policies/wrap-grasp/{filename}"}:
                policy[key] = str(runtime_data_root / "policies/wrap-grasp" / filename)
        _write_yaml(wrap, policy)

    for filename in ("reconstruction.example.yaml", "scan.example.yaml", "scan.integrated.yaml"):
        reconstruction = config_root / filename
        if role == "pilot" and reconstruction.is_file():
            pipeline = _read_yaml(reconstruction)
            for spec in pipeline["models"].values():
                for model in (spec if isinstance(spec, list) else [spec]):
                    for asset in model.get("assets", {}).values():
                        if str(asset["path"]) in {"/opt/elesim/models/adapointr/pointr-source.tar.gz", "/opt/elesim/models/adapointr/ap_ps55.pth"}:
                            asset["path"] = str(runtime_data_root / "models/adapointr" / Path(asset["path"]).name)
                        if str(asset["path"]).startswith("../../data/"):
                            asset["path"] = str(runtime_data_root / asset["path"][11:])
            _write_yaml(reconstruction, pipeline)

    detector = config_root / "perception/detector.yolo.example.json"
    if role == "pilot" and detector.is_file():
        detector_raw = json.loads(detector.read_text(encoding="utf-8"))
        detector_raw["model"] = str(
            runtime_data_root / "models/perception/yolov8n-seg.pt"
        )
        detector.write_text(
            json.dumps(detector_raw, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def _reject_symlink_path(path: Path, *, name: str) -> None:
    if path.is_symlink():
        raise ValueError(f"{name} must not be a symlink: {path}")


def _reject_symlink_ancestors(path: Path, *, name: str) -> None:
    current = path
    while True:
        if current.is_symlink():
            raise ValueError(f"{name} contains a symlink ancestor: {current}")
        parent = current.parent
        if parent == current:
            break
        current = parent


def _reject_symlink_tree(root: Path, *, name: str) -> None:
    for directory, names, files in os.walk(root, followlinks=False):
        for child in (*names, *files):
            path = Path(directory) / child
            if path.is_symlink():
                raise ValueError(f"{name} contains a symlink: {path}")


def generated_config_path(state: InstallState, role: str) -> Path:
    name = GENERATED_RUNTIME if role in {"pilot", "sim"} else GENERATED_CONFIG
    return app_directory(state, role) / "config" / name


def generated_app_config_path(state: InstallState, role: str) -> Path:
    if role != "sim":
        raise ValueError(f"{role!r} does not have a generated application config")
    return app_directory(state, role) / "config" / GENERATED_APP


def generated_dds_config_path(state: InstallState, role: str) -> Path:
    return app_directory(state, role) / "config" / GENERATED_DDS


def dds_node_key(state: InstallState, role: str) -> str:
    values = {
        "pilot": state.network.pilot_id,
        "sim": state.network.sim_id,
        "ui": state.network.ui_id,
        "robot": state.network.robot_id,
        "doctor": "doctor-main",
    }
    try:
        raw = values[role]
    except KeyError as exc:
        raise ValueError(f"unknown role: {role}") from exc
    key = _INVALID_ROS_NAME.sub("_", str(raw).strip().lower().replace("-", "_"))
    key = key.strip("_")
    if not key:
        raise ValueError(f"{role} endpoint ID cannot form a ROS node key")
    if not key[0].isalpha():
        key = f"node_{key}"
    return key[:63]


def dds_enclave(state: InstallState, role: str) -> str:
    base = state.dds.enclave.rstrip("/")
    if not base:
        return ""
    if state.dds.security_provisioning == "managed":
        return f"{base}/{role}/{dds_node_key(state, role)}"
    return f"{base}/{dds_node_key(state, role)}"


def app_keystore_path(state: InstallState, role: str) -> Path:
    """Return the stable, single-role runtime keystore view."""

    if role not in state.roles:
        raise ValueError(f"role is not installed on this host: {role!r}")
    return state.prefix_path / "security" / "apps" / role


def rgbd_topic(state: InstallState, role: str) -> str:
    return f"/{state.dds.system_id}/{dds_node_key(state, role)}/rgbd/frame"


def rgbd_right_topic(state: InstallState, role: str) -> str:
    """Return the role-local color-only right-eye topic for ZED stereo."""

    return f"/{state.dds.system_id}/{dds_node_key(state, role)}/rgbd/right"


def rgbd_broker_topic(state: InstallState) -> str:
    """Return the inter-host RGB-D topic owned by Pilot.

    Source and local handoff topics remain role-specific while the encoded
    stream has one stable owner.  Keeping this derivation in the installer
    prevents a custom Pilot endpoint from silently producing a stale topic.
    Runtime publishers/subscribers may adopt this field independently; the
    generated config is the deployment contract for that migration.
    """

    return rgbd_topic(state, "pilot")


def rgbd_broker_right_topic(state: InstallState) -> str:
    """Return the Pilot-owned encoded right-eye broker topic."""

    return rgbd_right_topic(state, "pilot")


def rgbd_broker_left_preview_topic(state: InstallState) -> str:
    """Return the color-only Pilot broker topic used by the UI preview."""

    return f"/{state.dds.system_id}/{dds_node_key(state, 'pilot')}/rgbd/left_preview"


def _rgbd_role_config(
    state: InstallState,
    *,
    source_role: str,
    local_handoff: str,
) -> dict[str, Any]:
    """Describe the bounded RGB-D edge-broker contract in role config.

    This is deliberately configuration metadata, not a second runtime role.
    Source processes encode before a source topic leaves the camera edge; the
    Pilot relay handles legacy raw input and owns the encoded latest-only
    inter-host output.
    """

    return {
        "schema_version": 1,
        "broker_role": "pilot",
        "source_role": source_role,
        "local_handoff": local_handoff,
        "wire": {
            "format": "encoded-rgbd-v1",
            "capability": "stream.rgbd.broker.v1",
            "topic": rgbd_broker_topic(state),
            "right_topic": rgbd_broker_right_topic(state),
            "left_preview_topic": rgbd_broker_left_preview_topic(state),
            "latest_only": True,
        },
    }


def generate_role_configs(
    state: InstallState,
    *,
    robot_host: RobotHostSettings | None = None,
    robot_profile: RobotProfile | None = None,
    previous_robot_current_ma: int | None = None,
) -> dict[str, Path]:
    """Write only installed copies; source-tree defaults remain untouched."""

    # A connection-managed SROS2 installation deliberately starts with no
    # keystore.  Its generated files are inert until the provisioning marker
    # is cleared by an all-host connection-manager transaction.
    state.require_installable_dds()
    written: dict[str, Path] = {}
    for role in state.runtime_roles:
        destination = generated_config_path(state, role)
        if role == "pilot":
            payload = _pilot_config(state, destination.parent / "runtime.yaml")
        elif role == "ui":
            payload = _ui_config(state, destination.parent / "default.yaml")
        elif role == "sim":
            payload = _sim_config(state, destination.parent / "runtime.yaml")
            _write_yaml(
                generated_app_config_path(state, role),
                _sim_app_config(state),
            )
        elif role == "robot":
            payload = _robot_config(
                state,
                destination.parent / "default.yaml",
                robot_host=robot_host, robot_profile=robot_profile,
                previous_robot_current_ma=previous_robot_current_ma,
            )
        else:
            raise ValueError(f"unknown role: {role}")
        _write_yaml(destination, payload)
        _write_cyclonedds(
            generated_dds_config_path(state, role),
            state.dds,
        )
        written[role] = destination
    return written


def generate_instance_configs(
    state: InstallState,
    instance: InstanceState,
    *,
    template_root: Path | None = None,
    security_views: Mapping[str, tuple[Path, str]] | None = None,
    output_prefix: Path | None = None,
    robot_id: str | None = None,
) -> dict[str, Path]:
    """Generate endpoint-private configs without touching legacy role configs.

    ``robot_id`` is a transient graph peer supplied by the connection manager.
    Native Robot is deliberately not part of the persisted instance record;
    keeping this value at the preparation boundary lets a mixed Jetson graph
    address its native peer without creating a fake scoped Robot instance.
    """
    state.validate()
    instance.validate()
    effective_robot_id = state.network.robot_id
    if robot_id is not None:
        if not isinstance(robot_id, str) or not robot_id:
            raise ValueError("robot_id must be a non-empty endpoint identifier")
        effective_robot_id = robot_id
    replace(state.network, robot_id=effective_robot_id).validate()
    # Capability inventory is the installed role set; manager assignment must
    # not prevent rendering a separately registered instance.
    installed_roles = tuple(state.roles)
    if "robot" in installed_roles or any(endpoint.role == "robot" for endpoint in instance.endpoints):
        raise ValueError("Robot instance configuration is not supported")
    endpoint_roles = tuple(endpoint.role for endpoint in instance.endpoints)
    if len(set(endpoint_roles)) != len(endpoint_roles):
        raise ValueError("instance endpoint roles must be unique")
    if not set(endpoint_roles).issubset(installed_roles):
        raise ValueError("instance endpoints must be a subset of installed runtime roles")
    if instance.security_profile == "sros2":
        if state.dds.security_provisioning != "managed":
            raise ValueError("sros2 instances require managed SROS2 provisioning")
        if security_views is None or set(security_views) != set(endpoint_roles):
            raise ValueError("sros2 instances require endpoint security views")
        representative = next(iter(security_views.values()))
        instance_dds = replace(
            state.dds,
            system_id=instance.system_id,
            domain_id=instance.domain_id,
            rmw_implementation=instance.rmw_implementation,
            discovery_mode=instance.discovery_mode,
            static_peers=instance.static_peers,
            interface=instance.interface,
            security_profile="sros2",
            security_provisioning="managed",
            security_generation=instance.security_generation,
            security_bundle=str(representative[0]),
            keystore=str(representative[0]),
            enclave=representative[1],
        )
    else:
        instance_dds = replace(
            state.dds,
            system_id=instance.system_id,
            domain_id=instance.domain_id,
            rmw_implementation=instance.rmw_implementation,
            discovery_mode=instance.discovery_mode,
            static_peers=instance.static_peers,
            interface=instance.interface,
            security_profile="trusted-network",
            security_provisioning="none",
            security_generation="",
            security_bundle="",
            keystore="",
            enclave="",
        )
    endpoint_ids = {endpoint.role: endpoint.endpoint_id for endpoint in instance.endpoints}
    roles = endpoint_roles
    _reject_symlink_ancestors(Path(state.prefix).expanduser(), name="install prefix")
    destination_prefix = state.prefix_path if output_prefix is None else Path(output_prefix).expanduser()
    _reject_symlink_ancestors(destination_prefix, name="instance output prefix")
    root = destination_prefix / "instances" / instance.system_id / "endpoints"
    _reject_symlink_ancestors(root, name="instance config destination")
    # Validate every source and destination before copying the first role.
    plans: list[tuple[str, Path, Path, Path]] = []
    for role in roles:
        source_root = (
            Path(template_root) / role
            if template_root is not None
            else app_directory(state, role) / "config"
        )
        _reject_symlink_ancestors(source_root, name="instance config source")
        if not source_root.is_dir() or source_root.is_symlink():
            raise FileNotFoundError(source_root)
        source = source_root / ("runtime.yaml" if role in {"pilot", "sim"} else "default.yaml")
        if not source.is_file() or source.is_symlink():
            raise FileNotFoundError(source)
        _reject_symlink_tree(source_root, name="instance config source")
        destination = root / endpoint_ids[role] / "config"
        _reject_symlink_ancestors(destination, name="instance config destination")
        plans.append((role, source_root, source, destination))
    written: dict[str, Path] = {}
    for role, source_root, source, destination in plans:
        role_state = replace(
            state,
            prefix=str(root / endpoint_ids[role]),
            roles=(role,),
            assigned_roles=None,
            network=replace(
                state.network,
                pilot_id=instance.pilot_id,
                sim_id=instance.sim_id,
                ui_id=instance.ui_id,
                robot_id=effective_robot_id,
            ),
            dds=instance_dds,
        )
        destination = Path(role_state.prefix) / "config"
        _reject_symlink_ancestors(destination, name="instance config destination")
        copy_app_config_tree(source_root, destination, role)
        if role == "pilot":
            payload = _pilot_config(
                role_state,
                source,
                security_view=security_views.get(role) if security_views else None,
            )
        elif role == "sim":
            payload = _sim_config(
                role_state,
                source,
                security_view=security_views.get(role) if security_views else None,
            )
            _write_yaml(destination / GENERATED_APP, _sim_app_config(role_state))
        else:
            payload = _ui_config(
                role_state,
                source,
                security_view=security_views.get(role) if security_views else None,
            )
        if role in {"pilot", "sim"} and (destination / "config.yaml").is_file():
            bind_installed_data_paths(
                destination,
                role,
                runtime_data_root=Path("/opt/elesim/data"),
            )
        _write_yaml(destination / (GENERATED_RUNTIME if role in {"pilot", "sim"} else GENERATED_CONFIG), payload)
        _write_cyclonedds(destination / GENERATED_DDS, role_state.dds)
        written[role] = destination / (GENERATED_RUNTIME if role in {"pilot", "sim"} else GENERATED_CONFIG)
    return written


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration source is missing: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: YAML root must be an object")
    return dict(raw)


def _write_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=True)
    _atomic_text(path, rendered)


def preserve_config_metadata(source: Path, destination: Path) -> None:
    """Preserve access ACLs, failing before replacement if copying loses them."""
    acls = {
        name: os.getxattr(source, name)
        for name in os.listxattr(source)
        if name.startswith("system.posix_acl_")
    } if hasattr(os, "listxattr") else {}
    shutil.copystat(source, destination)
    for name, expected in acls.items():
        # copystat deliberately ignores some xattr permission errors. A Robot
        # service must not lose its read ACL after a successful-looking write.
        if os.getxattr(destination, name) != expected:
            raise PermissionError(f"could not preserve config ACL {name}: {source}")


def _atomic_text(path: Path, rendered: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        handle.write(rendered)
        temporary = Path(handle.name)
    try:
        if path.exists():
            preserve_config_metadata(path, temporary)
            os.utime(temporary, None)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _dds_payload(
    state: InstallState,
    role: str,
    *,
    security_view: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    vendor_config = (
        "/opt/elesim/config/cyclonedds.xml"
        if state.install_mode == "container"
        else str(generated_dds_config_path(state, role))
    )
    keystore = (
        str(security_view[0])
        if security_view is not None
        else str(app_keystore_path(state, role))
    )
    enclave = (
        security_view[1]
        if security_view is not None
        else dds_enclave(state, role)
    )
    return {
        "system_id": state.dds.system_id,
        "node_key": dds_node_key(state, role),
        "domain_id": state.dds.domain_id,
        "rmw_implementation": state.dds.rmw_implementation,
        "discovery_mode": state.dds.discovery_mode,
        "static_peers": list(state.dds.static_peers),
        "network_interface": state.dds.interface,
        "vendor_config": vendor_config,
        "security_profile": state.dds.security_profile,
        "security_provisioning": state.dds.security_provisioning,
        "security_generation": state.dds.security_generation,
        "keystore": keystore if state.dds.security_profile == "sros2" else "",
        "enclave": enclave,
    }


def _pilot_config(
    state: InstallState,
    source: Path,
    *,
    security_view: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    raw = _read_yaml(source)
    runtime = dict(raw.get("runtime") or {})
    runtime.pop("server_endpoint", None)
    runtime.update(
        {
            "role": "pilot",
            "endpoint_id": state.network.pilot_id,
            "active_target": state.network.sim_id,
        }
    )
    raw["runtime"] = runtime
    raw["dds"] = _dds_payload(state, "pilot", security_view=security_view)
    raw["rgbd"] = _rgbd_role_config(
        state,
        source_role="auto",
        local_handoff="source-dds-to-pilot",
    )
    raw.pop("security", None)
    return raw


def _ui_config(
    state: InstallState,
    source: Path,
    *,
    security_view: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    raw = _read_yaml(source)
    runtime = dict(raw.get("runtime") or {})
    runtime.pop("server_endpoint", None)
    runtime.update(
        {
            "endpoint_id": state.network.ui_id,
            "pilot_id": state.network.pilot_id,
            "sim_id": state.network.sim_id,
        }
    )
    raw["runtime"] = runtime
    raw["dds"] = _dds_payload(state, "ui", security_view=security_view)
    raw["rgbd"] = _rgbd_role_config(
        state,
        source_role="pilot",
        local_handoff="none",
    )
    presentation = raw.setdefault("presentation", {})
    presentation.setdefault("robot_camera_topic", rgbd_topic(state, "robot"))
    presentation.setdefault("robot_camera_right_topic", rgbd_right_topic(state, "robot"))
    raw.pop("security", None)
    return raw


def _sim_config(
    state: InstallState,
    source: Path,
    *,
    security_view: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    raw = _read_yaml(source)
    runtime = dict(raw.get("runtime") or {})
    runtime.pop("server_endpoint", None)
    streams = dict(runtime.get("streams") or {})
    for key in (
        "rgbd_bind",
        "rgbd_advertise",
        "observer_bind",
        "observer_advertise",
    ):
        streams.pop(key, None)
    streams.update(
        {
            "rgbd_topic": rgbd_topic(state, "sim"),
            "observer": (
                f"webrtc://{state.dds.system_id}/"
                f"{dds_node_key(state, 'sim')}/observer"
            ),
            "hand_eye_preview": (
                f"webrtc://{state.dds.system_id}/"
                f"{dds_node_key(state, 'sim')}/hand_eye_preview"
            ),
        }
    )
    runtime.update(
        {
            "role": "sim",
            "endpoint_id": state.network.sim_id,
            "streams": streams,
        }
    )
    raw["runtime"] = runtime
    raw["dds"] = _dds_payload(state, "sim", security_view=security_view)
    raw["rgbd"] = _rgbd_role_config(
        state,
        source_role="sim",
        local_handoff="source-dds-to-pilot",
    )
    raw.pop("security", None)
    turn = dict(raw.get("turn") or {})
    turn["urls"] = list(state.network.turn_urls)
    if (
        state.turn.managed
        and state.network.turn_urls
        and state.turn.secret_path is not None
    ):
        turn["realm"] = state.turn.realm
        turn["static_auth_secret_file"] = (
            "/run/secrets/turn.secret"
            if state.install_mode == "container"
            else str(state.turn.secret_path)
        )
        turn.pop("credential_file", None)
    elif state.turn.mode == "external" and state.turn.credential_path is not None:
        turn.pop("realm", None)
        turn.pop("static_auth_secret_file", None)
        turn["credential_file"] = (
            "/run/secrets/turn.credentials.json"
            if state.install_mode == "container"
            else str(state.turn.credential_path)
        )
    else:
        turn.pop("realm", None)
        turn.pop("static_auth_secret_file", None)
        turn.pop("credential_file", None)
    raw["turn"] = turn
    return raw


def _sim_app_config(state: InstallState) -> dict[str, Any]:
    mode = (
        "pc"
        if state.profile == "local-sim" and state.install_mode == "native"
        else "remote"
    )
    return {
        "schema_version": 1,
        "extends": "config.yaml",
        "mode": mode,
        # Keep installer-specific GPU selection inside the selected profile so
        # it wins over that profile's default without copying the full file.
        "profiles": {
            mode: {
                "simulation": {
                    "runtime": {
                        "use_gpu": state.compute.gpu_mode != "cpu",
                    }
                }
            }
        },
    }


def installed_uses_go2(state: InstallState) -> bool:
    path = generated_config_path(state, "robot")
    if not path.is_file():
        return True
    _reject_symlink_ancestors(path, name="existing Robot configuration")
    raw = _read_yaml(path)
    return (raw.get("runtime", {}).get("use_go2") is not False
            and raw.get("go2", {}).get("enabled") is not False)


def installed_robot_host_settings(state: InstallState) -> RobotHostSettings | None:
    if state.robot_host is not None:
        return state.robot_host.validate()
    installed = generated_config_path(state, "robot")
    if not installed.is_file():
        return None
    _reject_symlink_ancestors(installed, name="existing Robot configuration")
    existing = _read_yaml(installed).get("go2") or {}
    return RobotHostSettings(
        robot_user=existing["ipc_robot_user"], bridge_user=existing["ipc_bridge_user"],
        ros_workspace=Path(existing["ros_workspace"]),
        unitree_interface=existing["network_interface"], unitree_domain_id=existing["ros_domain_id"],
    ).validate()


def robot_arm_review(installed: Path) -> tuple[str, ...]:
    """Report calibration differences without printing operator-supplied values."""
    defaults = _read_yaml(installed.with_name("default.yaml"))
    actual = _read_yaml(installed)
    groups = {
        "mapping": ("mapping", (*defaults["mapping"], "linear_u_min", "roll_u_min",
                                "roll_u_max", "seg_u_min", "seg_u_max")),
        "limits": ("arm", ("linear_u_max_deg", "linear_u_limit_deg")),
        "speed": ("arm", ("profile_vel_linear", "profile_vel_roll", "profile_vel_seg1",
                          "profile_vel_seg2", "max_linear_m_s", "max_roll_rad_s", "max_bend_rad_s")),
        "acceleration": ("arm", ("profile_acc_linear", "profile_acc_roll",
                                 "profile_acc_seg1", "profile_acc_seg2")),
        "direction": ("arm", ("command_direction", "motor_direction")),
        "current": ("arm", ("current_limit_ma", "roll_current_limit_ma")),
        "baud": ("arm", ("baudrate",)),
    }
    changed = []
    fields = []
    for group, (section, keys) in groups.items():
        differences = [f"{section}.{key}" for key in keys
                       if actual[section].get(key) != defaults[section].get(key)]
        if differences:
            changed.append(group)
            fields.extend(differences)
    if not changed:
        return ()
    # Bootstrap hides bracketed detail and previews the last three lines on success.
    return (
        "[Robot arm] Fields differing from default.yaml: " + ", ".join(fields),
        "Robot arm differs from default.yaml",
        "Review " + ", ".join(changed),
        "Check apps/robot/config/installed.yaml before moving the arm.",
    )


def robot_default_current_ma(template: Path) -> int | None:
    """Read the previous release's template before refreshing a native installation."""
    _reject_symlink_ancestors(template, name="Robot default configuration")
    if not template.is_file():
        return None
    return _read_yaml(template).get("arm", {}).get("current_limit_ma")


def migrate_robot_roll(mapping: dict, previous: Mapping, target: Mapping) -> None:
    """Only the old implicit 0..360 profile inherits a new multi-turn default."""
    if (target.get("roll_u_min"), target.get("roll_u_max")) != (-180., 540.):
        return
    old_q = (previous.get("roll_q_min_rad"), previous.get("roll_q_max_rad"))
    if old_q == (None, None) or old_q == (-math.pi, math.pi):
        return
    implicit = "roll_u_min" not in previous and "roll_u_max" not in previous
    if implicit and old_q == (-math.pi/2, math.pi/2):
        for key in ("roll_u_min", "roll_u_max", "roll_q_min_rad", "roll_q_max_rad"):
            mapping[key] = target[key]
    else:
        # Do not mix retained single-turn joint limits with new shaft bounds.
        mapping["roll_u_min"] = previous.get("roll_u_min", 0.)
        mapping["roll_u_max"] = previous.get("roll_u_max", 360.)


def migrate_robot_current(arm: dict, previous_ma: int | None, target_ma: int | None) -> None:
    # Only the known Jetson profile crosses this release boundary. In particular,
    # never reinterpret a later operator edit or a network-only regeneration.
    if (previous_ma == 2500 and target_ma == 4400
            and arm.get("current_limit_ma") == 2500 and arm.get("roll_current_limit_ma") == 4400):
        arm["current_limit_ma"] = target_ma
        del arm["roll_current_limit_ma"]


def _robot_config(
    state: InstallState,
    source: Path,
    *,
    robot_host: RobotHostSettings | None = None,
    robot_profile: RobotProfile | None = None,
    previous_robot_current_ma: int | None = None,
) -> dict[str, Any]:
    raw = _read_yaml(source)
    runtime = dict(raw.get("runtime") or {})
    runtime.pop("server_endpoint", None)
    runtime.update({"endpoint_id": state.network.robot_id})
    raw["runtime"] = runtime
    camera = dict(raw.get("camera") or {})
    camera.pop("bind", None)
    camera.pop("advertise", None)
    camera["topic"] = rgbd_topic(state, "robot")
    if str(camera.get("backend", "realsense")).strip().lower() == "zed":
        camera["right_topic"] = rgbd_right_topic(state, "robot")
        camera.setdefault("rotate_180", False)
    else:
        camera.pop("right_topic", None)
    raw["camera"] = camera
    raw["rgbd"] = _rgbd_role_config(
        state,
        source_role="robot",
        local_handoff="source-dds-to-pilot",
    )
    robot_host = robot_host or installed_robot_host_settings(state)
    installed = source.parent / GENERATED_CONFIG
    if installed.is_file():
        _reject_symlink_ancestors(installed, name="existing Robot configuration")
        existing = _read_yaml(installed)
        for key in ("enabled", "pose_source", "pose_timeout_s", "fallback_position_xyz", "fallback_rpy",
                    "world_frame_offset_xyz", "world_frame_yaw_deg", "leg_sync"):
            if key in (existing.get("go2") or {}):
                raw["go2"][key] = existing["go2"][key]
        target_mapping = dict(raw["mapping"])
        target_current = raw["arm"].get("current_limit_ma")
        for section in ("arm", "mapping", "safety"):
            if isinstance(existing.get(section), Mapping):
                raw[section].update(existing[section])
        migrate_robot_roll(raw["mapping"], existing.get("mapping") or {}, target_mapping)
        migrate_robot_current(raw["arm"], previous_robot_current_ma, target_current)
        raw["camera"].update({key: value for key, value in (existing.get("camera") or {}).items()
                              if key not in {"topic", "right_topic"}})
        if raw["camera"].get("backend") == "zed":
            raw["camera"]["right_topic"] = rgbd_right_topic(state, "robot")
        else:
            raw["camera"].pop("right_topic", None)
        for key in ("device", "imu_device", "use_go2"):
            if key in (existing.get("runtime") or {}):
                raw["runtime"][key] = existing["runtime"][key]
    if robot_host is not None:
        host = robot_host.validate()
        go2 = dict(raw.get("go2") or {})
        go2.update(
            {
                "ros_workspace": str(host.ros_workspace.resolve()),
                "ipc_robot_user": host.robot_user,
                "ipc_bridge_user": host.bridge_user,
                "network_interface": host.unitree_interface,
                "ros_domain_id": int(host.unitree_domain_id),
            }
        )
        raw["go2"] = go2
    if robot_profile is not None:
        robot_profile.apply(raw)
    raw["dds"] = _dds_payload(state, "robot")
    raw.pop("security", None)
    return raw


def _write_cyclonedds(path: Path, dds: DdsSettings) -> None:
    root = ET.Element("CycloneDDS")
    domain = ET.SubElement(root, "Domain", {"id": str(dds.domain_id)})
    general = ET.SubElement(domain, "General")
    transport = _cyclonedds_transport(dds)
    if transport:
        # Cyclone DDS otherwise chooses its default address family.  A static
        # literal peer set gives us enough evidence to pin the family and
        # avoid advertising the other address on dual-stack VPN interfaces.
        ET.SubElement(general, "Transport").text = transport
    ET.SubElement(general, "AllowMulticast").text = (
        "true" if dds.discovery_mode == "multicast" else "false"
    )
    interface = str(dds.interface).strip()
    # ``automatic`` was accepted by older setup flows as a display value, but
    # CycloneDDS treats it as a literal interface name and refuses to create a
    # domain.  Omit the element to request the vendor's normal auto-selection.
    if interface.casefold() in {"automatic", "auto", "-"}:
        interface = ""
    if interface:
        interfaces = ET.SubElement(general, "Interfaces")
        ET.SubElement(
            interfaces,
            "NetworkInterface",
            {"name": interface},
        )
    discovery = ET.SubElement(domain, "Discovery")
    ET.SubElement(discovery, "ParticipantIndex").text = "auto"
    if dds.static_peers:
        peers = ET.SubElement(discovery, "Peers")
        for peer in dds.static_peers:
            ET.SubElement(peers, "Peer", {"Address": peer})
    ET.indent(root, space="  ")
    rendered = ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"
    _atomic_text(path, rendered)


def _cyclonedds_transport(dds: DdsSettings) -> str:
    """Return an explicit CycloneDDS transport for an unambiguous peer set.

    Hostnames and mixed address families are intentionally left to the vendor
    default: resolving them at installation time would make a generated
    topology stale when DNS or a VPN address changes.  Literal all-IPv4 and
    all-IPv6 static peers are safe to pin and must use one family consistently.
    """

    if dds.discovery_mode != "static" or not dds.static_peers:
        return ""
    try:
        versions = {
            ipaddress.ip_address(peer).version for peer in dds.static_peers
        }
    except ValueError:
        return ""
    if versions == {4}:
        return "udp"
    if versions == {6}:
        return "udp6"
    return ""


def write_cyclonedds_config(path: Path, dds: DdsSettings) -> Path:
    """Write a validated CycloneDDS vendor config for non-role environments."""

    dds.validate()
    _write_cyclonedds(path, dds)
    return path


__all__ = [
    "GENERATED_APP",
    "GENERATED_CONFIG",
    "GENERATED_DDS",
    "GENERATED_RUNTIME",
    "RobotHostSettings",
    "copy_app_config_tree",
    "dds_enclave",
    "dds_node_key",
    "generate_role_configs",
    "robot_arm_review",
    "generate_instance_configs",
    "generated_app_config_path",
    "generated_config_path",
    "generated_dds_config_path",
    "rgbd_broker_topic",
    "rgbd_broker_right_topic",
    "rgbd_broker_left_preview_topic",
    "rgbd_right_topic",
    "rgbd_topic",
    "app_keystore_path",
    "app_directory",
    "write_cyclonedds_config",
]
