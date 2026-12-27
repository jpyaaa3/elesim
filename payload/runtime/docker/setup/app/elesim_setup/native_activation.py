"""Read the host's Native migration receipt and interlock registration with use.

Only a privileged, operator-managed migration may provision these host-wide
files. The systemd entry point never installs or starts a unit itself.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat
import subprocess
from typing import Iterator

from ._security_storage import file_sha256, read_json_object, require_regular_file
from .native_releases import native_installation


_RECEIPT = Path("/etc/elesim/native-activation.json")
_LOCK = Path("/run/lock/elesim-robot.lock")
_UNITS = ("elesim-robot.service", "elesim-unitree-bridge.service")
_UNIT_DIR = Path("/etc/systemd/system")
_DROPIN = "90-elesim-native.conf"
_TICKET = Path("/run/elesim/native-activation.json")


def refuse_legacy_refresh(prefix: Path, *, allow_control: bool = False) -> None:
    # A failed or incomplete migration must not unlock the shared app either.
    if (os.path.lexists(_RECEIPT)
            or (not allow_control and os.path.lexists(prefix / "native/control.json"))
            or any(os.path.lexists(_UNIT_DIR / (name + ".d") / _DROPIN) for name in _UNITS)
            or any((prefix / "native/instances").glob("*/state.json"))):
        raise ValueError("native instance registration exists; legacy Robot refresh refused")


def control_python(prefix: Path) -> Path:
    from ._security_storage import validate_generation

    path = prefix / "native/control.json"
    if not os.path.lexists(path):
        return prefix / "tools/venv/bin/python"
    record = read_json_object(path)
    _, owner = native_installation(prefix)
    if record.get("ready") is not True or record["install_uuid"] != owner.install_uuid:
        raise ValueError("incomplete native management migration")
    validate_generation(record["job"])
    return require_regular_file(prefix / "native/tools" / record["job"] / "venv/bin/python")


def _dropin(prefix: Path, unit: str) -> str:
    from .installer import _systemd_quote

    if "$" in str(prefix):
        raise ValueError("unsupported systemd expansion in native path")
    role = unit.removeprefix("elesim-").removesuffix(".service")
    python = _systemd_quote(control_python(prefix))
    return (f"[Unit]\nConditionPathExists={_TICKET}\n\n[Service]\nRestart=no\nExecStart=\n"
            f"ExecStart={python} -I -B -m elesim_setup.native_activation "
            f"--prefix {_systemd_quote(prefix)} --role {role}\n")


def _owned_units(owner) -> dict[str, str]:
    units = {unit.name: unit.sha256 for unit in owner.systemd_units
             if unit.destination == str(_UNIT_DIR / unit.name)}
    if set(units) != set(_UNITS) or len(owner.systemd_units) != len(units):
        raise ValueError("native migration requires both owned Robot systemd units")
    return units


def verify_base_units(prefix: Path) -> None:
    """Never overwrite controls for foreign or locally modified service units."""
    _, owner = native_installation(prefix)
    for name, digest in _owned_units(owner).items():
        if (file_sha256(_host_file(_UNIT_DIR / name)) != digest
                or any((_UNIT_DIR / (name + ".d")).glob("*.conf"))):
            raise ValueError(f"unmanaged service or pre-existing drop-in: {name}")


def migration_draft(prefix: Path, sha: str, destination: Path) -> None:
    from ._security_storage import atomic_json
    from .configuration import _read_yaml
    from .native_access import service_users

    state, owner = native_installation(prefix)
    units = _owned_units(owner)
    destination.mkdir(mode=0o700)
    for name in units:
        directory = destination / (name + ".d")
        directory.mkdir()
        (directory / _DROPIN).write_text(_dropin(prefix, name), encoding="utf-8")
    locks = (_LOCK, _LOCK.with_name("elesim-lifecycle.lock"),
             *(_LOCK.with_name(name.removesuffix(".service") + ".role.lock") for name in units))
    (destination / "elesim-native.conf").write_text(
        f"d {_TICKET.parent} 0755 root root -\n"
        + "".join(f"f {path} 0644 root root -\n" for path in locks), encoding="utf-8")
    atomic_json(destination / "native-activation.json", {
        "schema_version": 1, "prefix": str(prefix), "install_uuid": owner.install_uuid,
        "repository": state.source_repository, "trusted_revisions": [sha], "units": units,
        "lock": str(_LOCK), "grant_native_acl": False,
        "service_users": service_users(_read_yaml(prefix / "apps/robot/config/installed.yaml")),
    })


def require_inactive_units() -> None:
    for name in _UNITS:
        result = subprocess.run(
            ["/usr/bin/systemctl", "show", "--property=ActiveState", "--value", name],
            text=True, capture_output=True, check=True, timeout=10,
        )
        if result.stdout.strip() != "inactive":
            raise ValueError(f"native service must be inactive: {name}")


def _host_file(path: Path) -> Path:
    info = require_regular_file(path).lstat()
    if (info.st_uid or info.st_mode & 0o022 or info.st_nlink != 1
            or any(p.stat().st_uid or p.stat().st_mode & 0o022 for p in path.parents)):
        raise ValueError(f"untrusted native migration file: {path}")
    return path


def native_migration_ready(prefix: Path) -> bool:
    """Old units refer to a shared venv and must never accept instance pins."""
    _, owner = native_installation(prefix)
    if not os.path.lexists(_RECEIPT):
        return False
    receipt = read_json_object(_host_file(_RECEIPT))
    if (receipt.get("schema_version") != 1 or receipt.get("install_uuid") != owner.install_uuid
            or receipt.get("prefix") != str(prefix) or receipt.get("lock") != str(_LOCK)):
        return False
    units = _owned_units(owner)
    if receipt.get("units") != units:
        return False
    for name, digest in units.items():
        unit = _host_file(_UNIT_DIR / name)
        directory = _UNIT_DIR / (name + ".d")
        override = _host_file(directory / _DROPIN)
        role = name.removeprefix("elesim-").removesuffix(".service")
        user = receipt.get("service_users", {}).get(role)
        if (file_sha256(unit) != digest
                or (user and f"User={user}" not in unit.read_text(encoding="utf-8").splitlines())
                or set(directory.glob("*.conf")) != {override}
                or override.read_text(encoding="utf-8") != _dropin(prefix, name)):
            return False
    return all(p.is_file() and not p.is_symlink() for p in (
        _LOCK, _LOCK.with_name("elesim-lifecycle.lock"), _LOCK.with_name("elesim-robot.role.lock"),
        _LOCK.with_name("elesim-unitree-bridge.role.lock"),
    ))


@contextmanager
def stopped_native_host(prefix: Path) -> Iterator[None]:
    """Coordinate with the migrated launcher's lifetime lock, across prefixes."""
    if not native_migration_ready(prefix):
        raise ValueError("native instance activation requires host migration")
    try:
        with _lifetime_fd(_LOCK, fcntl.LOCK_EX):
            if not native_migration_ready(prefix):
                raise ValueError("native host changed during registration")
            require_inactive_units()
            yield
    except BlockingIOError as exc:
        raise RuntimeError("native device is owned by a running instance") from exc


def native_revision_allowed(prefix: Path, sha: str) -> bool:
    """Only locally approved commits may run build scripts on a Robot host."""
    if not native_migration_ready(prefix):
        return False
    receipt = read_json_object(_host_file(_RECEIPT))
    state, _ = native_installation(prefix)
    allowed = receipt.get("trusted_revisions")
    return (receipt.get("repository") == state.source_repository
            and isinstance(allowed, list) and sha in allowed)


def native_fence(prefix: Path, system: str) -> Path:
    from ._security_storage import secure_absolute, validate_system_id

    validate_system_id(system)
    return secure_absolute(prefix / "native/instances" / system / "update.json")


@contextmanager
def _lifetime_fd(path: Path, how: int) -> Iterator[int]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid or info.st_nlink != 1:
            raise ValueError("invalid native service lock")
        fcntl.flock(fd, how | fcntl.LOCK_NB)
        if not os.path.samestat(info, path.lstat()):
            raise ValueError("native service lock changed")
        yield fd
    finally:
        os.close(fd)


def device_occupied(prefix: Path) -> bool:
    if not native_migration_ready(prefix):
        raise ValueError("native activation is not provisioned")
    try:
        with _lifetime_fd(_LOCK, fcntl.LOCK_EX):
            require_inactive_units()
            return False
    except BlockingIOError:
        return True


# Provisioned for one boot and deployment by the local operator. It is not a
# persistent 'current' link and cannot be supplied through the update RPC.
def _ticket(prefix: Path) -> dict:
    from ._security_storage import validate_system_id
    import re

    _, owner = native_installation(prefix)
    token = read_json_object(_host_file(_TICKET))
    if (token.get("install_uuid") != owner.install_uuid or token.get("prefix") != str(prefix)
            or not re.fullmatch(r"[0-9a-f]{32}", token.get("deployment", ""))
            or not re.fullmatch(r"[0-9a-f]{64}", token.get("key", ""))
            or token.get("boot_id") != Path("/proc/sys/kernel/random/boot_id").read_text().strip()):
        raise ValueError("native activation ticket is stale")
    validate_system_id(token["system"])
    return token


def _launch_environment(role: str, config: dict) -> dict[str, str]:
    # The local bridge reconstitutes its own private ROS domain from the
    # installed config. Never export operator DDS credentials to that process.
    env = {k: os.environ[k] for k in ("HOME", "LANG", "NOTIFY_SOCKET", "ROS_LOG_DIR") if k in os.environ}
    env.update(PATH="/usr/local/bin:/usr/bin:/bin", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    if role == "robot":
        dds = config["dds"]
        env.update(
            ELESIM_SYSTEM_ID=dds["system_id"], ELESIM_DDS_DISCOVERY_MODE=dds["discovery_mode"],
            ELESIM_DDS_STATIC_PEERS=",".join(dds["static_peers"]),
            ELESIM_DDS_NETWORK_INTERFACE=dds["network_interface"],
            ELESIM_DDS_SECURITY_PROFILE=dds["security_profile"],
            ROS_DOMAIN_ID=str(dds["domain_id"]), RMW_IMPLEMENTATION=dds["rmw_implementation"],
            ROS_LOCALHOST_ONLY="0", CYCLONEDDS_URI="file://" + dds["vendor_config"],
            ELESIM_DDS_VENDOR_CONFIG=dds["vendor_config"], ROS_SECURITY_ENABLE="false",
        )
        if dds["security_profile"] == "sros2":
            env.update(ROS_SECURITY_ENABLE="true", ROS_SECURITY_STRATEGY="Enforce",
                       ROS_SECURITY_KEYSTORE=dds["keystore"], ELESIM_DDS_ENCLAVE=dds["enclave"])
    return env


def launch_native(prefix: Path, role: str) -> None:
    """Only used by separately provisioned units. Keep both locks across exec."""
    import pwd
    from .configuration import _read_yaml
    from .native_instances import launch_pin
    from .native_releases import _digest
    from .security_provisioning import provisioning_required_path

    if role not in ("robot", "unitree-bridge") or not native_migration_ready(prefix):
        raise ValueError("native role or installation is not provisioned")
    state, _ = native_installation(prefix)
    if os.path.lexists(provisioning_required_path(state)):
        raise ValueError("managed security provisioning is incomplete")
    # Provisioning must hold the same host lock exclusively to issue/revoke a
    # ticket. Both services read that immutable ticket while holding shared locks.
    role_path = _LOCK.with_name(f"elesim-{role}.role.lock")
    with _lifetime_fd(_LOCK, fcntl.LOCK_SH) as lifetime, _lifetime_fd(role_path, fcntl.LOCK_EX) as single:
        ticket = _ticket(prefix)
        system = ticket["system"]
        if os.path.lexists(native_fence(prefix, system)):
            raise ValueError("native transaction in recovery")
        pin = launch_pin(prefix, system, role)
        if (not pin or ticket.get("binding") != _digest(pin) or ticket.get("key") != pin["key"]
                or not native_revision_allowed(prefix, pin["sha"])):
            raise ValueError("native activation ticket does not match selected version")
        release = prefix / "native/releases" / pin["key"]
        config = prefix / "native/instances" / system / "generations" / pin["job_id"] / "installed.yaml"
        data = _read_yaml(config)
        go2 = data["go2"]
        if role == "unitree-bridge" and not (data["runtime"]["use_go2"] and go2["enabled"]):
            raise ValueError("Unitree bridge disabled")
        user = go2["ipc_robot_user" if role == "robot" else "ipc_bridge_user"]
        if pwd.getpwnam(user).pw_uid != os.geteuid():
            raise ValueError("native service user mismatch")
        env = _launch_environment(role, data)
        argv = ["/bin/bash", "-ec", 'source /opt/ros/humble/setup.bash\nsource "$1"\nexec "$2" --config "$3"',
                "elesim-native-launch", str(release / "ros/install/local_setup.bash"),
                str(release / "venv/bin" / f"elesim-{role}"), str(config)]
        os.set_inheritable(lifetime, True)
        os.set_inheritable(single, True)
        os.execve(argv[0], argv, env)


def main() -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="elesim-native-launch")
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--role", choices=("robot", "unitree-bridge"), required=True)
    args = parser.parse_args()
    try:
        launch_native(args.prefix, args.role)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        print(f"native startup refused: {exc}", file=sys.stderr)
    return 78


if __name__ == "__main__":
    raise SystemExit(main())
