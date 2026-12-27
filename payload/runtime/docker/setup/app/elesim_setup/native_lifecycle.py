"""Scoped native lifecycle. Only the local administrator can issue the owner ticket."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import re
import subprocess
import time

import elesim_setup.native_activation as activation
from ._security_storage import read_json_object, validate_system_id
from .native_access import check_access
from .native_instances import binding_identity, native_status
from .native_releases import _digest, native_installation


def _show(unit: str) -> dict[str, str]:
    result = subprocess.run(
        ["/usr/bin/systemctl", "show", "--property=LoadState,ActiveState,MainPID,InvocationID,"
         "FragmentPath,DropInPaths,NeedDaemonReload", unit],
        text=True, capture_output=True, check=True, timeout=10,
    )
    data = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    dropin = activation._UNIT_DIR / (unit + ".d") / activation._DROPIN
    if (data.get("LoadState") != "loaded" or data.get("NeedDaemonReload") != "no"
            or data.get("FragmentPath") != str(activation._UNIT_DIR / unit)
            or data.get("DropInPaths") != str(dropin)):
        raise ValueError(f"unexpected loaded native service definition: {unit}")
    return data


def _held(unit: str) -> bool:
    path = activation._LOCK.with_name(unit.removesuffix(".service") + ".role.lock")
    try:
        with activation._lifetime_fd(path, fcntl.LOCK_EX):
            return False
    except BlockingIOError:
        return True


def _owner(prefix: Path) -> tuple[dict, dict]:
    token = activation._ticket(prefix)
    root = prefix / "native/instances" / token["system"]
    record = read_json_object(root / "state.json")
    pin = record.get("selected")
    if (record.get("install_uuid") != token["install_uuid"] or record.get("system") != token["system"]
            or not pin or pin["key"] != token["key"] or token["binding"] != _digest(pin)):
        raise ValueError("native owner no longer matches the registered deployment")
    return token, pin


def _observe(prefix: Path, system: str) -> dict:
    # Called under the shared lifetime lock. A launcher's per-role lock is
    # inherited across exec. A ticket alone is an authorization, never liveness.
    units = {}
    for name in activation._UNITS:
        data = _show(name)
        active = data["ActiveState"]
        held = _held(name)
        if active == "inactive" and not held and data["MainPID"] == "0":
            continue
        if not held or active != "active" or int(data["MainPID"]) <= 0:
            raise RuntimeError(f"unconfirmed native owner or unfinished service transition: {name}")
        units[name] = data
    selected = prefix / "native/instances" / system / "state.json"
    row = dict(state="inactive" if selected.is_file() else "unregistered", registered=selected.is_file(),
               running_roles=[], containers_present=True, owner="", key="", revision="", detail="",
               occupied=bool(units), deployment="", invocations={})
    if not units:
        return row
    ticket, pin = _owner(prefix)
    owner = ticket["system"]
    if owner != system:
        row.update(state="degraded", owner=owner, detail=f"native hardware is owned by {owner}")
        return row
    from .configuration import _read_yaml
    from .native_access import service_users
    config = selected.parent / "generations" / pin["job_id"] / "installed.yaml"
    expected = {"elesim-" + role + ".service" for role in service_users(_read_yaml(config))}
    row.update(state="running" if expected == set(units) else "degraded", owner=owner,
               key=pin["key"], revision="git-" + pin["sha"], deployment=ticket["deployment"],
               running_roles=["robot"] if "elesim-robot.service" in units else [],
               invocations={unit: data["InvocationID"] for unit, data in units.items()})
    return row


def _request(action: str) -> None:
    if action not in {"start", "stop"}:
        raise ValueError("unsupported native lifecycle operation")
    # No shell, user-supplied service name or new sudo policy.
    subprocess.run(["sudo", "-n", "systemctl", action, "elesim-robot.service"],
                   check=True, timeout=60, stdin=subprocess.DEVNULL)


def _wait(prefix: Path, system: str, target: str) -> dict:
    deadline = time.monotonic() + 30
    while True:
        try:
            row = _observe(prefix, system)
            if row["state"] == target:
                return row
        except RuntimeError:
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError("native service transition was not confirmed")
        time.sleep(0.2)


def lifecycle(prefix: Path, system: str, uuid: str, action: str) -> dict:
    validate_system_id(system)
    _, owner = native_installation(prefix)
    if uuid != owner.install_uuid or not activation.native_migration_ready(prefix):
        raise ValueError("missing native migration or mismatched installation UUID")
    if action not in {"status", "start", "stop", "logs"}:
        raise ValueError("unknown native lifecycle operation")
    command = activation._LOCK.with_name("elesim-lifecycle.lock")
    # Serialize management calls across every prefix. The SH lock prevents
    # admin ticket replacement or pin promotion throughout systemctl dispatch.
    with activation._lifetime_fd(command, fcntl.LOCK_EX), activation._lifetime_fd(
        activation._LOCK, fcntl.LOCK_SH
    ):
        row = _observe(prefix, system)
        if action == "status":
            if row["registered"]:
                pin = native_status(prefix, system)["selected"]
                if pin:
                    row.update(binding_identity(prefix, system, pin))
                    row.update(key=pin["key"], revision="git-" + pin["sha"])
            return row
        if not row["registered"] or row["owner"] not in ("", system):
            raise ValueError("native lifecycle request does not own this Robot")
        if action == "start":
            if row["occupied"] or os.path.lexists(activation.native_fence(prefix, system)):
                raise ValueError("native device occupied or in recovery")
            token, pin = _owner(prefix)
            if (token["system"] != system or not activation.native_revision_allowed(prefix, pin["sha"])
                    or native_status(prefix, system)["selected"] != pin):
                raise ValueError("native activation belongs to a different deployment")
            check_access(prefix, system, pin)
            _request(action)
            return _wait(prefix, system, "running")
        if row["owner"] != system:
            if action == "stop" and row["state"] == "inactive":
                return row
            raise ValueError("no live native owner for this request")
        if action == "stop":
            _request(action)
            return _wait(prefix, system, "inactive")
        for invocation in row["invocations"].values():
            if not re.fullmatch("[a-f0-9]{32}", invocation):
                raise ValueError("missing native service invocation ID")
            subprocess.run(["journalctl", "--no-pager", "-n", "200",
                            "_SYSTEMD_INVOCATION_ID=" + invocation], check=True, timeout=15)
        return row
