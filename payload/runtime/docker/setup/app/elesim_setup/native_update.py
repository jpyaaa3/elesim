"""Native host participant for the operator's version transaction."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

from ._security_storage import atomic_json, read_json_object, secure_absolute
from .install_transaction import installation_lock
from .native_access import check_access, publish_record
from .instance_update import _hex, digest
from .native_activation import (
    device_occupied, native_fence, native_revision_allowed, stopped_native_host,
)
from .native_instances import (
    _validate_binding, binding_identity, native_status, restage_native_binding, select_native_instance,
)
from .native_releases import publish_native_candidate, verify_native_release
from .releases import runtime_data_digest
from .source_target import checkout_source

if TYPE_CHECKING:
    from .instance_update import HostUpdate


def _snapshot(host: HostUpdate, status: dict) -> dict:
    pin = status["selected"] or {}
    prefix = host.prefix
    fence = native_fence(prefix, host.system)
    blocked = ""
    endpoint = host.state.network.robot_id
    security = host.state.dds.security_profile
    if status["migration_required"] or not pin:
        blocked = "Native Robot host migration and verified instance registration required"
    elif not native_revision_allowed(prefix, pin["sha"]):
        blocked = "Native Robot selected commit is not authorized by the local migration receipt"
    else:
        identity = binding_identity(prefix, host.system, pin)
        security = identity["dds"]["security_profile"]
        endpoint = identity["network"]["robot_id"]
    busy = None if blocked else device_occupied(prefix)
    row = dict(
        version=1, uuid=status["install_uuid"], repository=host.state.source_repository,
        mode="native", root=str(prefix), key=pin.get("key", ""),
        revision="git-" + pin["sha"] if pin else "", generation=pin.get("generation", ""),
        active=busy, occupied=busy, fingerprint=digest(pin), endpoints={"robot": endpoint},
        security=security, fence=read_json_object(fence)["job"] if fence.exists() else "",
    )
    if blocked:
        row["blocked"] = blocked
    else:
        row.update(identity)
        manifest = read_json_object(prefix / "native/releases" / pin["key"] / "manifest.json")
        row["platform"] = manifest["inputs"]["platform"]
        if busy:
            from .native_lifecycle import lifecycle
            status_row = lifecycle(prefix, host.system, status["install_uuid"], "status")
            row["owner"] = status_row["owner"]
            row["active"] = row["owner"] == host.system
            if not row["active"] or status_row["state"] != "running":
                row["blocked"] = "another native instance is active or service ownership is uncertain"
    return row


def _prepare(host: HostUpdate, job: str, sha: str, pin: dict, reuse: str) -> dict:
    path = secure_absolute(host.jobs / job)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    receipt = path / "native-prepared.json"
    if receipt.exists():
        saved = read_json_object(receipt)
        if (saved["system"] != host.system or saved["sha"] != sha
                or saved["before"] != pin or (reuse and saved["target"]["key"] != reuse)):
            raise ValueError("native prepare inputs changed")
        target = saved["target"]
        _validate_binding(host.prefix, host.system, target)
    else:
        if reuse or pin["sha"] == sha:
            key = reuse or pin["key"]
            verify_native_release(host.prefix, key, sha)
        else:
            source = secure_absolute(path / "source")
            if not source.exists():
                checkout_source(host.state.source_repository, sha, source)
                atomic_json(path / "checkout.json", {"sha": sha, "digest": runtime_data_digest(source)})
            elif read_json_object(path / "checkout.json") != {"sha": sha, "digest": runtime_data_digest(source)}:
                raise ValueError("incomplete or changed native checkout")
            key = publish_native_candidate(host.prefix, source, sha, job)
        if key == pin["key"]:
            target = pin
        else:
            target = restage_native_binding(host.prefix, host.system, key, sha, job, pin)
        atomic_json(receipt, dict(job=job, sha=sha, system=host.system, before=pin, target=target))
        if not reuse and pin["sha"] != sha:
            # Only this operation's authenticated checkout, never a worktree.
            checkout = read_json_object(path / "checkout.json")
            if checkout == {"sha": sha, "digest": runtime_data_digest(source)}:
                shutil.rmtree(source)
    return {"key": target["key"], "revision": "git-" + sha}


def execute_native(host: HostUpdate, request: dict) -> dict:
    prefix, system = host.prefix, host.system
    op = request["op"]
    try:
        status = native_status(prefix, system)
        current = _snapshot(host, status)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        if op != "inspect":
            raise
        return dict(version=1, uuid=host.owner.install_uuid, mode="native", root=str(prefix),
                    repository=host.state.source_repository, active=None, occupied=None, key="",
                    revision="", fence="", blocked=f"native registration unavailable: {exc}")
    if op == "check-start":
        from .native_activation import _ticket
        from .native_releases import _digest
        ticket = _ticket(prefix)
        if (current.get("blocked") or current["fence"] or current["active"] is not False
                or ticket["system"] != system or ticket["binding"] != _digest(status["selected"])
                or ticket["key"] != current["key"]):
            raise ValueError("the selected Robot version needs a valid activation ticket")
        if (("dds" in request and current["dds"] != request["dds"])
                or ("robot_id" in request and current["endpoints"]["robot"] != request["robot_id"])):
            raise ValueError("native Robot DDS topology or endpoint changed")
        check_access(prefix, system, status["selected"])
        return current
    if op == "inspect":
        if "sha" in request:
            candidate = _hex(request["sha"], 40)
            if not current.get("blocked") and not native_revision_allowed(prefix, candidate):
                current["blocked"] = "Native Robot candidate commit is not authorized on this host"
        if request.get("reuse") and not current.get("blocked"):
            try:
                key = _hex(request["reuse"], 64)
                verify_native_release(prefix, key, _hex(request.get("sha"), 40))
            except (ValueError, OSError, RuntimeError) as exc:
                current["blocked"] = f"native rollback artifact unavailable: {exc}"
        if request.get("robot_id") and current["endpoints"]["robot"] != request["robot_id"]:
            current["blocked"] = "native Robot endpoint changed"
        return current
    if current.get("blocked") or current["uuid"] != request["uuid"]:
        raise ValueError(current.get("blocked") or "native installation changed")
    job, sha = _hex(request["job"], 32), _hex(request["sha"], 40)
    pin = status["selected"]
    if request.get("robot_id") and current["endpoints"]["robot"] != request["robot_id"]:
        raise ValueError("native endpoint changed")
    if op in ("prepare", "lock", "select") and not native_revision_allowed(prefix, sha):
        raise ValueError("native candidate commit is not authorized for this Robot host")
    if op == "prepare":
        if current["fence"] or current["fingerprint"] != request["fingerprint"]:
            raise ValueError("native instance changed or in recovery")
        return _prepare(host, job, sha, pin, request.get("reuse", ""))
    if op == "finish":
        keep = [_hex(k, 64) for k in request["keep"]]
        if pin["key"] not in keep or current["fence"] not in ("", job):
            raise ValueError("cannot release an active native pin")
        # Conservatively retain all candidate directories. Cleanup is separate.
        return {"retained": keep}

    path = native_fence(prefix, system)
    if op in ("restore", "unlock") and not current["fence"]:
        if op == "unlock":
            return {"released": True}
        if digest(pin) == request["fingerprint"]:
            return {"restored": True}
    with installation_lock(prefix, host.state.bin_path), stopped_native_host(prefix):
        actual = native_status(prefix, system)
        if actual["install_uuid"] != request["uuid"] or actual["selected"] != pin:
            raise ValueError("native installation or selection changed")
        fence = read_json_object(path) if path.exists() else None
        if fence and (fence["job"] != job or fence["sha"] != sha):
            raise ValueError("conflicting native update intent")
        if op == "unlock":
            if fence:
                if pin not in (fence["before"], fence["target"]):
                    raise ValueError("unknown native state during unlock")
                path.unlink()
            return {"released": True}
        if op == "lock":
            record = read_json_object(host.jobs / job / "native-prepared.json")
            target = record["target"]
            if (request["fingerprint"] != digest(pin) or record["before"] != pin
                    or record["job"] != job or record["system"] != system
                    or record["sha"] != sha or target["sha"] != sha
                    or target["key"] != _hex(request["key"], 64)
                    or (fence is not None and fence != record)):
                raise ValueError("native preparation changed")
            _validate_binding(prefix, system, target)
            publish_record(path, record)
            return {"locked": job}
        if op == "restore" and not fence and digest(pin) == request["fingerprint"]:
            return {"restored": True}
        if (op not in ("select", "restore") or not fence
                or pin not in (fence["before"], fence["target"])):
            raise ValueError("native pin cannot be selected outside its transaction")
        desired = fence["before" if op == "restore" else "target"]
    select_native_instance(prefix, system, desired, pin, transaction=job)
    return _snapshot(host, native_status(prefix, system))
