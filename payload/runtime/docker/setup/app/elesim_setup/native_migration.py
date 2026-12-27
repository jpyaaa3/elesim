"""Offline, operator-invoked native management upgrade with exact rollback.

The legacy application's venv, ROS, configuration, service files and tools stay
in place. Only owned bin entries and their ownership hashes are switched.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import tempfile

from ._security_storage import (
    EnclaveIdentity, atomic_json, copy_secure_tree, file_sha256, fsync_directory, harden_tree,
    read_json_object, require_regular_file, secure_absolute, validate_generation, validate_system_id,
    validate_tree, verify_bundle,
)
from .install_transaction import installation_lock
from .demo_profile import require_standard_source
from .native_activation import require_inactive_units
from .native_releases import _digest, _host, _run, native_installation
from .ownership import WrapperOwnership, _ownership_manifest_lock
from .source_target import checkout_source


def management_wrapper(prefix: Path, python: Path) -> str:
    return ("#!/usr/bin/env bash\nset -euo pipefail\n"
            f"exec {shlex.quote(str(python))} -I -B -m elesim_setup.native_instances "
            f"--prefix {shlex.quote(str(prefix))} \"$@\"\n")


def _wrappers(owner, python: Path) -> dict[str, bytes]:
    wrappers = {}
    prefix = owner.prefix_path
    for wrapper in owner.wrappers:
        p = require_regular_file(Path(wrapper.path))
        if p.parent != owner.bin_path or file_sha256(p) != wrapper.sha256:
            raise ValueError(f"legacy wrapper changed: {p.name}")
        text = p.read_bytes()
        header, sep, body = text.partition(b"\n")
        if not sep or not header.startswith(b"#!") or b"bash" not in header:
            raise ValueError(f"unsupported legacy wrapper: {p.name}")
        guard = ""
        if p.name == "elesim":
            guard = (
                'if [[ "${1:-}" == _version-host ]]; then\n'
                f'  exec {shlex.quote(str(python))} -I -B -m elesim_connections.instance_update '
                f'--prefix {shlex.quote(str(prefix))} "$@"\nfi\n'
            )
        elif p.name == "elesim-net":
            guard = 'for arg in "$@"; do if [[ $arg == configure ]]; then exit 78; fi; done\n'
        elif p.name == "elesim-status":
            guard = 'if [[ ${1:-} != --gpu-devices ]]; then exit 78; fi\n'
        elif p.name in {"elesim-update", "elesim-up", "elesim-down", "elesim-logs",
                        "elesim-unitree-bridge", "elesim-robot", "elesim-setup", "elesim-uninstall"}:
            guard = "echo 'Native management migrated. Use the scoped manager or undo migration.' >&2\nexit 78\n"
        if guard:
            wrappers[p.name] = header + sep + guard.encode() + body
    if not {"elesim", "elesim-robot", "elesim-unitree-bridge", "elesim-update"} <= wrappers.keys():
        raise ValueError("incomplete legacy native wrappers")
    if os.path.lexists(owner.bin_path / "elesim-native"):
        raise ValueError("native management wrapper already present")
    wrappers["elesim-native"] = management_wrapper(prefix, python).encode()
    return wrappers


def _build_tools(root: Path, checkout: Path, wheels: Path) -> None:
    import sys

    validate_tree(wheels)
    python = root / "venv/bin/python"
    project = checkout / "payload/runtime/docker/setup/app"
    base = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    _run(root, base, "-m", "venv", "--copies", root / "venv")
    _run(root, python, "-m", "pip", "install", "--no-index", "--only-binary=:all:",
         "--find-links", wheels, "pip", "setuptools>=68,<80", "wheel", "packaging>=24.2,<26",
         "-r", project / "requirements.lock")
    for source in (checkout / "payload/runtime/common/protocol", project):
        _run(root, python, "-m", "pip", "install", "--no-index", "--no-deps", "--no-build-isolation", source)
    _run(root, python, "-m", "pip", "check")
    _run(root, python, "-I", "-B", "-c",
         "from elesim_setup import native_activation, native_instances, native_lifecycle, native_update; "
         "from elesim_connections.instance_update import main")


def _fingerprint(prefix: Path) -> dict:
    # Keep legacy recovery evidence independent of any guessed Git revision.
    files = {}
    for name in ("apps/robot", "ros", "tools"):
        base = secure_absolute(prefix / name)
        if not base.is_dir():
            raise ValueError(f"missing native legacy tree: {name}")
        for p in base.rglob("*"):
            if p.is_symlink():
                files[str(p.relative_to(prefix))] = {"link": os.readlink(p)}
            elif p.is_file():
                files[str(p.relative_to(prefix))] = file_sha256(p)
            elif not p.is_dir():
                raise ValueError(f"unexpected native legacy artifact: {p}")
    files["install-state.json"] = file_sha256(prefix / "install-state.json")
    return files


def _replace(path: Path, content: bytes, mode: int) -> None:
    secure_absolute(path)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fchmod(stream.fileno(), mode)
            os.fsync(stream.fileno())
            os.replace(tmp, path)
            fsync_directory(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _guard(prefix: Path) -> None:
    from .native_activation import refuse_legacy_refresh, verify_base_units
    refuse_legacy_refresh(prefix, allow_control=True)
    verify_base_units(prefix)
    require_inactive_units()


def migrate_tools(prefix: Path, job: str, repository: Path, sha: str, wheelhouse: Path) -> dict:
    validate_generation(job)
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("native management requires a verified full SHA")
    _host()
    state, owner = native_installation(prefix)
    root = secure_absolute(prefix / "native/tools" / job)
    backup = secure_absolute(prefix / "native/migrations" / job)
    control = secure_absolute(prefix / "native/control.json")
    with installation_lock(prefix, state.bin_path), _ownership_manifest_lock(owner.path):
        _guard(prefix)
        if control.exists() or native_installation(prefix) != (state, owner):
            raise ValueError("native installation already migrated or changed")
        python = root / "venv/bin/python"
        wrappers = _wrappers(owner, python)
        before = _fingerprint(prefix)
        backup.mkdir(mode=0o700, parents=True)
        root.mkdir(mode=0o700, parents=True)
        with tempfile.TemporaryDirectory(dir=backup) as work:
            source = Path(work) / "source"
            checkout_source(secure_absolute(repository), sha, source)
            require_standard_source(source)
            _build_tools(root, source, secure_absolute(wheelhouse))
        _guard(prefix)
        if _fingerprint(prefix) != before or _wrappers(owner, python) != wrappers:
            raise ValueError("native legacy files changed during control build")
        atomic_json(backup / "legacy.json", before)
        entries = {w.path: w for w in owner.wrappers}
        for name, content in wrappers.items():
            path = str(owner.bin_path / name)
            entries[path] = WrapperOwnership(path, _hash(content))
        updated = replace(owner, wrappers=tuple(entries.values())).validate()
        manifest = json.dumps(updated.to_dict(), sort_keys=True, indent=2).encode() + b"\n"
        targets = {owner.bin_path / n: b for n, b in wrappers.items()}
        targets[owner.path] = manifest
        changes = {}
        for target, content in targets.items():
            exists = target.exists()
            if exists:
                (backup / target.name).write_bytes(require_regular_file(target).read_bytes())
            changes[target.name] = {
                "old": file_sha256(backup / target.name) if exists else None,
                "new": _hash(content), "mode": target.stat().st_mode & 0o777 if exists else 0o755,
            }
        journal = dict(schema_version=1, job=job, install_uuid=owner.install_uuid,
                       files=changes, legacy=_digest(before), sha=sha)
        atomic_json(backup / "journal.json", journal)
        # The recovery record precedes wrapper changes including the new
        # entrypoint. An interrupted transition can only be undone explicitly.
        _replace(control, json.dumps(dict(journal=_digest(journal), job=job, sha=sha,
                                        install_uuid=owner.install_uuid, ready=False)).encode(), 0o600)
        try:
            for target, content in targets.items():
                _replace(target, content, changes[target.name]["mode"])
            if native_installation(prefix) != (state, updated):
                raise ValueError("native control ownership readback failed")
            _replace(control, json.dumps(dict(journal=_digest(journal), job=job, sha=sha,
                                            install_uuid=owner.install_uuid, ready=True)).encode(), 0o600)
        except BaseException as exc:
            _restore(prefix, owner, job)
            if isinstance(exc, OSError):
                raise RuntimeError(f"management publication rolled back: {exc}") from exc
            raise
        return dict(sha=sha, management=str(python), backup=str(backup), legacy=_digest(before))


def _restore(prefix, owner, job):
    backup = secure_absolute(prefix / "native/migrations" / job)
    control = secure_absolute(prefix / "native/control.json")
    journal = read_json_object(backup / "journal.json")
    receipt = read_json_object(control)
    if (journal["job"] != job or receipt["job"] != job or receipt["journal"] != _digest(journal)
            or journal["install_uuid"] != owner.install_uuid or receipt["install_uuid"] != owner.install_uuid
            or _digest(_fingerprint(prefix)) != journal["legacy"]):
        raise ValueError("native recovery does not match this installation")
    replacements = []
    for name, entry in journal["files"].items():
        if not re.fullmatch(r"elesim(?:-[a-z-]+)?|install-ownership\.json", name):
            raise ValueError("invalid migration rollback target")
        target = secure_absolute(owner.path if name == owner.path.name else owner.bin_path / name)
        current = file_sha256(require_regular_file(target)) if target.exists() else None
        if current == entry["old"]:
            continue
        if current != entry["new"]:
            raise ValueError(f"refusing to overwrite field changes: {name}")
        old = None
        if entry["old"] is not None:
            old = require_regular_file(backup / name).read_bytes()
            if _hash(old) != entry["old"]:
                raise ValueError("native recovery backup changed")
        elif name != "elesim-native":
            raise ValueError("unrecognized migration-created wrapper")
        replacements.append((target, old, entry["mode"]))
    for path, content, mode in replacements:
        if content is None:
            path.unlink()
        else:
            _replace(path, content, mode)
    control.unlink()
    fsync_directory(control.parent)


def restore_tools(prefix: Path, job: str) -> None:
    validate_generation(job)
    state, owner = native_installation(prefix)
    with installation_lock(prefix, state.bin_path), _ownership_manifest_lock(owner.path):
        _guard(prefix)
        _restore(prefix, owner, job)


def export_enrollment(prefix: Path, system: str, host_id: str, destination: Path, generation: str) -> dict:
    """Operator only. Extract an existing Robot role, without issuing or activating credentials."""
    from elesim_connections.connection_manager import ConnectionTopology

    validate_system_id(system)
    prefix, destination = secure_absolute(prefix), secure_absolute(destination)
    if destination.is_relative_to(prefix) or destination.exists():
        raise ValueError("export requires a new directory outside the operator installation")
    topology = ConnectionTopology.load(prefix / "connections" / system / "topology.json")
    host = topology.host(host_id)
    if (topology.system_id != system or len(host.robot_units) != 1
            or not host.robot_units[0].install_uuid or host.robot_units[0].roles != ("robot",)):
        raise ValueError("saved topology must identify one enrolled native Robot unit")
    unit = host.robot_units[0]
    robot = EnclaveIdentity(system, "robot", unit.assignments[0].endpoint_id)
    plan = dict(schema_version=1, system=system, host_id=host_id, install_uuid=unit.install_uuid,
                prefix=unit.install_root, bin_dir=unit.bin_dir, robot_id=robot.endpoint_id,
                domain=topology.dds_graph.domain_id, interface=host.dds.interface,
                rmw=topology.dds_graph.rmw_implementation, peers=list(topology.discovery_peers(host_id)),
                security=topology.security_profile, generation=generation, manifest_sha256="")
    if topology.security_profile == "sros2":
        validate_generation(generation)
        root = secure_absolute(prefix / "authority" / system / "generations" / generation)
        metadata = read_json_object(root / "generation.json")
        source = verify_bundle(root / "bundles" / host_id)
        manifest = source.manifest
        if (metadata["system_id"] != system or metadata["generation"] != generation
                or metadata["hosts"].get(robot.enclave) != host_id
                or manifest.schema_version != 2 or manifest.system_id != system
                or manifest.host_id != host_id or manifest.generation != generation
                or robot not in manifest.enclaves):
            raise ValueError("Robot assignment differs from the published Authority generation")
        destination.mkdir(mode=0o700)
        bundle = destination / "security"
        # The host bundle can also contain Pilot/UI. Only the Robot view
        # and its identical aggregate copy may leave the operator machine.
        role = source.path / "apps/robot/keystore"
        for relative in ("keystore", "apps/robot/keystore"):
            copy_secure_tree(role, bundle / relative)
        harden_tree(bundle)
        files = {name: value for name, value in manifest.files.items() if name.startswith(
            ("keystore/public/", f"keystore/enclaves/{robot.relative_enclave}/", "apps/robot/keystore/"))}
        atomic_json(bundle / "manifest.json", replace(manifest, enclaves=(robot,), files=files).to_dict())
        verify_bundle(bundle)
        plan["manifest_sha256"] = file_sha256(bundle / "manifest.json")
    elif topology.security_profile == "trusted-network" and not generation:
        destination.mkdir(mode=0o700)
    else:
        raise ValueError("security profile and generation do not match")
    path = destination / "enrollment.json"
    atomic_json(path, plan)
    return dict(plan=str(path), sha256=file_sha256(path), **plan)


def read_enrollment(prefix: Path, system: str, path: Path, sha256: str) -> dict:
    """Check an operator-reviewed digest before resolving any enrollment inputs."""
    path = require_regular_file(path)
    data = path.read_bytes()
    if _hash(data) != sha256:
        raise ValueError("native enrollment digest mismatch")
    plan = json.loads(data)
    state, owner = native_installation(prefix)
    if (plan["schema_version"] != 1 or plan["system"] != system
            or plan["install_uuid"] != owner.install_uuid or plan["prefix"] != str(prefix)
            or plan["bin_dir"] != str(state.bin_path) or plan["rmw"] != state.dds.rmw_implementation):
        raise ValueError("native enrollment installation or system mismatch")
    bundle = None
    if plan["security"] == "sros2":
        bundle = secure_absolute(path.parent / "security")
        manifest = verify_bundle(bundle).manifest
        if (manifest.host_id != plan["host_id"] or manifest.generation != plan["generation"]
                or not plan["manifest_sha256"] or file_sha256(bundle / "manifest.json") != plan["manifest_sha256"]):
            raise ValueError("native enrollment bundle mismatch")
    elif plan["security"] != "trusted-network" or plan["generation"] or plan["manifest_sha256"]:
        raise ValueError("invalid enrollment security profile")
    return dict(domain=plan["domain"], robot_id=plan["robot_id"], interface=plan["interface"],
                peers=tuple(plan["peers"]), bundle=bundle, manifest_sha256=plan["manifest_sha256"])


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m elesim_setup.native_migration")
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--job", required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    command = sub.add_parser("tools")
    command.add_argument("--repository", type=Path, required=True)
    command.add_argument("--sha", required=True)
    command.add_argument("--wheelhouse", type=Path, required=True)
    sub.add_parser("restore-tools")
    args = parser.parse_args()
    if args.action == "tools":
        result = migrate_tools(args.prefix, args.job, args.repository, args.sha, args.wheelhouse)
        print(json.dumps(result))
    else:
        restore_tools(args.prefix, args.job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
