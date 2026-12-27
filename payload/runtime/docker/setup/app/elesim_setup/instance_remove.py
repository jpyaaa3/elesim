"""Host-only removal bridge for one scoped release instance.

The setup image deliberately has no Docker socket.  This small stdlib-only
bridge runs from the generated host dispatcher, holds the same install and
system locks as :class:`InstanceRuntime`, removes only exact containers whose
labels prove ownership, and then asks the tools image to commit the registry
transaction under a one-shot lease.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import secrets
import stat
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from .instance_identity import (
    CONTAINER_NAMING_HASH,
    installation_container_name,
    instance_container_name,
    is_scoped_project,
    service_key,
    validate_container_naming,
)


_SYSTEM = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_ENDPOINT = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")
_ROLES = frozenset({"pilot", "sim", "ui"})
_DOCKER_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class InstanceRemovalError(RuntimeError):
    pass


def _lexical(path: Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _check_tree(path: Path, *, allow_missing: bool = True) -> None:
    path = _lexical(path)
    current = path
    while True:
        if current.is_symlink():
            raise InstanceRemovalError(f"refusing symlink path: {path}")
        if current == current.parent:
            break
        current = current.parent
    if not allow_missing and not path.exists():
        raise FileNotFoundError(path)


@contextmanager
def _open_lock(path: Path) -> Iterator[None]:
    _check_tree(path)
    if path.is_symlink():
        raise InstanceRemovalError(f"refusing symlink lock: {path}")
    try:
        fd = os.open(
            path,
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
    except OSError as exc:
        raise InstanceRemovalError(f"cannot open instance lock: {path}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise InstanceRemovalError(f"instance lock is not a singly-linked file: {path}")
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _check_pending_updates(prefix: Path, system: str, install_uuid: str) -> None:
    root = prefix / "maintenance/updates"
    _check_tree(root)
    if not root.exists():
        return
    for job in root.iterdir():
        path = job / "intent.json"
        _check_tree(path)
        if not path.exists():
            if not (job / "retention.json").exists():
                continue
            path = job / "prepared.json"
            _check_tree(path)
        if not path.is_file() or path.stat().st_size > 4096:
            raise InstanceRemovalError("cannot confirm update ownership")
        record = json.loads(path.read_bytes())
        if (not isinstance(record, dict) or record.get("uuid", install_uuid) != install_uuid
                or not isinstance(record.get("system"), str)):
            raise InstanceRemovalError("cannot confirm update ownership")
        if record["system"] == system:
            closed = job / "closed.json"
            _check_tree(closed)
            if not closed.is_file() or (job / "retention.json").exists():
                raise InstanceRemovalError("instance has a pending update; finish or discard it first")


def _recover_rpc_lease(path: Path, system: str, install_uuid: str, rpc_job: str) -> None:
    """Only the in-process RPC can prove its old writer exited via both flocks.

    Legacy leases may have an independent tools container still committing the
    registration. Never reclaim those, even if its parent has lost SSH.
    """
    info = path.lstat()
    if (rpc_job and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_size <= 4096):
        record = json.loads(path.read_bytes())
        if (isinstance(record, dict) and record.get("version") == 1
                and record.get("rpc_job") == rpc_job and record.get("system_id") == system
                and record.get("install_uuid") == install_uuid
                and re.fullmatch(r"[0-9a-f]{64}", str(record.get("token")))):
            path.unlink()
            return
    raise InstanceRemovalError("an instance removal lease is already present")


@contextmanager
def _lease(prefix: Path, system: str, install_uuid: str, *, rpc_job: str = "") -> Iterator[str]:
    """Hold install/system locks and publish a private cross-container lease."""

    root = prefix / "instances"
    lock_root = root / ".locks"
    if lock_root.is_symlink() or not lock_root.is_dir():
        raise InstanceRemovalError("instance lock metadata is unavailable")
    install_lock = lock_root / "install.lock"
    system_lock = lock_root / f"{system}.lock"
    lease_path = lock_root / f"{system}.lease"
    with ExitStack() as stack:
        stack.enter_context(_open_lock(install_lock))
        stack.enter_context(_open_lock(system_lock))
        if os.path.lexists(lock_root / f"{system}.update"):
            raise InstanceRemovalError("instance update in progress or awaiting recovery")
        _check_pending_updates(prefix, system, install_uuid)
        if not rpc_job:
            versions = prefix / "connections" / system / "versions.json"
            retention = prefix / "maintenance/instance-retention" / system / "retention.json"
            _check_tree(versions)
            _check_tree(retention)
            if versions.exists() or retention.exists():
                raise InstanceRemovalError("versioned workspace requires elesim remove <system> --all-hosts")
        if os.path.lexists(lease_path):
            _recover_rpc_lease(lease_path, system, install_uuid, rpc_job)
        token = secrets.token_hex(32)
        payload = {
            "version": 1,
            "token": token,
            "system_id": system,
            "install_uuid": install_uuid,
        }
        if rpc_job:
            payload["rpc_job"] = rpc_job
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        try:
            fd = os.open(lease_path, flags, 0o600)
        except OSError as exc:
            raise InstanceRemovalError("cannot create instance removal lease") from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise InstanceRemovalError("instance removal lease is not a regular file")
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                fd = -1
                json.dump(payload, stream, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            lease_identity = (info.st_dev, info.st_ino)
            try:
                yield token
            finally:
                try:
                    current = lease_path.lstat()
                    if (current.st_dev, current.st_ino) == lease_identity:
                        lease_path.unlink()
                except FileNotFoundError:
                    pass
        finally:
            if fd != -1:
                os.close(fd)


def _docker_command(context: str, *arguments: str) -> tuple[str, ...]:
    if not isinstance(context, str) or not context or "\x00" in context or "\n" in context:
        raise InstanceRemovalError("Docker context is invalid")
    if not _DOCKER_NAME.fullmatch(context):
        raise InstanceRemovalError("Docker context is invalid")
    return ("docker", "--context", context, *arguments)


def _run(command: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise InstanceRemovalError(
            "Docker instance removal operation failed"
            + (f": {detail[-400:]}" if detail else "")
        )
    return completed


def _inspect(context: str, name: str) -> Mapping[str, Any] | None:
    result = subprocess.run(
        _docker_command(context, "container", "inspect", "--format", "{{json .}}", name),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 1 and not result.stdout.strip() and (
        not result.stderr.strip()
        or result.stderr.strip() == f"Error response from daemon: No such container: {name}"
        or "no such object" in result.stderr.casefold()
        or "not found" in result.stderr.casefold()
    ):
        return None
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise InstanceRemovalError(
            "Docker container inspection failed"
            + (f": {detail[-400:]}" if detail else "")
        )
    try:
        payload = json.loads(result.stdout.strip())
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise InstanceRemovalError("Docker container inspection returned malformed JSON") from exc
    if not isinstance(payload, Mapping):
        raise InstanceRemovalError("Docker container inspection returned a non-object")
    return payload


def _read_target(prefix: Path, system: str) -> tuple[dict[str, str], ...]:
    state_path = prefix / "instances" / system / "state.json"
    _check_tree(state_path, allow_missing=False)
    if state_path.is_symlink() or not state_path.is_file():
        raise InstanceRemovalError("instance state is not a regular file")
    try:
        value = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InstanceRemovalError("instance state is malformed") from exc
    if not isinstance(value, Mapping) or value.get("system_id") != system:
        raise InstanceRemovalError("instance state does not match the target system")
    endpoints = value.get("endpoints")
    if not isinstance(endpoints, list) or not endpoints:
        raise InstanceRemovalError("instance state has no endpoints")
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for endpoint in endpoints:
        if not isinstance(endpoint, Mapping):
            raise InstanceRemovalError("instance endpoint is malformed")
        role, endpoint_id = endpoint.get("role"), endpoint.get("endpoint_id")
        if (
            not isinstance(role, str)
            or role not in _ROLES
            or not isinstance(endpoint_id, str)
            or _ENDPOINT.fullmatch(endpoint_id) is None
        ):
            raise InstanceRemovalError("instance endpoint identity is malformed")
        service = service_key(system, endpoint_id)
        if service in seen:
            raise InstanceRemovalError("instance endpoint identity is duplicated")
        seen.add(service)
        result.append({"service": service, "role": role, "endpoint_id": endpoint_id})
    turn_raw = value.get("turn", {})
    if not isinstance(turn_raw, Mapping):
        raise InstanceRemovalError("instance TURN state is malformed")
    turn_mode = turn_raw.get("mode", "none")
    if not isinstance(turn_mode, str) or turn_mode not in {"none", "managed", "external"}:
        raise InstanceRemovalError("instance TURN mode is invalid")
    if turn_mode == "managed":
        if not any(item["role"] == "sim" for item in result):
            raise InstanceRemovalError("managed TURN requires a Sim endpoint")
        result.append(
            {
                "service": service_key(system, "coturn"),
                "role": "sim",
                "endpoint_id": "coturn",
            }
        )
    return tuple(result)


def _expected_container(
    install_uuid: str,
    system_id: str,
    role: str,
    endpoint_id: str,
    install_name: str = "",
    naming: str = CONTAINER_NAMING_HASH,
) -> str:
    return instance_container_name(
        install_uuid,
        system_id,
        role,
        endpoint_id,
        install_name=install_name,
        naming=naming,
    )


def _verify_manifest(
    prefix: Path,
    install_uuid: str,
    project: str,
    context: str,
    engine: str,
    names: set[str] | None,
) -> tuple[str, str]:
    path = prefix / "install-ownership.json"
    _check_tree(path, allow_missing=False)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InstanceRemovalError("ownership manifest is malformed") from exc
    docker = payload.get("docker") if isinstance(payload, Mapping) else None
    if not isinstance(payload, Mapping) or not isinstance(docker, Mapping):
        raise InstanceRemovalError("ownership manifest has no Docker ownership")
    if (
        payload.get("prefix") != str(prefix)
        or payload.get("install_uuid") != install_uuid
        or docker.get("install_uuid") != install_uuid
        or docker.get("project") != project
        or docker.get("context") != context
        or docker.get("engine_id") != engine
    ):
        raise InstanceRemovalError("ownership manifest does not match this Docker backend")
    naming = str(docker.get("container_naming", CONTAINER_NAMING_HASH))
    try:
        validate_container_naming(naming)
    except ValueError as exc:
        raise InstanceRemovalError("ownership manifest has an invalid container naming scheme") from exc
    recorded = docker.get("containers")
    if not isinstance(recorded, list):
        raise InstanceRemovalError("target containers are not recorded as install-owned")
    if names is not None and not names.issubset(set(recorded)):
        raise InstanceRemovalError("target containers are not recorded as install-owned")
    install_name = str(docker.get("install_name", ""))
    if naming != CONTAINER_NAMING_HASH and not install_name:
        raise InstanceRemovalError(
            "system-v1 ownership is missing the readable installation name"
        )
    if naming != CONTAINER_NAMING_HASH:
        try:
            installation_container_name(install_name, "dev")
        except ValueError as exc:
            raise InstanceRemovalError(
                "system-v1 ownership has an invalid readable installation name"
            ) from exc
    return naming, install_name


def _verify_and_remove_containers(
    *, prefix: Path, system: str, install_uuid: str, project: str, context: str, engine: str,
    compose: Path, target: tuple[dict[str, str], ...],
    stopped_only: bool = False, check_only: bool = False, require_absent: bool = False,
) -> None:
    actual_engine = _run(_docker_command(context, "info", "--format", "{{.ID}}"))
    if actual_engine.stdout.strip() != engine:
        raise InstanceRemovalError("Docker Engine does not match the installed backend")
    # Read the manifest's naming version before deriving names.  Old manifests
    # omit the field and intentionally remain on the hash-compatible rule.
    naming, install_name = _verify_manifest(
        prefix,
        install_uuid,
        project,
        context,
        engine,
        None,
    )
    names = {
        _expected_container(
            install_uuid,
            system,
            item["role"],
            item["endpoint_id"],
            install_name,
            naming,
        )
        for item in target
    }
    _verify_manifest(prefix, install_uuid, project, context, engine, names)
    existing: list[str] = []
    identities: list[str] = []
    aggregate = str(_lexical(compose))
    for item in target:
        service = item["service"]
        name = _expected_container(
            install_uuid,
            system,
            item["role"],
            item["endpoint_id"],
            install_name,
            naming,
        )
        inspected = _inspect(context, name)
        if inspected is None:
            continue
        if require_absent:
            raise InstanceRemovalError(f"container reappeared after removal: {name}")
        actual_name = inspected.get("Name")
        config = inspected.get("Config")
        labels = config.get("Labels") if isinstance(config, Mapping) else None
        if actual_name != f"/{name}" or not isinstance(labels, Mapping):
            raise InstanceRemovalError(f"target container identity is not exact: {name}")
        if (
            labels.get("io.elesim.install_uuid") != install_uuid
            or labels.get("com.docker.compose.project") != project
            or labels.get("com.docker.compose.service") != service
            or labels.get("io.elesim.system_id") != system
            or labels.get("io.elesim.endpoint_id") != item["endpoint_id"]
            or labels.get("io.elesim.role") != item["role"]
            or (
                item["endpoint_id"] == "coturn"
                and labels.get("io.elesim.service_kind") != "coturn"
            )
            or aggregate
            not in {
                part.strip()
                for part in str(labels.get("com.docker.compose.project.config_files", "")).split(",")
            }
        ):
            raise InstanceRemovalError(f"target container is foreign or not instance-owned: {name}")
        if stopped_only:
            identity = inspected.get("Id")
            state = inspected.get("State")
            if (not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity)
                    or not isinstance(state, Mapping) or state.get("Running") is not False
                    or state.get("Status") not in {"created", "exited"}):
                raise InstanceRemovalError(f"target container is not confirmed stopped: {name}")
            identities.append(identity)
        existing.append(name)
    if check_only:
        return
    if existing:
        # A concurrent external start must fail the stopped-only transaction.
        # Never address a replacement by name, or force-stop a raced container.
        args = identities if stopped_only else ["-f", *existing]
        _run(_docker_command(context, "container", "rm", *args))
        for name in existing:
            if _inspect(context, name) is not None:
                raise InstanceRemovalError(f"target container remains after removal: {name}")


def remove_instance(
    *, prefix: Path, state: Path, system: str, install_uuid: str,
    project: str, context: str, engine: str, compose: Path,
) -> int:
    prefix, state, compose = map(_lexical, (prefix, state, compose))
    if _SYSTEM.fullmatch(system) is None:
        raise InstanceRemovalError("system ID is invalid")
    if prefix == Path("/") or not is_scoped_project(install_uuid, project):
        raise InstanceRemovalError("Docker project is not the scoped install project")
    _check_tree(prefix, allow_missing=False)
    _check_tree(state, allow_missing=False)
    _check_tree(compose, allow_missing=False)
    if state.is_symlink() or compose.is_symlink() or not compose.is_file():
        raise InstanceRemovalError("install state or Compose manifest is unsafe")
    aggregate = prefix / "containers" / "compose.instances.yaml"
    _check_tree(aggregate, allow_missing=False)
    if aggregate.is_symlink() or not aggregate.is_file():
        raise InstanceRemovalError("instance Compose manifest is unsafe")
    with _lease(prefix, system, install_uuid) as token:
        target = _read_target(prefix, system)
        _verify_and_remove_containers(
            prefix=prefix, system=system, install_uuid=install_uuid, project=project,
            context=context, engine=engine, compose=aggregate,
            target=target,
        )
        command = _docker_command(
            context, "compose", "--project-name", project, "--file", str(compose),
            # Compose run only exposes ``--build``; omitting it is the
            # build-free form and avoids forwarding an unsupported flag.
            "run", "--rm", "--no-deps", "tools", "elesim-setup",
            "--state", str(state), "instance", "remove", "--system", system,
            "--host-lease", token,
        )
        _run(command)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="elesim-instance-remove")
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--system-id", required=True)
    parser.add_argument("--install-uuid", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--docker-context", required=True)
    parser.add_argument("--docker-engine-id", required=True)
    parser.add_argument("--compose", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        return remove_instance(
            prefix=args.prefix, state=args.state, system=args.system_id,
            install_uuid=args.install_uuid, project=args.project,
            context=args.docker_context, engine=args.docker_engine_id,
            compose=args.compose,
        )
    except (InstanceRemovalError, OSError, ValueError) as exc:
        print(f"instance removal refused: {exc}", file=sys.stderr)
        return 78


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
