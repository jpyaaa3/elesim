"""Retire superseded, privately downloaded update sources on the pinned host."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


REVISION = re.compile(r"(git-[0-9a-f]{40}|sha256-[0-9a-f]{64})")
DIGEST = re.compile(r"[0-9a-f]{64}")


def managed_namespace(source: Path) -> Path | None:
    for revision in source.parents:
        snapshots = revision.parent
        ns = snapshots.parent
        if (REVISION.fullmatch(revision.name) and snapshots.name == "snapshots"
                and DIGEST.fullmatch(ns.name) and ns.parent.name == "sources-v2"
                and DIGEST.fullmatch(ns.parent.parent.name)
                and ns.parent.parent.parent.name == "install-updates-v1"):
            return ns
    return None


def register_reference(source: Path, state: Path) -> None:
    """Permanently protect a private update source borrowed by another install."""
    ns = managed_namespace(source)
    if ns is None or hashlib.sha256(os.fsencode(state.resolve())).hexdigest() == ns.parent.parent.name:
        return
    with (ns / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        revision = source.relative_to(ns / "snapshots").parts[0]
        root = ns / "snapshots" / revision
        if not source.is_dir():
            raise ValueError("Installation source disappeared before registration")
        (root / ".borrowed").touch()


def container_mounts(context: str, engine: str) -> list[Path]:
    if not context or not engine:
        raise ValueError("Missing Docker Engine pin")
    docker = ["docker", "--context", context]
    if subprocess.check_output([*docker, "info", "--format", "{{.ID}}"], text=True).strip() != engine:
        raise ValueError("Docker Engine pin changed")
    ids = subprocess.check_output([*docker, "container", "ls", "-aq", "--no-trunc"], text=True).split()
    if not ids:
        return []
    data = json.loads(subprocess.check_output([*docker, "container", "inspect", *ids]))
    if {entry["Id"] for entry in data} != set(ids):
        raise ValueError("Incomplete Docker container inventory")
    return [Path(mount["Source"]).resolve() for entry in data for mount in entry["Mounts"]
            if mount["Type"] == "bind"]


def host_references(namespace: Path, *, procfs: Path = Path("/proc")) -> set[Path]:
    """Open files, cwd, executable mappings and arguments on this Linux host."""
    refs: set[Path] = set()
    prefix = os.fsencode(namespace) + b"/"
    for proc in procfs.iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            for link in (proc / "cwd", proc / "exe", *(proc / "fd").iterdir()):
                try:
                    target = os.readlink(link)
                except FileNotFoundError:
                    continue
                if target.startswith(str(namespace) + "/"):
                    refs.add(Path(target))
            for arg in (proc / "cmdline").read_bytes().split(b"\0"):
                if arg.startswith(prefix):
                    refs.add(Path(os.fsdecode(arg)))
            for line in (proc / "maps").read_bytes().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == 6 and fields[5].startswith(prefix):
                    refs.add(Path(os.fsdecode(fields[5])))
        except (FileNotFoundError, ProcessLookupError):
            continue
    # rmtree must never cross a bind mount nested in an otherwise idle tree.
    for line in (procfs / "self/mountinfo").read_text().splitlines():
        escaped = line.split()[4]
        path = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), escaped)
        if path.startswith(str(namespace) + "/"):
            refs.add(Path(path))
    return refs


def configured_paths(value: object):
    if isinstance(value, dict):
        for child in value.values():
            yield from configured_paths(child)
    elif isinstance(value, list):
        for child in value:
            yield from configured_paths(child)
    elif isinstance(value, str) and value.startswith("/"):
        yield Path(value).resolve()


def collect(state: Path) -> list[Path]:
    state = state.resolve()
    installed = json.loads(state.read_text())
    active = Path(installed["source_root"])
    ns = managed_namespace(active)
    if ns is None or ns.resolve() != ns:
        return []
    owner = hashlib.sha256(os.fsencode(state)).hexdigest()
    if ns.parent.parent.name != owner:
        return []
    removed = []
    # Bootstrap holds this across setup, including the state-file transaction.
    with (ns.parent.parent / ".lock").open("rb") as operation:
        try:
            fcntl.flock(operation, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return []
        if Path(json.loads(state.read_text())["source_root"]) != active:
            return []
        # Other URL indexes may belong to offline pins. Only retire earlier
        # revisions of the same URL, for which the successful update is proof.
        with (ns / ".lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            index = json.loads((ns / "current.json").read_text())
            current = index["revision"]
            snapshots = ns / "snapshots"
            root_name = index["root_name"]
            if (not REVISION.fullmatch(current) or Path(root_name).name != root_name
                    or root_name in {"", ".", ".."} or snapshots.resolve() != snapshots):
                return []
            if active != snapshots / current / root_name or active.resolve() != active or not active.is_dir():
                return []
            candidates = [p for p in snapshots.iterdir() if p.name != current and REVISION.fullmatch(p.name)]
            if not candidates:
                return []
            network = installed["container_network"]
            mounts = container_mounts(network["docker_context"], network["docker_engine_id"])
            in_use = host_references(ns) | set(configured_paths(installed))
            for old in candidates:
                if old.is_symlink() or not old.is_dir():
                    continue
                receipt = old / ".update-owner"
                if receipt.is_symlink() or not receipt.is_file() or receipt.read_text() != str(state):
                    continue
                marker = old / ".elesim-source-complete"
                if not marker.is_file() or marker.is_symlink() or (old / ".borrowed").exists():
                    continue
                name = marker.read_text().strip()
                if (Path(name).name != name or not name or name in {".", ".."}
                        or {p.name for p in old.iterdir()} != {name, marker.name, receipt.name}
                        or not (old / name).is_dir() or (old / name).is_symlink()):
                    continue
                if any(p == old or old in p.parents or p in old.parents for p in mounts):
                    continue
                if any(p == old or old in p.parents for p in in_use):
                    continue
                shutil.rmtree(old)
                removed.append(old)
    return removed


if __name__ == "__main__":
    try:
        for path in collect(Path(sys.argv[1])):
            print(f"[elesim-update] retired source {path}")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"[elesim-update] source cleanup deferred: {exc}", file=sys.stderr)
