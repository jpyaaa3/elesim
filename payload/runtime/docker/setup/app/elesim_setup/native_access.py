"""Validate Linux service account access before a Robot pin becomes visible.

Do not impersonate either service or run a package as root. The administrator
can grant ACLs on the baseline manually and authorize exactly the two named
accounts for *new* native artifacts in the migration receipt.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import pwd
import stat
import struct
import subprocess

from ._security_storage import read_json_object, secure_absolute
from .configuration import _read_yaml


@dataclass(frozen=True)
class Account:
    uid: int
    groups: frozenset[int]

    @classmethod
    def lookup(cls, user: str) -> Account:
        try:
            entry = pwd.getpwnam(user)
        except KeyError as exc:
            raise ValueError(f"native service account not installed: {user}") from exc
        if not entry.pw_uid:
            raise ValueError("native services cannot run as root")
        return cls(entry.pw_uid, frozenset(os.getgrouplist(user, entry.pw_gid)))


def service_users(config: dict) -> dict[str, str]:
    go2 = config["go2"]
    roles = {"robot": go2["ipc_robot_user"]}
    if config["runtime"]["use_go2"] and go2["enabled"]:
        roles["unitree-bridge"] = go2["ipc_bridge_user"]
    return roles


def _acl(path: Path) -> list[tuple[int, int, int]]:
    # Linux exposes the same POSIX access ACL used by the VFS as a versioned
    # little-endian xattr. Avoid one getfacl subprocess per installed file.
    try:
        raw = os.getxattr(path, "system.posix_acl_access", follow_symlinks=False)
    except OSError as exc:
        if exc.errno in (errno.ENODATA, errno.ENOTSUP):
            return []
        raise
    if raw[:4] != b"\x02\0\0\0" or (len(raw) - 4) % 8:
        raise ValueError(f"unrecognized POSIX ACL: {path}")
    return list(struct.iter_unpack("<HHI", raw[4:]))


def _rights(path: Path, info: os.stat_result, account: Account) -> int:
    if stat.S_ISLNK(info.st_mode):
        raise ValueError(f"unexpected access path symlink: {path}")
    mode = info.st_mode
    if info.st_uid == account.uid:
        return (mode >> 6) & 7
    mask = (mode >> 3) & 7
    acl = _acl(path)
    group_rights = None
    if info.st_gid in account.groups:
        group_rights = next((bits for tag, bits, _ in acl if tag == 4), mask)
    for tag, bits, identity in acl:
        if tag == 2 and identity == account.uid:
            return bits & mask
        if tag == 8 and identity in account.groups:
            group_rights = (group_rights or 0) | bits
    return (mode & 7) if group_rights is None else (group_rights & mask)


def _paths(prefix: Path, system: str, pin: dict, pointer: Path, robot: bool):
    from .native_activation import control_python

    instance = prefix / "native/instances" / system
    root = instance / "generations" / pin["job_id"]
    release = prefix / "native/releases" / pin["key"]
    tools = control_python(prefix).parent.parent
    interpreter = tools / "bin/python"
    for entry in (prefix / "install-state.json", prefix / "install-ownership.json",
                  prefix / "apps/robot/config/installed.yaml", pointer, root / "binding.json",
                  root / "installed.yaml", interpreter):
        for parent in reversed(entry.parents):
            yield parent, 1
        if entry == interpreter:
            resolved = entry.resolve(strict=True)
            for parent in resolved.parents:
                yield parent, 1
            yield resolved, 5
        else:
            yield entry, 4
    if (prefix / "native/control.json").exists():
        yield prefix / "native/control.json", 4
    for parent in reversed(release.parents):
        yield parent, 1
    # Both launchers verify the complete inventory. Internal links have already
    # been checked by verify_native_release and their targets are included here.
    for base in (release, tools):
        yield base, 5
        for path in base.rglob("*"):
            if not path.is_symlink():
                yield path, 5 if path.is_dir() or path.stat().st_mode & 0o111 else 4
    if robot:
        yield root, 5
        yield root / "cyclonedds.xml", 4
        if pin["generation"]:
            yield root / "keystore", 5
            for path in (root / "keystore").rglob("*"):
                yield path, 5 if path.is_dir() else 4


def check_access(prefix: Path, system: str, pin: dict, *, pointer: Path | None = None,
                 provision: bool = False) -> None:
    from .native_activation import _RECEIPT, _host_file

    instance = prefix / "native/instances" / system
    pointer = pointer or instance / "state.json"
    root = instance / "generations" / pin["job_id"]
    config = _read_yaml(root / "installed.yaml")
    users = service_users(config)
    policy = read_json_object(_host_file(_RECEIPT))
    if policy.get("service_users") != users:
        raise ValueError("service accounts do not match the native migration receipt")
    accounts = {role: Account.lookup(user) for role, user in users.items()}
    if len({a.uid for a in accounts.values()}) != len(accounts):
        raise ValueError("Robot and Bridge must use separate accounts")
    for role, account in accounts.items():
        robot = role == "robot"
        required = {}
        for path, bits in _paths(prefix, system, pin, pointer, robot):
            required[path] = required.get(path, 0) | bits
        if not robot:
            overlay = (Path(config["go2"]["ros_workspace"]) / "install/setup.bash").resolve(strict=True)
            for parent in overlay.parents:
                required[parent] = required.get(parent, 0) | 1
            required[overlay] = 4
        if not robot and pin["generation"]:
            keystore = root / "keystore"
            if _rights(keystore, keystore.lstat(), account) & 5:
                raise ValueError("Unitree Bridge may access Robot credentials")
        missing = defaultdict(list)
        for path, bits in required.items():
            info = path.lstat()
            current = _rights(path, info, account)
            if not robot and path.is_relative_to(prefix / "native") and current & 2:
                raise ValueError(f"Bridge has write access to Robot state: {path}")
            if (current & bits) == bits:
                continue
            # Limit changes to files created under the isolated native tree.
            # Never grant the bridge read access to the role keystore or jobs.
            if (not provision or policy.get("grant_native_acl") is not True
                    or not path.is_relative_to(prefix / "native")
                    or info.st_uid != os.geteuid() or (not path.is_dir() and info.st_nlink != 1)
                    or info.st_uid == account.uid):
                raise ValueError(f"missing {role} service access to {path}")
            secure_absolute(path)
            old_mask = (info.st_mode >> 3) & 7
            for tag, granted, identity in _acl(path):
                if tag in (2, 4, 8) and not (tag == 2 and identity == account.uid) and granted & ~old_mask:
                    raise ValueError(f"automatic grant would unmask existing ACL entries: {path}")
            missing[bits | current].append(path)
        for bits, paths in missing.items():
            mode = "".join(c if bits & n else "-" for c, n in zip("rwx", (4, 2, 1)))
            for start in range(0, len(paths), 100):
                subprocess.run(["/usr/bin/setfacl", "-m", f"u:{account.uid}:{mode}", "--",
                                *paths[start:start + 100]], check=True, timeout=30)
            for path in paths:
                if _rights(path, path.lstat(), account) & bits != bits:
                    raise ValueError(f"native service access failed: {path}")


def publish_record(path: Path, payload: dict, *, validate=None) -> None:
    """Keep the existing instance directory ACL and validate the new inode."""
    import json
    import tempfile
    from ._security_storage import fsync_directory

    secure_absolute(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".native-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(payload, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            if validate:
                validate(temp)
            os.replace(temp, path)
            fsync_directory(path.parent)
        finally:
            temp.unlink(missing_ok=True)
