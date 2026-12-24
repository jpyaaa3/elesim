"""Installation identity and local version selection. No ownership by name alone."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import uuid

from .artifact import check_package
from .site import ROLES


def read_record(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or linked ownership record {path}")
    return json.loads(path.read_bytes())


def write_record(path, data):
    tmp = path.with_name(f".{path.name}-{uuid.uuid4().hex}")
    with tmp.open("x") as stream:
        json.dump(data, stream, sort_keys=True, indent=2)
        stream.write("\n")
    tmp.replace(path)


def set_link(path, target):
    if path.exists() and not path.is_symlink():
        raise ValueError(f"Unowned path {path}")
    tmp = path.with_name(f".link-{uuid.uuid4().hex}")
    tmp.symlink_to(target)
    tmp.replace(path)


class Installation:
    def __init__(self, prefix, *, create=False):
        self.root = Path(prefix).expanduser().absolute()
        if self.root.is_symlink() or self.root.resolve() != self.root:
            raise ValueError("Use a non-linked absolute installation prefix")
        self.manifest = self.root/"owner.json"
        if create and not self.root.exists():
            self.root.mkdir(mode=0o700, parents=True)
            write_record(self.manifest, dict(prefix=str(self.root), owner=uuid.uuid4().hex,
                                            uid=os.geteuid(), engine=None, format=1))
        self.info = read_record(self.manifest)
        if (self.info.get("prefix") != str(self.root) or self.info.get("uid") != os.geteuid()
                or self.info.get("format") != 1 or self.root.stat().st_uid != os.geteuid()
                or not re.fullmatch("[0-9a-f]{32}", self.info.get("owner", ""))):
            raise ValueError("This installation belongs to a different path or account")
        self.owner = self.info["owner"]
        self.project = "elesim-demo-" + self.owner[:12]

    @contextmanager
    def lock(self):
        with (self.root / ".operation.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def pin_engine(self, engine, *, create=False):
        if not self.info["engine"] and create:
            self.info["engine"] = engine
            write_record(self.manifest, self.info)
        if not engine or engine != self.info["engine"]:
            raise ValueError("The pinned Docker context or Engine has changed")

    def path(self, key):
        if not re.fullmatch("[0-9a-f]{20}", key):
            raise ValueError("Invalid demo release identifier")
        return self.root/"versions"/key

    def current(self):
        link = self.root/"current"
        if not link.is_symlink():
            raise ValueError("No active demo release. Install the role package first")
        key = link.readlink().name
        if link.readlink() != Path("versions")/key:
            raise ValueError("Unknown current release link")
        return self.version(key)

    def version(self, key):
        folder = self.path(key)
        if folder.resolve() != folder or check_package(folder/"bundle") != key:
            raise ValueError("Release content or path has changed")
        state = read_record(folder/"installed.json")
        if (state.get("owner") != self.owner or state.get("release") != key
                or not state.get("roles") or not set(state["roles"]) <= set(ROLES)):
            raise ValueError("Unowned release")
        return state

    def activate(self, key):
        self.version(key)
        command = self.root/"demo"
        if command.is_symlink() and command.readlink() != Path("current/bundle/demo"):
            raise ValueError("Unowned launcher")
        if (self.root/"current").is_symlink():
            self.current()
        set_link(command, "current/bundle/demo")
        set_link(self.root/"current", Path("versions")/key)
