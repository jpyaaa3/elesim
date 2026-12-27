"""Per-user native build outputs and explicitly trusted local release indexes.

An index pins the bytes associated with a build key. Never fetch the index
from the artifact server. Installation IDs, image tags and runtime caches are
not shared. The installed maintenance entrypoint runs with stdlib only.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener


MAX_BYTES = 256 * 1024 * 1024
_INDEX = "native_index.json"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_NAMES = ("curobo.whl", "quadrants.so")
_ERRORS = (OSError, ValueError, HTTPException, RecursionError)


def _check_key(key: str) -> None:
    if not isinstance(key, str) or not _DIGEST.fullmatch(key):
        raise ValueError("invalid native build key")


def _directory(path: Path, *, create: bool = False) -> None:
    if ".." in path.parts:
        raise ValueError("unsafe native artifact path")
    absolute = path.absolute()
    # In a user namespace the filesystem root may map to the overflow UID.
    owners = (0, os.getuid(), Path(absolute.anchor).stat().st_uid)
    for directory in (*reversed(absolute.parents), absolute):
        try:
            info = directory.lstat()
        except FileNotFoundError:
            if not create:
                raise
            directory.mkdir(mode=0o700, exist_ok=True)
            info = directory.lstat()
        if (info.st_uid not in owners or not stat.S_ISDIR(info.st_mode)
                or (info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX)):
            raise ValueError("unsafe native artifact directory")


def _regular(path: Path, limit: int):
    _directory(path.parent)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o022
            or info.st_uid not in (0, os.getuid()) or not 0 < info.st_size <= limit):
        os.close(fd)
        raise ValueError("unsafe native artifact file")
    return os.fdopen(fd, "rb")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate native artifact index field")
    return obj


def _read(path: Path) -> dict:
    with _regular(path, 1024 * 1024) as file:
        data = json.loads(file.read(1024 * 1024 + 1), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError("invalid native artifact metadata")
    return data


def _record(obj: object) -> dict:
    if (not isinstance(obj, dict) or set(obj) != {"filename", "size", "sha256"}
            or obj["filename"] not in _NAMES or type(obj["size"]) is not int
            or not 0 < obj["size"] <= MAX_BYTES or not isinstance(obj["sha256"], str)
            or not _DIGEST.fullmatch(obj["sha256"])):
        raise ValueError("invalid native artifact metadata")
    return obj


def _url(base: str) -> str:
    if not isinstance(base, str) or any(ord(c) <= 32 for c in base):
        raise ValueError("invalid native artifact URL")
    if base:
        parts = urlsplit(base)
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or "?" in base or "#" in base or parts.port == 0):
            raise ValueError("expected clean HTTPS artifact base URL")
    return base.rstrip("/")


class _HttpsOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("unsafe native artifact redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _publication(key: str):
    custom = os.environ.get("ELESIM_NATIVE_INDEX")
    index = Path(custom).expanduser() if custom else Path(__file__).with_name(_INDEX)
    try:
        data = _read(index)
    except FileNotFoundError:
        if custom:
            raise
        return None, None
    if (type(data.get("schema_version")) is not int or data["schema_version"] != 1
            or not isinstance(data.get("artifacts"), dict)):
        raise ValueError("invalid native index")
    base = _url(data.get("base_url", ""))
    if key not in data["artifacts"]:
        return None, None
    record = _record(data["artifacts"][key])
    name = record["filename"]
    return record, f"{base}/{key}/{name}" if base else index.parent / key / name


@contextmanager
def _entry(key: str, *, write: bool = False):
    _check_key(key)
    env = os.environ.get("ELESIM_NATIVE_CACHE_DIR")
    root = Path(env).expanduser() if env else Path.home() / ".cache/elesim/native-v1"
    path = root / key
    _directory(path, create=write)
    for directory in (root, path):
        if directory.lstat().st_uid != os.getuid():
            raise ValueError("unexpected native cache owner")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        yield path
    finally:
        os.close(fd)


def _copy(stream, target: Path, name: str, pin: dict | None = None) -> dict:
    """Publish only after checking the exact bytes copied to the private file."""
    _directory(target.parent, create=True)
    limit = pin["size"] if pin else MAX_BYTES
    size, digest = 0, hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=target.parent) as stage:
        temp = Path(stage) / name
        with temp.open("xb") as file:
            os.fchmod(file.fileno(), 0o600)
            while chunk := stream.read(min(1024 * 1024, limit + 1 - size)):
                size += len(chunk)
                if size > limit:
                    raise ValueError("oversized native artifact")
                file.write(chunk)
                digest.update(chunk)
        record = _record(dict(filename=name, size=size, sha256=digest.hexdigest()))
        if pin is not None:
            if record != pin:
                raise ValueError("native artifact digest or size mismatch")
            os.link(temp, target)  # Never overwrite an existing staging input.
        else:
            temp.replace(target)
        return record


def remember(key: str, filename: str, source: Path) -> None:
    """Record a successful local build or verified download under its build key."""
    _check_key(key)
    if filename not in _NAMES:
        raise ValueError("invalid native filename")
    with _regular(source, MAX_BYTES) as file, _entry(key, write=True) as path:
        record = _copy(file, path / filename, filename)
        with tempfile.TemporaryDirectory(dir=path) as stage:
            receipt = Path(stage) / "record.json"
            receipt.write_text(json.dumps({key: record}), encoding="utf-8")
            receipt.chmod(0o600)
            receipt.replace(path / "record.json")


def _cached(path: Path) -> dict:
    data = _read(path / "record.json")
    if set(data) != {path.name}:
        raise ValueError("native artifact key mismatch")
    return _record(data[path.name])


def fetch(key: str, filename: str, dest: Path) -> bool:
    """Stage a validated artifact once. A miss leaves the source build available."""
    _check_key(key)
    if filename not in _NAMES:
        raise ValueError("invalid native filename")
    if os.path.lexists(dest):
        raise FileExistsError("native artifact destination already exists")
    try:
        pin, location = _publication(key)
        if pin and pin["filename"] != filename:
            raise ValueError("unexpected published filename")
        try:
            with _entry(key) as path:
                record = _cached(path)
                if record["filename"] != filename or (pin and record != pin):
                    raise ValueError("unexpected local build")
                with _regular(path / filename, MAX_BYTES) as file:
                    _copy(file, dest, filename, record)
                return True
        except FileNotFoundError:
            pass
        except _ERRORS:
            print(f"[native] ignoring invalid local {filename} cache", file=sys.stderr)
        if not pin:
            return False
        with (_regular(location, MAX_BYTES) if isinstance(location, Path)
              else build_opener(_HttpsOnly()).open(location, timeout=30)) as stream:
            _copy(stream, dest, filename, pin)
        try:
            remember(key, filename, dest)
        except _ERRORS:
            print(f"[native] unable to cache {filename}", file=sys.stderr)
        return True
    except _ERRORS:
        print(f"[native] {filename} unavailable or invalid, building from source", file=sys.stderr)
        return False


def export_bundle(keys: list[str], output: Path, base_url: str = "") -> Path:
    """Publish a new, relocatable directory, validating every object again."""
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("expected distinct native build keys")
    base = _url(base_url)
    _directory(output.parent, create=True)
    if os.path.lexists(output):
        raise FileExistsError("bundle output already exists")
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        root = Path(stage)
        artifacts = {}
        for key in sorted(keys):
            with _entry(key) as path:
                record = _cached(path)
                name = record["filename"]
                with _regular(path / name, MAX_BYTES) as file:
                    artifacts[key] = _copy(file, root / key / name, name, record)
        index = {"schema_version": 1, "base_url": base, "artifacts": artifacts}
        (root / _INDEX).write_text(json.dumps(index, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        (root / _INDEX).chmod(0o600)
        root.rename(output)
    return output / _INDEX
