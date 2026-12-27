"""Transport two native build products without sharing images or builder state.

The managed build guard calls prepare/finish on the Docker host. Only generated
contexts are eligible. No code from the selected source is imported on the host.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

if __package__:
    from .native_store import MAX_BYTES, export_bundle, fetch, remember
else:
    from native_store import MAX_BYTES, export_bundle, fetch, remember


@dataclass(frozen=True)
class Product:
    filename: str
    directory: str
    image_path: str
    digest_arg: str
    inputs: tuple[str, ...]


_PRODUCTS = {
    "pilot": Product("curobo.whl", "native-input", "/opt/elesim/native/curobo.whl",
                     "ELESIM_CUROBO_SHA256", ("install_curobo.sh", "patch_curobo.py")),
    "sim": Product("quadrants.so", "quadrants",
                   "/usr/local/lib/python3.10/dist-packages/quadrants/_lib/core/"
                   "quadrants_python.cpython-310-x86_64-linux-gnu.so",
                   "ELESIM_QUADRANTS_SHA256",
                   ("quadrants/build.sh", "quadrants/newton-args.patch",
                    "quadrants/whole-kernel-cse.patch", "quadrants/scene-compile.patch")),
}
_OWNER = "io.elesim.install_uuid"
_PROJECT = "com.docker.compose.project"
_FINGERPRINT = "io.elesim.build_fingerprint"
_HEX = re.compile(r"[0-9a-f]{64}")
_RECOVERABLE = (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError)


def _sha(path: Path) -> str:
    if path.resolve() != path or not path.is_file():
        raise ValueError("invalid native input")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compatibility_key(context: Path, role: str, args: dict) -> str:
    """Include compile recipes, patches, pinned stack and SMs, not app files or jobs."""
    files = ("Dockerfile", "requirements.lock", *_PRODUCTS[role].inputs)
    contract = {
        "schema": 1, "role": role, "abi": "linux-x86_64-cp310",
        "inputs": {name: _sha(context / name) for name in files},
        "args": {k: args.get(k) for k in (
            "BASE_IMAGE", "COMPUTE_MODE", "PILOT_TORCH_STACK", "ELESIM_CUROBO_ARCH_LIST",
        )},
    }
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


@dataclass
class Build:
    product: Product
    image: str
    labels: dict[str, str]
    key: str
    dest: Path
    lock: int
    publish: bool
    staged: bool = False


def _services(prefix: Path, command: list[str]):
    # Only generated, explicit service builds. Never infer a project from CWD
    # or reinterpret a user's Compose override or arbitrary build arguments.
    head = command[2:]
    if head[:2] == ["--progress", "plain"]:
        head = head[2:]
    if (len(head) < 4 or head[0] != "-f" or head[2] != "build"
            or not set(head[3:]) <= {"pilot", "sim", "ui", "tools", "dev"}
            or not set(head[3:]).intersection(_PRODUCTS)):
        return
    path = Path(head[1])
    if path.resolve() != path or not path.is_relative_to(prefix):
        return
    if path == prefix / "containers/compose.yaml":
        roots = (path.parent / "build", path.parent / ".runtime-build")
        raw = subprocess.check_output(
            [*command[:-len(head[3:]) - 1], "config", "--format", "json"],
            timeout=30, stderr=subprocess.PIPE,
        )
    elif re.fullmatch(r"maintenance/updates/[0-9a-f]{32}/build-[0-9a-f]{32}/build\.json",
                      path.relative_to(prefix).as_posix()):
        roots = (path.parent / "build",)
        # instance_publication escapes dollars for Compose interpolation.
        raw = path.read_text(encoding="utf-8").replace("$$", "$")
    else:
        return
    services = json.loads(raw)["services"]
    for role in dict.fromkeys(head[3:]):
        if role in _PRODUCTS:
            service = services[role]
            context = Path(service["build"]["context"])
            if context.resolve() == context and context.parent in roots and context.name == role:
                yield role, service, context


def _eligible(role: str, service: dict, context: Path, owner: str, *, publish: bool) -> Build | None:
    product = _PRODUCTS[role]
    build = service["build"]
    args = build["args"]
    if (args.get("ROLE") != role or args.get("COMPUTE_MODE") != "cuda"
            or args.get("PILOT_TORCH_STACK", "generic") != "generic"
            or service.get("platform", "linux/amd64") != "linux/amd64"
            or (role == "pilot" and args.get("ELESIM_CUROBO_INPUT") != product.directory)
            or not (context / product.directory).is_dir()
            or product.digest_arg not in (context / "Dockerfile").read_text()):
        return None
    labels = {k: build["labels"][k] for k in (_OWNER, _PROJECT, _FINGERPRINT)}
    image = service["image"]
    if (labels[_OWNER] != owner or not _HEX.fullmatch(labels[_FINGERPRINT])
            or not re.fullmatch(rf"elesim/{role}:[a-z0-9_]+-[a-z0-9_]+", image)):
        return None
    key = compatibility_key(context, role, args)
    folder = context / product.directory
    if folder.resolve() != folder:
        raise ValueError("unexpected native staging directory")
    fd = os.open(folder, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return Build(product, image, labels, key, folder / product.filename, fd, publish)
    except BaseException:
        os.close(fd)
        raise


def prepare(directory: Path, owner: str, command: list[str]) -> list[Build]:
    if platform.machine() not in ("x86_64", "amd64"):
        return []
    items = []
    options = []
    try:
        prefix = directory.parent.parent
        for role, service, context in _services(prefix, command):
            # An arbitrary overwrite candidate can replace files during its
            # final app install. It may consume, never seed, the user's cache.
            item = _eligible(role, service, context, owner,
                             publish=context.is_relative_to(prefix / "containers"))
            if item is None:
                continue
            items.append(item)
            item.staged = fetch(item.key, item.product.filename, item.dest)
            if item.staged:
                options.extend(["--build-arg", f"{item.product.digest_arg}={_sha(item.dest)}"])
            source = "verified binary" if item.staged else "source"
            print(f"[native] {role} {source} key={item.key}", file=sys.stderr, flush=True)
        if options:
            pos = command.index("build") + 1
            command[pos:pos] = options
        return items
    except BaseException as exc:
        finish(items, False)
        if not isinstance(exc, (*_RECOVERABLE, KeyError, TypeError)):
            raise
        print(f"[native] cache unavailable ({type(exc).__name__}), building from source", file=sys.stderr)
        return []


def _docker(*args: str) -> str:
    return subprocess.check_output(["docker", *args], text=True, stderr=subprocess.PIPE,
                                   timeout=45).strip()


def _extract(item: Build) -> None:
    """Copy one regular file from a stopped, image-ID-pinned container."""
    image = json.loads(_docker("image", "inspect", item.image))[0]
    if (image["Os"] != "linux" or image["Architecture"] != "amd64"
            or not re.fullmatch("sha256:[0-9a-f]{64}", image["Id"])
            or any(image["Config"]["Labels"].get(k) != v for k, v in item.labels.items())):
        raise ValueError("image identity changed")
    container = _docker("create", "--network=none", "--label", f"{_OWNER}={item.labels[_OWNER]}",
                        "--label", "io.elesim.native_export=1", image["Id"], "/bin/false")
    if not _HEX.fullmatch(container):
        raise ValueError("invalid temporary container ID")
    try:
        with tempfile.TemporaryDirectory(dir=item.dest.parent) as root:
            path = Path(root) / item.product.filename
            with tempfile.TemporaryFile(dir=root) as raw:
                subprocess.run(["docker", "cp", f"{container}:{item.product.image_path}", "-"],
                               stdout=raw, stderr=subprocess.PIPE, timeout=90, check=True)
                raw.seek(0)
                with tarfile.open(fileobj=raw, mode="r:") as archive:
                    member = archive.next()
                    if (not member or not member.isreg() or member.issparse()
                            or not 0 < member.size <= MAX_BYTES):
                        raise ValueError("unexpected build output")
                    with archive.extractfile(member) as stream, path.open("xb") as output:
                        os.fchmod(output.fileno(), 0o600)
                        shutil.copyfileobj(stream, output)
                    if archive.next() is not None or path.stat().st_size != member.size:
                        raise ValueError("unexpected build archive")
            remember(item.key, item.product.filename, path)
    finally:
        _docker("rm", "-v", container)


def finish(items: list[Build], success: bool) -> None:
    for item in items:
        try:
            if item.staged:
                item.dest.unlink(missing_ok=True)
            elif success and item.publish:
                _extract(item)
        except (*_RECOVERABLE, KeyError, TypeError, IndexError) as exc:
            print(f"[native] {item.product.filename} cache write failed ({type(exc).__name__})",
                  file=sys.stderr)
        finally:
            os.close(item.lock)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export verified native build outputs")
    parser.add_argument("output", type=Path)
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--log", action="append", default=[], type=Path,
                        help="Collect build keys from an EleSim build log (repeatable)")
    parser.add_argument("--base-url", default="")
    args = parser.parse_args()
    keys = dict.fromkeys(args.keys)
    for log in args.log:
        with log.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                match = re.search(r"\[native\] (?:pilot|sim) (?:source|verified binary) key=([a-f0-9]{64})\b", line)
                if match:
                    keys[match[1]] = None
    if not keys:
        parser.error("provide native build keys or --log with native build records")
    print(export_bundle(list(keys), args.output, args.base_url))


if __name__ == "__main__":
    main()
