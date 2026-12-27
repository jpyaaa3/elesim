"""Package and apply a digest-pinned, management-only scoped container refresh.

The packer and pre-import verification use only the standard library. An
operator must independently check the archive digest before executing the zip.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile


_PACKAGES = {
    "elesim_setup": "payload/runtime/docker/setup/app/elesim_setup",
    "elesim_connections": "payload/runtime/docker/setup/app/elesim_connections",
    "elesim_protocol": "payload/runtime/common/protocol/elesim_protocol",
}
_HOST = (
    "operation_lock", "host_helper", "source_target", "image_cleanup", "instance_remove",
    "instance_listing", "releases", "instance_identity", "readable_names", "manager_ownership",
)
_BIND = "/opt/elesim/management"


def _hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _package_file(key: str) -> bool:
    path = PurePosixPath(key)
    if (len(path.parts) < 2 or path.parts[0] not in _PACKAGES or str(path) != key
            or "\\" in key or any(p.startswith(".") or p == "__pycache__" for p in path.parts)):
        return False
    if path.suffix == ".py":
        return True
    return (path.parts[:2] in {("elesim_setup", "setup_web"),
                              ("elesim_connections", "connection_manager_web")}
            and path.suffix in {".css", ".js", ".svg", ".html", ".json", ".otf"})


def pack(root: Path, output: Path, *, commit: str | None) -> str:
    """Include only the three management packages. No checkout, configs or caches."""
    contents = {}
    if commit is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("expected a full, reviewed Git commit")
        archive = subprocess.check_output([
            "git", "-C", str(root), "--no-replace-objects", "archive", "--format=tar",
            commit, "--", *_PACKAGES.values(),
        ])
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            if stream.pax_headers.get("comment") != commit:
                raise ValueError("unexpected Git archive revision")
            for item in stream:
                if item.isdir():
                    continue
                if not item.isfile():
                    raise ValueError("links are not allowed in a management package")
                for name, directory in _PACKAGES.items():
                    if item.name.startswith(directory + "/"):
                        key = name + item.name[len(directory):]
                        if _package_file(key):
                            contents[key] = stream.extractfile(item).read()
                        break
    else:
        for name, directory in _PACKAGES.items():
            base = root / directory
            if base.resolve() != base:
                raise ValueError("unsafe management package root")
            for item in base.rglob("*"):
                if item.is_symlink():
                    raise ValueError("links are not allowed in a management package")
                key = f"{name}/{item.relative_to(base).as_posix()}"
                if item.is_file() and _package_file(key):
                    contents[key] = item.read_bytes()
    for name in _PACKAGES:
        if f"{name}/__init__.py" not in contents:
            raise ValueError(f"missing package {name}")
    contents["__main__.py"] = contents["elesim_setup/management_refresh.py"]
    contents["revision"] = (commit or "working-tree").encode()
    with output.open("xb") as target, zipfile.ZipFile(target, "w") as bundle:
        os.fchmod(target.fileno(), 0o600)
        for key, data in sorted(contents.items()):
            bundle.writestr(zipfile.ZipInfo(key), data, compress_type=zipfile.ZIP_DEFLATED)
    return _hash(output.read_bytes())


def _read(path: Path) -> bytes:
    if path.resolve() != path:
        raise ValueError(f"unsafe installation path: {path}")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
        raise ValueError(f"expected an owned, singly-linked regular file: {path}")
    return path.read_bytes()


def _write(path: Path, data: bytes, mode: int) -> None:
    if path.resolve() != path:
        raise ValueError(f"unsafe installation path: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fchmod(stream.fileno(), mode)
            os.fsync(stream.fileno())
            os.replace(temp, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temp.unlink(missing_ok=True)


def _compose(owner, site: Path, original: bytes) -> bytes:
    """Only administrative services get a read-only management import path."""
    import yaml

    data = yaml.safe_load(original)
    services = data["services"]
    previous = _previous_site(owner, original)
    for name in ("tools", "manager", "runtime-tools"):
        if name == "runtime-tools" and name not in services:
            continue
        service = services[name]
        if previous:
            service["environment"] = dict(service["environment"])
            service["volumes"] = list(service["volumes"])
            if (service["environment"].pop("PYTHONPATH", None) != _BIND
                    or service["environment"].pop("PYTHONDONTWRITEBYTECODE", None) != "1"
                    or not service["volumes"] or service["volumes"].pop() != _mount(previous)):
                raise ValueError(f"management overlay changed: {name}")
        if (service["labels"]["io.elesim.install_uuid"] != owner.install_uuid
                or service["image"] != services["tools"]["image"]
                or service["image"] not in owner.docker.local_images
                or "PYTHONPATH" in service["environment"]
                or any(_BIND in str(mount) for mount in service["volumes"])):
            raise ValueError(f"unrecognized or previously refreshed management service: {name}")
        # Keep aliases shared with other Compose services unmodified.
        service["environment"] = dict(service["environment"], PYTHONPATH=_BIND, PYTHONDONTWRITEBYTECODE="1")
        service["volumes"] = [*service["volumes"], _mount(site)]
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True).encode()


def _mount(site: Path):
    return {"type": "bind", "source": str(site), "target": _BIND, "read_only": True,
            "bind": {"create_host_path": False}}


def _previous_site(owner, original: bytes) -> Path | None:
    import yaml
    from elesim_setup.releases import runtime_data_digest

    tools = yaml.safe_load(original)["services"]["tools"]
    if tools["environment"].get("PYTHONPATH") != _BIND:
        return None
    last = tools["volumes"][-1]
    site = Path(last.get("source", "")) if isinstance(last, dict) else Path()
    base = site.parent
    if (site.name != "site" or base.parent != owner.prefix_path / "maintenance"
            or not re.fullmatch("management-[0-9a-f]{64}", base.name)
            or _read(base / "status") != b"applied"):
        raise ValueError("invalid previous management site")
    journal = json.loads(_read(base / "journal.json"))
    if (journal["uuid"] != owner.install_uuid or journal["package"] != base.name
            or journal["files"]["compose"]["after"] != _hash(original)
            or journal["site"] != runtime_data_digest(site)):
        raise ValueError("previous management site or binding changed")
    return site


def _targets(owner):
    return {
        **{name: owner.prefix_path / "maintenance/elesim_setup" / (name + ".py") for name in _HOST},
        "compose": owner.prefix_path / "containers/compose.yaml",
        "operator": owner.bin_path / "elesim",
        "manifest": owner.path,
    }


def _preflight(owner, site: Path):
    from elesim_setup.instance_identity import is_scoped_project
    from elesim_setup.ownership import WrapperOwnership
    from elesim_setup.state import InstallState

    prefix = owner.prefix_path
    paths = _targets(owner)
    state_file = prefix / "install-state.json"
    _read(state_file)
    state = InstallState.load(state_file)
    docker = owner.docker
    if (state.install_mode != "container" or state.prefix_path != prefix or state.bin_path != owner.bin_path
            or not docker or not is_scoped_project(owner.install_uuid, docker.project)
            or docker.context != state.container_network.docker_context
            or docker.engine_id != state.container_network.docker_engine_id
            or Path(docker.compose_file) != paths["compose"]
            or owner.path != prefix / "install-ownership.json"
            or str(prefix / "maintenance") not in owner.managed_roots
            or site.resolve() != site or "$" in str(site)):
        raise ValueError("expected an owned scoped container installation with a pinned engine")
    wrappers = {item.path: item for item in owner.wrappers}
    for name in ("elesim", "elesim-net", "elesim-register", "elesim-instance", "elesim-connections", "elesim-compose"):
        path = owner.bin_path / name
        _read(path)
        if wrappers.get(str(path)) != WrapperOwnership.from_path(path):
            raise ValueError(f"unowned or modified wrapper: {path}")
    owned = {Path(item.path) for item in owner.owned_paths if item.kind == "file"}
    for name in (*_HOST, "compose"):
        path = paths[name]
        if name == "source_target" and not os.path.lexists(path) and path not in owned:
            continue
        if path not in owned:
            raise ValueError(f"unowned management file: {path}")
        _read(path)
    _read(owner.path)
    original = _read(paths["compose"])
    previous = _previous_site(owner, original)
    if previous:
        journal = json.loads(_read(previous.parent / "journal.json"))
        for name in (*_HOST, "operator"):
            if _hash(_read(paths[name])) != journal["files"][name]["after"]:
                raise ValueError(f"previous management file changed: {name}")
    return state, _compose(owner, site, original)


def _stage(bundle: zipfile.ZipFile, site: Path, dependencies: Path, state) -> bytes:
    site.mkdir(mode=0o700)
    for key in bundle.namelist():
        if key in {"__main__.py", "revision"}:
            continue
        if not _package_file(key):
            raise ValueError(f"invalid package member {key!r}")
        path = site / key
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(bundle.read(key))
    (site / "elesim_dependencies.pth").write_text(str(dependencies) + "\n", encoding="utf-8")
    return _render_operator(site, dependencies, state)


def _render_operator(site, dependencies, state):
    # Render from the staged package so the installed shell references this
    # private site, never the archive, the source checkout or the caller's cwd.
    return subprocess.check_output([
        "/usr/bin/python3", "-I", "-B", "-S", "-c",
        "import sys; sys.path[:0]=sys.argv[1:3]; from pathlib import Path; "
        "from elesim_setup.shell import render_operator_wrapper; "
        "import elesim_connections.instance_update, elesim_connections.connection_gui, "
        "elesim_setup.cli, elesim_setup.network, numpy, yaml, paramiko; "
        "print(render_operator_wrapper(Path(sys.argv[3]), scoped=True, prefix=Path(sys.argv[4]), "
        "tailscale=sys.argv[5]=='True'), end='')",
        str(site), str(dependencies), str(state.bin_path), str(state.prefix_path),
        str(state.container_network.uses_tailscale_sidecar),
    ], timeout=60)


def _snapshot(prefix: Path) -> str:
    """Rollback may not revert protection for deployments created since refresh."""
    paths = [prefix / "install-state.json", prefix / "maintenance/instance-updates.enabled"]
    for pattern in ("connections/*/versions.json", "instances/*/state.json",
                    "maintenance/updates/*/retention.json", "maintenance/instance-retention/*/retention.json"):
        paths.extend(prefix.glob(pattern))
    return _hash(json.dumps([(str(path), _hash(_read(path))) for path in sorted(paths)
                             if os.path.lexists(path)]).encode())


def _journal(base, owner, contents):
    from elesim_setup.releases import runtime_data_digest

    paths = _targets(owner)
    records = {}
    for name, path in paths.items():
        old = _read(path) if os.path.lexists(path) else None
        if old is not None:
            _write(base / name, old, 0o600)
        records[name] = {
            "before": _hash(old) if old is not None else None,
            "after": _hash(contents[name]),
            "mode": stat.S_IMODE(path.stat().st_mode) if old is not None else 0o644,
        }
    data = dict(uuid=owner.install_uuid, baseline=_snapshot(owner.prefix_path), files=records,
                package=base.name, site=runtime_data_digest(base / "site"))
    _write(base / "journal.json", json.dumps(data, sort_keys=True).encode(), 0o600)
    return data


def _restore(base, owner):
    paths = _targets(owner)
    data = json.loads(_read(base / "journal.json"))
    if (data["uuid"] != owner.install_uuid or data["package"] != base.name
            or data["baseline"] != _snapshot(owner.prefix_path)
            or set(data["files"]) != set(paths)):
        raise ValueError("installation or version state changed since refresh; rollback blocked")
    backups = {}
    for name, path in paths.items():
        row = data["files"][name]
        current = _hash(_read(path)) if os.path.lexists(path) else None
        if current not in {row["before"], row["after"]}:
            raise ValueError(f"file changed after refresh: {path}")
        if row["before"] is None:
            if name != "source_target":
                raise ValueError("unexpected missing backup")
        else:
            backups[name] = _read(base / name)
            if _hash(backups[name]) != row["before"] or row["mode"] & ~0o777:
                raise ValueError(f"backup changed: {name}")
    # Never reactivate an earlier overlay after it has drifted.
    _previous_site(owner, backups["compose"])
    for name, path in paths.items():
        if name in backups:
            _write(path, backups[name], data["files"][name]["mode"])
        else:
            path.unlink(missing_ok=True)
    _write(base / "status", b"restored", 0o600)


def _refresh(owner, bundle, base, dependencies):
    from elesim_setup.ownership import OwnedPath, WrapperOwnership

    paths = _targets(owner)
    site = base / "site"
    state, compose = _preflight(owner, site)
    if base.exists():
        if not (base / "status").is_file() or _read(base / "status") != b"restored":
            raise ValueError("management refresh already staged; inspect --status or restore --rollback")
        history = Path(tempfile.mkdtemp(prefix="management-restored-", dir=base.parent))
        base.rename(history / base.name)
    base.mkdir(mode=0o700)
    try:
        operator = _stage(bundle, site, dependencies, state)
        contents = {name: _read(site / "elesim_setup" / (name + ".py")) for name in _HOST}
        contents.update(compose=compose, operator=operator)
        extra = () if paths["source_target"].exists() else (OwnedPath(str(paths["source_target"]), "file"),)
        manifest = replace(owner, owned_paths=(*owner.owned_paths, *extra), wrappers=tuple(
            WrapperOwnership(item.path, _hash(operator)) if item.path == str(paths["operator"]) else item
            for item in owner.wrappers
        )).validate()
        contents["manifest"] = (json.dumps(manifest.to_dict(), indent=2) + "\n").encode()
        journal = _journal(base, owner, contents)
    except BaseException:
        # This invocation created the private staging directory. No existing
        # installation file has been changed before the journal is complete.
        shutil.rmtree(base)
        raise
    try:
        for name, path in paths.items():
            _write(path, contents[name], journal["files"][name]["mode"])
        subprocess.run([str(paths["operator"]), "versions", "--help"], check=True,
                       stdout=subprocess.DEVNULL, timeout=30)
        _write(base / "status", b"applied", 0o600)
    except BaseException:
        _restore(base, owner)
        raise


def _manage(archive: Path, args):
    if not re.fullmatch(r"[a-f0-9]{64}", args.sha256) or _hash(_read(archive)) != args.sha256:
        raise ValueError("management archive digest mismatch")
    if not args.dependencies.is_absolute() or args.dependencies.resolve() != args.dependencies or not args.dependencies.is_dir():
        raise ValueError("an exact absolute bootstrap dependency site is required")
    with zipfile.ZipFile(archive) as bundle:
        revision = bundle.read("revision").decode()
        if args.require_commit and (not re.fullmatch("[a-f0-9]{40}", args.require_commit)
                                    or args.require_commit != revision):
            raise ValueError("management revision mismatch")
        sys.path[:0] = [str(archive), str(args.dependencies)]
        from elesim_setup.instance_publication import _locked, _owner, _docker
        from elesim_setup.ownership import _ownership_manifest_lock
        owner = _owner(args.prefix)
        base = args.prefix / "maintenance" / ("management-" + args.sha256)
        if base.resolve() != base:
            raise ValueError("unsafe management backup path")
        print(f"[management] {owner.install_uuid} {revision} {base}", flush=True)
        if args.status:
            status = (_read(base / "status").decode() if (base / "status").exists()
                      else "interrupted" if (base / "journal.json").exists() else "not applied")
            if status == "applied" and _previous_site(owner, _read(_targets(owner)["compose"])) != base / "site":
                status = "superseded"
            print(status)
            return
        if not (args.apply or args.rollback):
            _preflight(owner, base / "site")
            print("Plan only. No installation files changed.")
            return
        with _locked(args.prefix) as locked, _ownership_manifest_lock(owner.path):
            from elesim_setup.ownership import OwnershipManifest
            if (locked != owner or OwnershipManifest.load(owner.path) != owner
                    or any((args.prefix / "instances/.locks").glob("*.update"))
                    or _docker(owner.docker.context, "ps", "-q", "--filter",
                               "label=io.elesim.install_uuid=" + owner.install_uuid, "--filter",
                               "label=io.elesim.manager_invocation").strip()):
                raise ValueError("installation changed, manager active or update unresolved")
            if args.rollback:
                _restore(base, owner)
                print("Management files restored.")
            else:
                _refresh(owner, bundle, base, args.dependencies)
                print("Management refresh completed. No applications were started.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if Path(sys.argv[0]).suffix == ".py":
        parser.add_argument("action", choices=["pack"])
        parser.add_argument("output", type=Path)
        ref = parser.add_mutually_exclusive_group(required=True)
        ref.add_argument("--commit")
        ref.add_argument("--working-tree", action="store_true")
        args = parser.parse_args(argv)
        print(pack(Path(__file__).resolve().parents[6], args.output, commit=args.commit))
        return
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--dependencies", type=Path, required=True)
    parser.add_argument("--require-commit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--rollback", action="store_true")
    mode.add_argument("--status", action="store_true")
    _manage(Path(sys.argv[0]).absolute(), parser.parse_args(argv))


if __name__ == "__main__":
    main()
