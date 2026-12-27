"""The management overlay must leave app pins, images and operator data alone."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest
import yaml

from elesim_setup import management_refresh as refresh
from elesim_setup.container_installer import ContainerInstaller
from elesim_setup.ownership import OwnershipManifest, WrapperOwnership
from elesim_setup.state import ContainerNetworkSettings


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    path = tmp_path_factory.mktemp("manager") / "refresh.pyz"
    sha = refresh.pack(root, path, commit=None)
    assert sha == refresh._hash(path.read_bytes())
    return path, sha


@pytest.fixture
def legacy(local_state, monkeypatch):
    state = local_state(roles=("ui",), container_network=ContainerNetworkSettings(
        docker_context="test-context", docker_engine_id="engine-a",
    ))
    prefix = state.prefix_path
    monkeypatch.setenv("ELESIM_SOURCE_REVISION", "git-" + "5"*40)
    monkeypatch.setenv("ELESIM_HOST_WSLG", "0")
    ContainerInstaller(state, shell_bashrc=prefix.parent / ".bashrc").run()
    owner = OwnershipManifest.load(prefix / "install-ownership.json")
    operator = owner.bin_path / "elesim"
    operator.write_text("#!/bin/sh\necho legacy\n")
    target = prefix / "maintenance/elesim_setup/source_target.py"
    target.unlink()
    owner = replace(owner, owned_paths=tuple(item for item in owner.owned_paths if item.path != str(target)),
                    wrappers=tuple(WrapperOwnership.from_path(operator) if item.path == str(operator)
                                   else item for item in owner.wrappers))
    owner.path.write_text(json.dumps(owner.to_dict()))
    (prefix / "maintenance/elesim_setup/host_helper.py").write_text("# old\n")
    for relative in ("instances/demo/cache/test", "instances/demo/state.json", "apps/ui/config/test.yaml"):
        path = prefix / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("preserve")
    return owner


def test_archive_contains_only_package_sources_and_assets(archive, tmp_path):
    path, _ = archive
    with zipfile.ZipFile(path) as bundle:
        assert bundle.read("revision") == b"working-tree"
        assert {"elesim_setup/instance_listing.py", "elesim_setup/management_refresh.py",
                "elesim_connections/connection_manager_web/app.js", "elesim_protocol/__init__.py",
                "elesim_setup/host_helper.py"} <= set(bundle.namelist())
        assert all(name in {"revision", "__main__.py"} or refresh._package_file(name)
                   for name in bundle.namelist())
        assert not any("__pycache__" in name or name.endswith(".yaml") for name in bundle.namelist())
    for invalid in ("main", "a" * 39, "--output=file"):
        with pytest.raises(ValueError, match="reviewed"):
            refresh.pack(tmp_path, tmp_path / "ignored.pyz", commit=invalid)


def test_digest_and_pinned_commit_checked_before_import(archive, tmp_path):
    path, sha = archive
    cli = [sys.executable, "-I", "-B", "-S", str(path), "--prefix", str(tmp_path / "absent"),
           "--dependencies", str(tmp_path)]
    for args, message in ((["--sha256", "a"*64], "digest mismatch"),
                          (["--sha256", sha, "--require-commit", "0"*40], "revision mismatch")):
        result = subprocess.run(cli + args, capture_output=True, text=True)
        assert result.returncode != 0 and message in result.stderr
    assert not (tmp_path / "absent").exists()


def _contents(paths):
    return {name: path.read_bytes() if path.exists() else None for name, path in paths.items()}


def test_apply_rollback_does_not_touch_apps_or_existing_wrappers(legacy, archive, tmp_path, monkeypatch):
    path, sha = archive
    prefix = legacy.prefix_path
    base = prefix / "maintenance" / ("management-" + sha)
    original = _contents(refresh._targets(legacy))
    protected = {item.path: Path(item.path) for item in legacy.wrappers if Path(item.path).name != "elesim"}
    protected.update({name: prefix / name for name in ("instances/demo/cache/test", "instances/demo/state.json",
                                                      "apps/ui/config/test.yaml", "install-state.json")})
    snapshots = _contents(protected)
    monkeypatch.setattr(refresh, "_render_operator", lambda *_: b"#!/bin/sh\nexit 0\n")
    with zipfile.ZipFile(path) as bundle:
        refresh._refresh(legacy, bundle, base, tmp_path)
    current = OwnershipManifest.load(legacy.path)
    assert WrapperOwnership.from_path(legacy.bin_path / "elesim") in current.wrappers
    assert (base / "status").read_text() == "applied"
    assert _contents(protected) == snapshots
    original_services = yaml.safe_load(original["compose"])["services"]
    for name, service in yaml.safe_load(refresh._targets(legacy)["compose"].read_bytes())["services"].items():
        if name in ("manager", "tools", "runtime-tools"):
            mount = service["volumes"].pop()
            assert mount["read_only"] and Path(mount["source"]) == base / "site"
            assert service["environment"].pop("PYTHONPATH") == mount["target"]
            assert service["environment"].pop("PYTHONDONTWRITEBYTECODE") == "1"
        assert service == original_services[name]
    refresh._restore(base, current)
    assert _contents(refresh._targets(legacy)) == original
    assert _contents(protected) == snapshots


def test_failed_probe_restores_exact_manifest_and_files(legacy, archive, tmp_path, monkeypatch):
    path, sha = archive
    base = legacy.prefix_path / "maintenance" / ("management-" + sha)
    original = _contents(refresh._targets(legacy))
    monkeypatch.setattr(refresh, "_render_operator", lambda *_: b"#!/bin/sh\nexit 31\n")
    with pytest.raises(subprocess.CalledProcessError), zipfile.ZipFile(path) as bundle:
        refresh._refresh(legacy, bundle, base, tmp_path)
    assert (base / "status").read_text() == "restored"
    assert _contents(refresh._targets(legacy)) == original


def test_refresh_rejects_modified_wrappers_and_stale_rollback(legacy, archive, tmp_path, monkeypatch):
    path, sha = archive
    base = legacy.prefix_path / "maintenance" / ("management-" + sha)
    wrapper = legacy.bin_path / "elesim-net"
    saved = wrapper.read_bytes()
    wrapper.write_text("tampered")
    with pytest.raises(ValueError, match="modified wrapper"):
        refresh._preflight(legacy, base / "site")
    wrapper.write_bytes(saved)
    monkeypatch.setattr(refresh, "_render_operator", lambda *_: b"#!/bin/sh\nexit 0\n")
    with zipfile.ZipFile(path) as bundle:
        refresh._refresh(legacy, bundle, base, tmp_path)
    state = legacy.prefix_path / "instances/demo/state.json"
    state.write_text("changed pin")
    with pytest.raises(ValueError, match="version state changed"):
        refresh._restore(base, legacy)
    state.write_text("preserve")
    (legacy.bin_path / "elesim").write_text("user edit")
    before = _contents(refresh._targets(legacy))
    with pytest.raises(ValueError, match="file changed"):
        refresh._restore(base, legacy)
    assert _contents(refresh._targets(legacy)) == before


@pytest.mark.skipif(not os.environ.get("ELESIM_TEST_MANAGEMENT_DEPS"), reason="requires pinned bootstrap dependency site")
def test_packaged_cli_with_real_bootstrap_dependencies(legacy, archive, tmp_path, monkeypatch):
    path, sha = archive
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\n[ "$1" = --context ] && [ "$2" = test-context ] || exit 90\n'
                      'case "$3" in info) echo engine-a ;; ps) : ;; *) exit 91 ;; esac\n')
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    cli = ["/usr/bin/python3", "-I", "-B", "-S", path, "--prefix", legacy.prefix_path,
           "--dependencies", os.environ["ELESIM_TEST_MANAGEMENT_DEPS"], "--sha256", sha]
    before = _contents(refresh._targets(legacy))
    subprocess.run(cli, check=True)
    assert _contents(refresh._targets(legacy)) == before
    subprocess.run([*cli, "--apply"], check=True)
    subprocess.run([*cli, "--status"], check=True)
    for action in ("versions", "_version-host", "rollback"):
        subprocess.run([legacy.bin_path / "elesim", action, "--help"], check=True)
    subprocess.run([*cli, "--rollback"], check=True)
    assert _contents(refresh._targets(legacy)) == before


def test_refresh_upgrades_only_a_verified_previous_site(legacy, archive, tmp_path, monkeypatch):
    path, sha = archive
    base = legacy.prefix_path / "maintenance" / ("management-" + sha)
    next_base = base.with_name("management-" + "a"*64)
    monkeypatch.setattr(refresh, "_render_operator", lambda *_: b"#!/bin/sh\nexit 0\n")
    with zipfile.ZipFile(path) as bundle:
        refresh._refresh(legacy, bundle, base, tmp_path)
        owner = OwnershipManifest.load(legacy.path)
        prior = _contents(refresh._targets(owner))
        module = base / "site/elesim_connections/instance_update.py"
        body = module.read_bytes()
        module.write_bytes(b"stale")
        with pytest.raises(ValueError, match="previous management site"):
            refresh._refresh(owner, bundle, next_base, tmp_path)
        module.write_bytes(body)
        refresh._refresh(owner, bundle, next_base, tmp_path)
        current = OwnershipManifest.load(owner.path)
        compose = refresh._targets(owner)["compose"].read_bytes()
        assert refresh._previous_site(current, compose) == next_base / "site"
        assert str(base).encode() not in compose
        module.write_bytes(b"stale")
        with pytest.raises(ValueError, match="previous management site"):
            refresh._restore(next_base, current)
        module.write_bytes(body)
        refresh._restore(next_base, current)
        assert _contents(refresh._targets(owner)) == prior
