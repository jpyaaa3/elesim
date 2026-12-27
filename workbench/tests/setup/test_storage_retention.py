from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

import pytest

from elesim_setup import build_cache, source_retention


@pytest.mark.parametrize("serial_builder", [True, False])
def test_builder_owns_only_its_store(tmp_path, monkeypatch, serial_builder):
    owner = str(uuid.uuid4())
    calls = []

    def fake(argv, *, env, text, timeout=None):
        calls.append(argv)
        assert env["BUILDX_CONFIG"] == str(tmp_path)
        assert argv[:3] == ["docker", "--context", "gpu2"]
        assert timeout == (None if "create" in argv else 5)
        if "create" in argv:
            name = argv[argv.index("--name") + 1]
            (tmp_path / "instances").mkdir()
            (tmp_path / "instances" / name).write_text(json.dumps({
                "Name": name, "Driver": "docker-container", "Nodes": [{"Name": name + "0"}]}))
        return ""

    monkeypatch.setenv("DOCKER_CONTEXT", "gpu2")
    monkeypatch.setenv("ELESIM_SERIAL_BUILD", "1")
    monkeypatch.setenv("ELESIM_SERIAL_BUILDER", str(int(serial_builder)))
    monkeypatch.setattr(subprocess, "check_output", fake)
    build_cache.prepare(tmp_path, owner)
    monkeypatch.setenv("ELESIM_SERIAL_BUILD", "0")
    monkeypatch.setenv("ELESIM_SERIAL_BUILDER", str(int(not serial_builder)))
    build_cache.prepare(tmp_path, owner)
    assert ("max-parallelism = 1" in (tmp_path / "buildkitd.toml").read_text()) is serial_builder
    builds = [call for call in calls if "create" in call]
    assert len(builds) == 1
    assert "docker-container" in builds[0] and "--use" not in builds[0]
    assert "default-load=true" in builds[0]
    assert 'maxUsedSpace = "32GB"' in (tmp_path / "buildkitd.toml").read_text()
    assert not any("prune" in call or "rm" in call for call in calls)
    with pytest.raises(ValueError, match="owner"):
        build_cache.prepare(tmp_path, str(uuid.uuid4()))


def test_builder_refuses_existing_worker_volume(tmp_path, monkeypatch):
    owner = uuid.uuid4()
    volume = f"buildx_buildkit_elesim-{owner.hex}0_state"
    def fake(argv, **kwargs):
        assert "create" not in argv
        return volume if "volume" in argv else ""
    monkeypatch.setattr(subprocess, "check_output", fake)
    with pytest.raises(ValueError, match="unowned"):
        build_cache.prepare(tmp_path, str(owner))


@pytest.mark.parametrize("stalled", ["container", "volume"])
def test_builder_inventory_timeout_never_creates_a_builder(tmp_path, monkeypatch, stalled):
    deadlines = []

    def fake(argv, *, env, text, timeout):
        assert argv[4] == "ls"
        if argv[3] == stalled:
            deadlines.append(timeout)
            raise subprocess.TimeoutExpired(argv, timeout)
        return ""

    monkeypatch.setattr(subprocess, "check_output", fake)
    with pytest.raises(RuntimeError, match=f"BuildKit {stalled} inventory timed out"):
        build_cache.prepare(tmp_path, str(uuid.uuid4()))
    assert deadlines == [5, 10, 20]
    assert not (tmp_path / "owner").exists()


def test_runtime_exec_and_no_build_do_not_create_builder(tmp_path):
    script = build_cache.wrapper(tmp_path, str(uuid.uuid4()))
    for args in (["exec", "dev", "build"], ["up", "-d", "--no-build", "dev"], ["config"]):
        subprocess.run(["bash", "-eu", "-c", script, "compose", *args], check=True)
    assert not (tmp_path / "cache").exists()


@pytest.fixture
def sources(tmp_path):
    state = tmp_path / "install-state.json"
    owner = hashlib.sha256(os.fsencode(state)).hexdigest()
    realm = tmp_path / "install-updates-v1" / owner
    ns = realm / "sources-v2" / ("a" * 64)
    def snapshot(n):
        rev = "git-" + f"{n:040x}"
        root = ns / "snapshots" / rev
        source = root / "elesim-main"
        source.mkdir(parents=True)
        (root / ".elesim-source-complete").write_text(source.name)
        (root / ".update-owner").write_text(str(state))
        return root
    current = snapshot(0)
    state.write_text(json.dumps({"source_root": str(current / "elesim-main"),
                                 "container_network": {"docker_context": "default", "docker_engine_id": "abc"}}))
    (ns / "current.json").write_text(json.dumps({"revision": current.name, "root_name": "elesim-main"}))
    (ns / ".lock").touch()
    (realm / ".lock").touch()
    return state, snapshot


def test_collect_only_retired_sources(sources, tmp_path, monkeypatch):
    state, snapshot = sources
    old, running, stopped, borrowed, opened, unknown = (snapshot(i) for i in range(1, 7))
    source_retention.register_reference(borrowed / "elesim-main", tmp_path / "other-install.json")
    (unknown / ".update-owner").unlink()
    foreign = tmp_path / "walking-rl"
    foreign.mkdir()
    monkeypatch.setattr(source_retention, "container_mounts", lambda *_: [running, stopped / "elesim-main", foreign])
    monkeypatch.setattr(source_retention, "host_references", lambda _: {opened / "elesim-main"})
    assert source_retention.collect(state) == [old]
    assert all(p.exists() for p in (running, stopped, borrowed, opened, unknown, foreign))
    assert Path(json.loads(state.read_text())["source_root"]).is_dir()
    assert source_retention.collect(state) == []


def test_active_update_and_unknown_container_inventory_preserve_snapshot(sources, monkeypatch):
    state, snapshot = sources
    old = snapshot(1)
    ns = old.parent.parent
    def unavailable(*args):
        raise OSError("inventory unavailable")
    monkeypatch.setattr(source_retention, "container_mounts", unavailable)
    with (ns.parent.parent / ".lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert source_retention.collect(state) == []
    with pytest.raises(OSError):
        source_retention.collect(state)
    assert old.exists()


def test_legacy_snapshot_never_collected(tmp_path):
    src = tmp_path / "sources-v2" / ("a"*64) / "snapshots" / ("git-" + "b"*40) / "src"
    src.mkdir(parents=True)
    state = tmp_path / "state"
    state.write_text(json.dumps({"source_root": str(src)}))
    assert source_retention.collect(state) == []
    assert src.is_dir()


def test_host_cwd_keeps_revision_until_process_exits(sources, tmp_path, monkeypatch):
    state, snapshot = sources
    used = snapshot(1)
    proc = subprocess.Popen(["sleep", "120"], cwd=used / "elesim-main")
    # Exercise the real child's procfs entries independently of machine-wide
    # ptrace restrictions on unrelated privileged processes.
    visible = tmp_path / "proc"
    visible.mkdir()
    (visible / str(proc.pid)).symlink_to(Path("/proc") / str(proc.pid))
    (visible / "self").symlink_to(Path("/proc/self"))
    scan = source_retention.host_references
    monkeypatch.setattr(source_retention, "host_references", lambda ns: scan(ns, procfs=visible))
    monkeypatch.setattr(source_retention, "container_mounts", lambda *_: [])
    try:
        assert source_retention.collect(state) == []
    finally:
        proc.terminate()
        proc.wait()
    assert source_retention.collect(state) == [used]


def test_developer_workspace_is_protected_even_without_container(sources, monkeypatch):
    state, snapshot = sources
    old = snapshot(1)
    data = json.loads(state.read_text())
    data["developer_attachment"] = {"workspace": str(old / "elesim-main")}
    state.write_text(json.dumps(data))
    monkeypatch.setattr(source_retention, "container_mounts", lambda *_: [])
    monkeypatch.setattr(source_retention, "host_references", lambda _: set())
    assert source_retention.collect(state) == []


def test_opaque_process_preserves_all_candidates(sources, monkeypatch):
    state, snapshot = sources
    old = snapshot(1)
    monkeypatch.setattr(source_retention, "container_mounts", lambda *_: [])
    def opaque(_):
        raise PermissionError("unreadable procfs")
    monkeypatch.setattr(source_retention, "host_references", opaque)
    with pytest.raises(PermissionError):
        source_retention.collect(state)
    assert old.is_dir()


def test_mount_inventory_uses_pinned_daemon_and_includes_stopped_containers(monkeypatch):
    running, stopped = "1" * 64, "2" * 64
    calls = []
    def docker(command, **kwargs):
        assert command[:3] == ["docker", "--context", "laboratory"]
        args = command[3:]
        calls.append(args)
        if args == ["info", "--format", "{{.ID}}"]:
            return "engine\n"
        if args == ["container", "ls", "-aq", "--no-trunc"]:
            return f"{running}\n{stopped}\n"
        assert args == ["container", "inspect", running, stopped]
        return json.dumps([{"Id": running, "Mounts": []}, {"Id": stopped, "Mounts": [
            {"Type": "bind", "Source": "/example/old-snapshot"}]}]).encode()
    monkeypatch.setattr(subprocess, "check_output", docker)
    assert source_retention.container_mounts("laboratory", "engine") == [Path("/example/old-snapshot")]
    with pytest.raises(ValueError, match="pin changed"):
        source_retention.container_mounts("laboratory", "different")
    assert len(calls) == 4


@pytest.mark.parametrize("initial,remaining,started", [(0, 0, False), (30, 21, True)])
def test_private_build_space_limit(tmp_path, monkeypatch, initial, remaining, started):
    monkeypatch.setenv("ELESIM_UPDATE_BUILD_BUDGET_GIB", "8")
    import sys
    name = 'elesim-' + uuid.uuid4().hex
    directory = tmp_path/'cache/buildx'
    release = tmp_path/'releases/pinned'
    release.mkdir(parents=True)
    (release/'manifest.json').write_text('{}')
    monkeypatch.setattr(build_cache, 'verify', lambda *a: name)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: subprocess.CompletedProcess(a, 0, stdout='true'))
    readings = iter([initial, remaining])
    def free(worker):
        assert worker == f'buildx_buildkit_{name}0'
        return next(readings)*1024**2
    monkeypatch.setattr(build_cache, '_worker_free_kib', free)
    marker = tmp_path/'running'
    code = 'import pathlib,time,sys; pathlib.Path(sys.argv[1]).touch(); time.sleep(60)'
    with pytest.raises(RuntimeError, match='space'):
        build_cache.guarded_build(directory, 'owner', [sys.executable, '-c', code, str(marker)])
    assert marker.exists() == started
