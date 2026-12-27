"""Host-only build guard checks. No live Docker Engine is required."""
import json
import os
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace
import uuid

import pytest

from elesim_setup import build_cache as cache


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    monkeypatch.delenv("ELESIM_DESKTOP_BUILD_HEADROOM_GIB", raising=False)
    monkeypatch.delenv("ELESIM_UPDATE_BUILD_BUDGET_GIB", raising=False)
    monkeypatch.setattr(cache, "verify", lambda *_: "private")
    monkeypatch.setattr(cache, "_desktop_disk", lambda: tmp_path / "docker_data.vhdx")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="true"))
    monkeypatch.setattr(cache, "_worker_free_kib", lambda _: 900 * 1024**2)
    usage = SimpleNamespace(free=4 * 1024**3)
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda _: usage)
    return tmp_path / "cache/buildx", usage


@pytest.mark.parametrize("role", ["pilot", "sim", "dev"])
def test_windows_headroom_before_first_bootstrap(desktop, monkeypatch, role):
    directory, _ = desktop
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("builder started"))
    with pytest.raises(RuntimeError, match=r"docker_data.vhdx.*4.00 GiB.*5 GiB reserve"):
        cache.build_space_floor(directory, "owner", (role,))


def test_estimate_is_advisory_and_override_preserves_full_guard(desktop, monkeypatch, capsys):
    directory, usage = desktop
    roles = ("pilot", "sim")
    usage.free = 6 * 1024**3
    assert cache.build_space_floor(directory, "owner", roles)[1] == 0
    assert "36 GiB for a cold build" in capsys.readouterr().err
    usage.free = 1024
    cache.build_space_floor(directory, "owner", ("ui", "tools"))
    monkeypatch.setenv("ELESIM_DESKTOP_BUILD_HEADROOM_GIB", "0")
    cache.build_space_floor(directory, "owner", roles)
    usage.free = 0
    with pytest.raises(RuntimeError, match="drive is full"):
        cache.build_space_floor(directory, "owner", roles)
    monkeypatch.setenv("ELESIM_DESKTOP_BUILD_HEADROOM_GIB", "-1")
    with pytest.raises(ValueError, match="ELESIM_DESKTOP_BUILD_HEADROOM_GIB"):
        cache.build_space_floor(directory, "owner", roles)


def test_timeout_retries_are_bounded_and_never_replay_a_bootstrap(desktop, monkeypatch, capsys):
    directory, usage = desktop
    usage.free = 10 * 1024**3
    calls = []

    def query(argv, *, timeout, **_):
        assert argv[1:3] == ["container", "inspect"]
        calls.append(timeout)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(argv, timeout)
        return SimpleNamespace(stdout="true")

    monkeypatch.setattr(subprocess, "run", query)
    cache.build_space_floor(directory, "owner", ("pilot",))
    assert calls == [5, 10]
    assert "retrying query" in capsys.readouterr().err


def test_worker_read_retries_stall_then_surfaces_exhaustion(monkeypatch):
    calls = []

    def query(argv, *, timeout, **_):
        assert argv == ["docker", "exec", "worker", "df", "-Pk", "/var/lib/buildkit"]
        calls.append(timeout)
        if len(calls) != 2:
            raise subprocess.TimeoutExpired(argv, timeout)
        return "header\n/dev/data 100 45 55 45% /var/lib/buildkit\n"

    monkeypatch.setattr(subprocess, "check_output", query)
    assert cache._worker_free_kib("worker") == 55
    with pytest.raises(RuntimeError, match="BuildKit free space timed out after 3 attempts"):
        cache._worker_free_kib("worker")
    assert calls == [5, 10, 5, 10, 20]


def test_malformed_worker_output_does_not_retry(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: calls.append(a) or "")
    with pytest.raises(ValueError, match="Cannot measure free space"):
        cache._worker_free_kib("worker")
    assert len(calls) == 1


def test_desktop_still_checked_during_docker_stall(tmp_path, monkeypatch):
    calls = []
    signals = []

    def wait(timeout):
        if not signals:
            raise subprocess.TimeoutExpired("compose", timeout)
        return 130

    def pending(readings, timeout):
        calls.append(timeout)
        return SimpleNamespace(done=set())

    child = SimpleNamespace(pid=321, wait=wait, poll=lambda: None)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(cache, "wait", pending)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    space = iter([9, 4])
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda _: SimpleNamespace(free=next(space)*1024**3))
    probes = SimpleNamespace(submit=lambda *a: object())
    with pytest.raises(RuntimeError, match="5 GiB reserve"):
        cache._build_one(["build"], "worker", 0, tmp_path / "disk.vhdx", 5, probes)
    assert calls == [2]
    assert signals == [(321, signal.SIGINT)]


def test_serial_roles_share_entire_update_budget(desktop, monkeypatch):
    directory, usage = desktop
    usage.free = 15 * 1024**3
    manifest = directory.parent.parent / "releases/old/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.touch()
    monkeypatch.setenv("ELESIM_SERIAL_BUILD", "1")
    monkeypatch.setenv("ELESIM_UPDATE_BUILD_BUDGET_GIB", "8")
    monkeypatch.delenv("ELESIM_NATIVE_BUILDS", raising=False)
    readings = iter([30, 25, 21])
    monkeypatch.setattr(cache, "_worker_free_kib", lambda _: next(readings) * 1024**2)
    calls = []
    monkeypatch.setattr(cache, "_build_one", lambda cmd, *args: calls.append(cmd[-1]) or 0)
    roles = ("pilot", "sim", "ui")
    with pytest.raises(RuntimeError, match="ELESIM_UPDATE_BUILD_BUDGET_GIB=8"):
        cache.guarded_build(directory, "owner", ["docker", "compose", "build", *roles], roles)
    assert calls == ["pilot", "sim"]


def test_native_artifact_preparation_per_serial_role(desktop, monkeypatch):
    from elesim_setup import native_build

    directory, usage = desktop
    usage.free = 60 * 1024**3
    monkeypatch.setenv("ELESIM_SERIAL_BUILD", "1")
    monkeypatch.setenv("ELESIM_NATIVE_BUILDS", "1")
    events = []

    def prepare(path, owner, step):
        assert path == directory and owner == "owner"
        step[-1:-1] = ["--build-arg", "CACHE=verified"]
        return [step[-1]]

    def run(step, *_):
        assert step[-3:-1] == ["--build-arg", "CACHE=verified"]
        events.append(step[-1])
        return 11 if step[-1] == "sim" else 0

    monkeypatch.setattr(native_build, "prepare", prepare)
    monkeypatch.setattr(native_build, "finish", lambda items, ok: events.append((items, ok)))
    monkeypatch.setattr(cache, "_build_one", run)
    roles = ("pilot", "sim", "ui")
    assert cache.guarded_build(directory, "owner", ["docker", "compose", "build", *roles], roles) == 11
    assert events == ["pilot", (["pilot"], True), "sim", (["sim"], False)]


@pytest.mark.parametrize("targets,serial,expected", [
    (["sim", "pilot"], "1", [["sim"], ["pilot"]]),
    (["sim", "pilot"], "0", [["sim", "pilot"]]),
    (["--no-cache", "sim", "pilot"], "1", [["--no-cache", "sim", "pilot"]]),
    ([], "1", [[]]),
])
def test_generated_wrapper_preserves_compose_arguments(tmp_path, targets, serial, expected):
    directory = tmp_path / "cache/buildx"
    owner = uuid.uuid4()
    name = "elesim-" + owner.hex
    (directory / "instances").mkdir(parents=True)
    (directory / "instances" / name).write_text(json.dumps({
        "Name": name, "Driver": "docker-container", "Nodes": [{"Name": name + "0"}]}))
    (directory / "owner").write_text(cache._registration(directory, name, "default"))
    helper = tmp_path / "maintenance/elesim_setup/build_cache.py"
    helper.parent.mkdir(parents=True)
    helper.write_bytes(Path(cache.__file__).read_bytes())
    fake = tmp_path / "docker"
    fake.write_text("""#!/bin/bash
case $1 in
  container) echo true ;;
  exec) echo '/dev/disk 900 10 890 1% /var/lib/buildkit' ;;
  compose) printf '%s\\n' "$*" ;;
  *) exit 66 ;;
esac
""")
    fake.chmod(0o755)
    environment = dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", DOCKER_CONTEXT="default",
                       ELESIM_NATIVE_BUILDS="0", ELESIM_SERIAL_BUILD=serial, WSL_DISTRO_NAME="")
    body = cache.wrapper(tmp_path, str(owner)) + 'exec "${elesim_build_guard[@]}" docker compose "$@"'
    prefix = ["--progress", "plain", "-f", "build", "build"]
    result = subprocess.run(["bash", "-eu", "-c", body, "wrapper", *prefix, *targets],
                            text=True, capture_output=True, check=True, env=environment)
    assert result.stdout.splitlines() == [" ".join(["compose", *prefix, *args]) for args in expected]
