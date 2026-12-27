from types import SimpleNamespace

import pytest

from elesim_setup import build_cache


def test_update_growth_is_unlimited_unless_configured(tmp_path, monkeypatch):
    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    release = tmp_path / "releases" / "old"
    release.mkdir(parents=True)
    (release / "manifest.json").touch()
    monkeypatch.setattr(build_cache, "verify", lambda *_: "builder")
    monkeypatch.setattr(build_cache.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="true"))
    gib = 1024**2
    monkeypatch.setattr(build_cache, "_worker_free_kib", lambda _: 50*gib)
    monkeypatch.delenv("ELESIM_UPDATE_BUILD_BUDGET_GIB", raising=False)
    directory = tmp_path / "cache" / "buildx"
    assert build_cache.build_space_floor(directory, "owner")[1] == 0
    monkeypatch.setenv("ELESIM_UPDATE_BUILD_BUDGET_GIB", "12")
    assert build_cache.build_space_floor(directory, "owner")[1] == 38*gib


def test_desktop_volume_requires_matching_engine_and_existing_disk(tmp_path, monkeypatch, capsys):
    disk = tmp_path / "Local App Data" / "docker_data.vhdx"
    disk.parent.mkdir()
    disk.touch()
    replies = {"docker": "Docker Desktop|local", "docker.exe": "other",
               "powershell.exe": "D:\\Local App Data\\docker_data.vhdx", "wslpath": str(disk)}
    calls = []

    def query(args, **kwargs):
        calls.append(args[0])
        return replies[args[0]] + "\r\n"

    monkeypatch.setattr(build_cache.subprocess, "check_output", query)
    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    assert build_cache._desktop_disk() is None and not calls
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    assert build_cache._desktop_disk() is None
    assert calls == ["docker", "docker.exe"]
    assert "Cannot match Docker Desktop engine IDs" in capsys.readouterr().err
    replies["docker.exe"] = "local"
    assert build_cache._desktop_disk() == disk
    disk.unlink()
    assert build_cache._desktop_disk() is None
    assert "Windows disk space unverified" in capsys.readouterr().err


def test_full_host_disk_rejects_before_builder_start(tmp_path, monkeypatch):
    monkeypatch.setattr(build_cache, "verify", lambda *_: "builder")
    monkeypatch.setattr(build_cache, "_desktop_disk", lambda: tmp_path / "disk.vhdx")
    monkeypatch.setattr(build_cache.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    monkeypatch.setattr(build_cache.subprocess, "run", lambda *a, **k: pytest.fail("unexpected start"))
    with pytest.raises(RuntimeError, match="Windows drive"):
        build_cache.build_space_floor(tmp_path, "owner")


def test_host_space_drop_interrupts_only_current_build(tmp_path, monkeypatch):
    disk = tmp_path / "docker_data.vhdx"
    monkeypatch.setattr(build_cache, "build_space_floor", lambda *_: ("worker", 0, disk))
    monkeypatch.setattr(build_cache, "_worker_free_kib", lambda _: 870*1024**2)
    monkeypatch.setattr(build_cache.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    signals = []

    def wait(timeout):
        if not signals:
            raise build_cache.subprocess.TimeoutExpired("build", timeout)
        return 130

    def start(command, start_new_session):
        assert start_new_session
        return SimpleNamespace(pid=1234, wait=wait, poll=lambda: None)

    monkeypatch.setattr(build_cache.subprocess, "Popen", start)
    monkeypatch.setattr(build_cache.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    with pytest.raises(RuntimeError, match="data drive is full"):
        build_cache.guarded_build(tmp_path, "owner", ["build"])
    assert signals == [(1234, build_cache.signal.SIGINT)]


def test_gpu_probe_detects_nvml_mismatch_and_skips_cpu(tmp_path):
    import os
    import subprocess
    from elesim_setup.instance_runtime import _gpu_start_guard
    from elesim_setup.state import ComputeSettings

    cpu, gpu = ComputeSettings("cpu"), ComputeSettings("inherit")
    state = SimpleNamespace(compute=gpu, ui_compute=gpu)
    instance = SimpleNamespace(compute_is_explicit=False, role_compute={"ui": cpu},
                               endpoints=[SimpleNamespace(role="ui")])
    assert not _gpu_start_guard(state, instance)
    instance.endpoints.append(SimpleNamespace(role="sim"))
    probe = tmp_path / "nvidia-smi"
    probe.write_text("#!/bin/sh\necho 'Failed to initialize NVML: Driver/library version mismatch' >&2\nexit 1\n")
    probe.chmod(0o755)
    run = subprocess.run(["bash", "-ec", _gpu_start_guard(state, instance)],
                         env=dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin"), capture_output=True, text=True)
    assert run.returncode != 0 and "(sim)" in run.stderr and "reboot" in run.stderr


@pytest.mark.parametrize("free_kib", [1, 1579356, 8 * 1024**2])
def test_positive_free_space_allows_start_and_continuation(tmp_path, monkeypatch, free_kib):
    monkeypatch.delenv("ELESIM_UPDATE_BUILD_BUDGET_GIB", raising=False)
    monkeypatch.setattr(build_cache, "verify", lambda *_: "builder")
    monkeypatch.setattr(build_cache, "_desktop_disk", lambda: tmp_path / "disk.vhdx")
    monkeypatch.setattr(build_cache.shutil, "disk_usage", lambda _: SimpleNamespace(free=free_kib * 1024))
    monkeypatch.setattr(build_cache.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="true"))
    monkeypatch.setattr(build_cache, "_worker_free_kib", lambda _: free_kib)
    waits = iter([False, True])

    def wait(timeout):
        if not next(waits):
            raise build_cache.subprocess.TimeoutExpired("build", timeout)
        return 0

    child = SimpleNamespace(wait=wait, poll=lambda: 0)
    monkeypatch.setattr(build_cache.subprocess, "Popen", lambda *a, **k: child)
    assert build_cache.guarded_build(tmp_path, "owner", ["build"]) == 0
