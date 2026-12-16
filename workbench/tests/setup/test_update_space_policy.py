from types import SimpleNamespace

from elesim_setup import build_cache


def test_update_growth_is_unlimited_unless_configured(tmp_path, monkeypatch):
    release = tmp_path / "releases" / "old"
    release.mkdir(parents=True)
    (release / "manifest.json").touch()
    monkeypatch.setattr(build_cache, "verify", lambda *_: "builder")
    monkeypatch.setattr(build_cache.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="true"))
    gib = 1024**2
    monkeypatch.setattr(build_cache, "_worker_free_kib", lambda _: 50*gib)
    monkeypatch.delenv("ELESIM_UPDATE_BUILD_BUDGET_GIB", raising=False)
    directory = tmp_path / "cache" / "buildx"
    assert build_cache.build_space_floor(directory, "owner")[1] == 8*gib
    monkeypatch.setenv("ELESIM_UPDATE_BUILD_BUDGET_GIB", "12")
    assert build_cache.build_space_floor(directory, "owner")[1] == 38*gib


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
