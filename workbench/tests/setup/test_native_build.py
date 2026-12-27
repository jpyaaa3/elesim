"""The actual installer context and the host-only build/cache boundary."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest
import yaml

from elesim_setup import native_build as native
from elesim_setup.build_resources import BuildResources
from elesim_setup.container_installer import ContainerInstaller


@pytest.fixture
def local_cache(tmp_path, monkeypatch):
    root = tmp_path / "private"
    monkeypatch.setattr(native.platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("ELESIM_NATIVE_CACHE_DIR", str(root))
    monkeypatch.delenv("ELESIM_NATIVE_INDEX", raising=False)
    return root


def test_generated_install_and_host_export(local_state, local_cache, monkeypatch, tmp_path):
    state = local_state(roles=("pilot", "sim", "ui"))
    monkeypatch.setenv("ELESIM_HOST_WSLG", "0")
    monkeypatch.setenv("ELESIM_SOURCE_REVISION", "git-" + "1" * 40)
    installer = ContainerInstaller(state, shell_bashrc=tmp_path / "rc")
    installer._build_resources = BuildResources(serial_builder=True)
    installer.run()
    prefix = state.prefix_path
    config = prefix / "containers/compose.yaml"
    services = yaml.safe_load(config.read_text())["services"]
    guard = (state.bin_path / "elesim-compose").read_text()
    assert "ELESIM_SERIAL_BUILD=1" in guard and "ELESIM_NATIVE_BUILDS=1" in guard
    assert "ELESIM_SERIAL_BUILDER=1" in guard
    assert "ELESIM_HOST_GPU_CAPS" not in services["tools"]["environment"]
    assert "set -- pilot sim ui" in (state.bin_path / "elesim-build").read_text()
    for role in state.roles:
        build = services[role]["build"]
        assert (Path(build["context"]) / "see-native").is_dir()
        if role == "pilot":
            assert (Path(build["context"]) / "native-input").is_dir()
            assert build["args"]["ELESIM_CUROBO_INPUT"] == "native-input"
            assert "ELESIM_CUROBO_ARCH_LIST" not in build["args"]
            assert build["args"]["ELESIM_NVCC_THREADS"] == "1"
        if role == "sim":
            assert build["args"]["ELESIM_QUADRANTS_JOBS"] == "1"
            assert build["args"]["CASADI_BUILD_JOBS"] == "1"

    compose = ["docker", "compose", "--progress", "plain", "-f", str(config)]
    command = [*compose, "build", "sim", "pilot", "ui", "tools"]

    def config_json(argv, **kwargs):
        assert argv == [*compose, "config", "--format", "json"]
        return json.dumps({"services": services}).encode()

    monkeypatch.setattr(subprocess, "check_output", config_json)
    args = (prefix / "cache/buildx", installer._install_uuid, command)
    first = native.prepare(*args)
    assert [item.product.filename for item in first] == ["quadrants.so", "curobo.whl"]
    assert all(item.publish and not item.staged for item in first)
    assert "--build-arg" not in command
    native.finish(first, False)
    for item in first:
        path = tmp_path / item.product.filename
        path.write_bytes(item.key.encode())
        native.remember(item.key, item.product.filename, path)
    items = native.prepare(*args)
    assert len(items) == 2
    for item in items:
        assert item.staged and item.dest.read_bytes() == item.key.encode()
        assert f"{item.product.digest_arg}={hashlib.sha256(item.key.encode()).hexdigest()}" in command
    assert command[-4:] == ["sim", "pilot", "ui", "tools"]
    native.finish(items, False)
    assert not any(item.dest.exists() for item in items)

    # No site packages or checkout required by installed maintenance code.
    script = prefix / "maintenance/elesim_setup/native_build.py"
    out = tmp_path / "export"
    log = tmp_path / "build.log"
    log.write_text(f"[native] sim source key={items[0].key}\n"
                   f"[native] pilot verified binary key={items[1].key}\n"
                   f"unrelated key={'a' * 64}\n")
    subprocess.run([sys.executable, "-B", "-S", script, out, "--log", log],
                   check=True, cwd=tmp_path)
    assert set(json.loads((out / "native_index.json").read_text())["artifacts"]) == {
        item.key for item in items
    }


def test_portable_pilot_identity_survives_gpu_swap_and_worker_count(local_state, monkeypatch):
    monkeypatch.setenv("ELESIM_HOST_JETSON", "0")
    state = local_state(roles=("pilot",))
    keys = set()
    fingerprints = set()
    for caps, jobs in (("8.6", 1), ("8.9", 2), ("7.5,12.0", 2), ("", 1)):
        monkeypatch.setenv("ELESIM_HOST_GPU_CAPS", caps)
        monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.6+PTX")
        installer = ContainerInstaller(state)
        installer._build_resources = BuildResources(jobs=jobs)
        installer._write_role_context("pilot")
        context = installer._build_root / "pilot"
        recipe = (context / "Dockerfile").read_text()
        assert "TORCH_CUDA_ARCH_LIST='7.5;8.0;8.6;8.9;9.0;12.0+PTX'" in recipe
        args = installer._compose_build_args("pilot")
        assert args["ELESIM_CUROBO_JOBS"] == str(jobs)
        assert "ELESIM_CUROBO_ARCH_LIST" not in args
        fingerprints.add(installer._image_fingerprints["pilot"])
        keys.add(native.compatibility_key(context, "pilot", args))
    assert len(fingerprints) == len(keys) == 1
    installer._native_recipe = False
    assert installer._compose_build_args("pilot") == installer._role_build_args("pilot")


@pytest.fixture
def candidate(tmp_path, local_cache):
    prefix = tmp_path / "prefix$test"
    root = prefix / "maintenance/updates" / ("e" * 32) / ("build-" + "f" * 32)
    context = root / "build/pilot"
    (context / "native-input").mkdir(parents=True)
    for file in ("Dockerfile", "requirements.lock", "install_curobo.sh", "patch_curobo.py"):
        (context / file).write_text("ARG ELESIM_CUROBO_SHA256")
    labels = {native._OWNER: "owner", native._PROJECT: "project", native._FINGERPRINT: "b" * 64}
    opts = dict(ROLE="pilot", COMPUTE_MODE="cuda", ELESIM_CUROBO_ARCH_LIST="8.6+PTX",
                ELESIM_CUROBO_INPUT="native-input")
    service = dict(image="elesim/pilot:merry-frog",
                   build=dict(context=str(context), args=opts, labels=labels))
    path = root / "build.json"
    path.write_text(json.dumps({"services": {"pilot": service}}).replace("$", "$$"))
    command = ["docker", "compose", "-f", str(path), "build", "pilot"]
    return context, service, (prefix / "cache/buildx", "owner", command)


def test_candidate_reads_cache_but_cannot_seed_other_installs(candidate, monkeypatch):
    context, service, args = candidate
    monkeypatch.setattr(native, "_extract", lambda item: pytest.fail("untrusted writer"))
    items = native.prepare(*args)
    assert len(items) == 1 and not items[0].publish
    native.finish(items, True)
    key = items[0].key
    native.remember(key, "curobo.whl", context / "patch_curobo.py")
    items = native.prepare(*args)
    assert items[0].staged
    native.finish(items, True)
    assert not items[0].dest.exists()


def test_compatibility_contract(candidate):
    context, service, _ = candidate
    opts = service["build"]["args"]

    def key():
        return native.compatibility_key(context, "pilot", opts)

    original = key()
    (context / "app.py").write_text("# app only")
    opts["ELESIM_CUROBO_JOBS"] = "2"
    assert key() == original
    opts["ELESIM_CUROBO_ARCH_LIST"] = "8.9+PTX"
    assert key() != original
    opts["ELESIM_CUROBO_ARCH_LIST"] = "8.6+PTX"
    (context / "patch_curobo.py").write_text("changed")
    assert key() != original


@pytest.mark.parametrize("change", ["owner", "jetson", "cpu", "old", "unknown", "override"])
def test_ineligible_contexts_are_not_staged(candidate, change):
    context, service, args = candidate
    build = service["build"]
    if change == "owner":
        build["labels"][native._OWNER] = "other"
    elif change == "jetson":
        build["args"]["PILOT_TORCH_STACK"] = "jetson-cu126"
    elif change == "cpu":
        build["args"]["COMPUTE_MODE"] = "cpu"
    elif change == "old":
        (context / "native-input").rmdir()
    elif change == "unknown":
        build["context"] = str(context.parent.parent)
    else:
        args[2].insert(-1, "--no-cache")
    Path(args[2][3]).write_text(json.dumps({"services": {"pilot": service}}).replace("$", "$$"))
    assert not native.prepare(*args)


@pytest.mark.parametrize("failure", ["", "owner", "timeout", "symlink"])
def test_export_stopped_image_is_pinned_and_cleaned(candidate, local_cache, monkeypatch, failure):
    context, service, args = candidate
    image = "sha256:" + "a" * 64
    container = "c" * 64
    item = native._eligible("pilot", service, context, "owner", publish=True)
    calls = []

    def docker(*command):
        calls.append(command)
        if command[0] == "image":
            labels = {} if failure == "owner" else item.labels
            return json.dumps([dict(Os="linux", Architecture="amd64", Id=image,
                                    Config=dict(Labels=labels))])
        if command[0] == "create":
            assert "--network=none" in command and command[-2:] == (image, "/bin/false")
            return container
        assert command == ("rm", "-v", container)
        return container

    def copy(argv, *, stdout, **kwargs):
        assert argv == ["docker", "cp", container + ":" + item.product.image_path, "-"]
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 90)
        with tarfile.open(fileobj=stdout, mode="w:") as tar:
            file = tarfile.TarInfo("curobo.whl")
            if failure == "symlink":
                file.type = tarfile.SYMTYPE
            file.size = 4
            tar.addfile(file, io.BytesIO(b"test"))

    monkeypatch.setattr(native, "_docker", docker)
    monkeypatch.setattr(subprocess, "run", copy)
    native.finish([item], True)
    if failure == "owner":
        assert len(calls) == 1
    else:
        assert calls[-1] == ("rm", "-v", container)
    assert (local_cache / item.key / "curobo.whl").exists() == (not failure)
