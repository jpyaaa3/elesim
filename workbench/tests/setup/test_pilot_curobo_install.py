import subprocess
from pathlib import Path

import pytest

from elesim_setup import pilot_curobo_install as install


@pytest.fixture
def warmup(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    (snapshot / "config/pilot").mkdir(parents=True)
    (snapshot / "config/pilot/config.yaml").write_text("{}")
    (snapshot / "data").mkdir()
    calls = []
    identity = ["1" * 64]

    def check(command, **kwargs):
        assert command[-1] == "--identity"
        assert command[command.index("--network") + 1] == "none"
        assert "--read-only" in command
        return identity[0]

    def build(command, **kwargs):
        calls.append(command)
        seed = next(Path(x.removesuffix(":/seed:rw")) for x in command if x.endswith(":/seed:rw"))
        (seed / "identity").write_text(identity[0])
        (seed / "cache/cuda").mkdir(parents=True)
        (seed / "cache/cuda/kernel").write_bytes(b"kernel")

    monkeypatch.setattr(subprocess, "check_output", check)
    monkeypatch.setattr(subprocess, "run", build)

    def prepare(image):
        image_id = "sha256:" + image * 64
        install.prepare(tmp_path, snapshot, image_id, {"gpus": "all"})
        return install.installed_seed(tmp_path, image_id, install.runtime_data_digest(snapshot))

    return prepare, identity, calls


def test_pilot_identity_and_compile_use_only_selected_gpu(warmup, monkeypatch):
    prepare, _, calls = warmup
    monkeypatch.setenv("ELESIM_WARMUP_GPU", "2")
    probe = subprocess.check_output
    probes = []

    def record(args, **kwargs):
        probes.append(args)
        return probe(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", record)
    assert prepare("a")
    assert len(probes) == len(calls) == 1
    for command in probes + calls:
        assert command[command.index("--gpus") + 1] == "device=2"
        assert not any("CUDA_VISIBLE_DEVICES" in arg for arg in command)


def test_release_reuse_and_device_invalidation(warmup):
    prepare, identity, calls = warmup
    first = prepare("a")
    assert first and prepare("b") == first
    assert len(calls) == 1
    identity[0] = "2" * 64
    assert prepare("b") != first
    assert len(calls) == 2
    assert (first / "cache/cuda/kernel").read_bytes() == b"kernel"


def test_damaged_cache_is_preserved_and_not_mounted(warmup, tmp_path):
    prepare, _, calls = warmup
    first = prepare("a")
    kernel = first / "cache/cuda/kernel"
    kernel.write_bytes(b"damaged")
    digest = install.runtime_data_digest(tmp_path / "snapshot")
    assert install.installed_seed(tmp_path, "sha256:" + "a" * 64, digest) is None
    with pytest.raises(ValueError, match="integrity"):
        prepare("b")
    assert kernel.read_bytes() == b"damaged"
    assert len(calls) == 1


def test_cpu_skips_and_unsafe_gpu_cache_is_refused(tmp_path):
    install.prepare(tmp_path, tmp_path / "missing", "sha256:" + "a" * 64, {})
    assert not (tmp_path / "cache").exists()
    (tmp_path / "snapshot").mkdir()
    (tmp_path / "cache").symlink_to(tmp_path / "snapshot", target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe"):
        install.prepare(tmp_path, tmp_path / "snapshot", "sha256:" + "a" * 64, {"gpus": "all"})


def test_writable_receipt_not_used(warmup, tmp_path):
    prepare, _, _ = warmup
    assert prepare("a")
    receipt, = (tmp_path / "cache/pilot-curobo").glob("*.json")
    receipt.chmod(0o666)
    digest = install.runtime_data_digest(tmp_path / "snapshot")
    assert install.installed_seed(tmp_path, "sha256:" + "a" * 64, digest) is None
