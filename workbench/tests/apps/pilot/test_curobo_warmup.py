import os
import subprocess
import sys
from types import SimpleNamespace

from elesim_pilot import curobo_warmup as warmup


def test_probe_does_not_create_a_torch_context_and_keys_model_and_gpu(tmp_path, monkeypatch):
    generator = tmp_path / "cuda_robot_model/cuda_robot_generator.py"
    generator.parent.mkdir()
    generator.write_bytes(b"generator")
    world = tmp_path / "world.yaml"
    world.write_text("{}")
    for name in ("arm.urdf", "robot.yml", "metadata.json"):
        (tmp_path / name).write_text(name)
    device = [b'[13000,"GPU",8,6]']

    def probe(command, **options):
        assert command[-1] == "--device"
        assert options["timeout"] > 0
        return device[0]

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(cuda="13")))
    monkeypatch.setattr(warmup.util, "find_spec", lambda _: SimpleNamespace(origin=tmp_path / "__init__.py"))
    monkeypatch.setattr(warmup.metadata, "version", lambda name: "1.0")
    monkeypatch.setattr(subprocess, "check_output", probe)
    original = warmup.identity(tmp_path, world)
    assert warmup.identity(tmp_path, world) == original
    (tmp_path / "arm.urdf").write_text("changed")
    changed = warmup.identity(tmp_path, world)
    assert changed != original
    device[0] = b'[13000,"GPU",8,7]'
    assert warmup.identity(tmp_path, world) != changed


def test_restore_copies_once_and_preserves_seed_and_existing_kernels(tmp_path, monkeypatch):
    seed = tmp_path / "seed"
    kernel = seed / "cache/xdg/warp/kernel"
    kernel.parent.mkdir(parents=True)
    kernel.write_bytes(b"installed")
    key = "a" * 64
    (seed / "identity").write_text(key)
    monkeypatch.setattr(warmup, "SEED", seed)
    monkeypatch.setattr(warmup, "identity", lambda model, world: key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CUDA_CACHE_PATH", "old")
    monkeypatch.setenv("XDG_CACHE_HOME", "old")
    assert warmup.restore(tmp_path, tmp_path) == 'restored'
    target = tmp_path / ".cache/elesim-curobo" / key
    assert os.environ["CUDA_CACHE_PATH"] == str(target / "cuda")
    assert os.environ["XDG_CACHE_HOME"] == str(target / "xdg")
    copy = target / "xdg/warp/kernel"
    assert copy.read_bytes() == b"installed"
    copy.write_bytes(b"updated")
    assert warmup.restore(tmp_path, tmp_path) == 'reused'
    assert kernel.read_bytes() == b"installed"
    assert copy.read_bytes() == b"updated"


def test_absent_or_incompatible_seed_keeps_runtime_environment(tmp_path, monkeypatch):
    seed = tmp_path / "seed"
    monkeypatch.setattr(warmup, "SEED", seed)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CUDA_CACHE_PATH", "original")
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert warmup.restore(tmp_path, tmp_path) == 'no_seed'
    seed.mkdir()
    (seed / "identity").write_text("b" * 64)
    monkeypatch.setattr(warmup, "identity", lambda model, world: "a" * 64)
    assert warmup.restore(tmp_path, tmp_path) == 'incompatible'
    assert os.environ["CUDA_CACHE_PATH"] == "original"
    assert "XDG_CACHE_HOME" not in os.environ
    assert not (tmp_path / ".cache").exists()


def test_incompatible_seed_builds_separate_runtime_cache_and_preserves_it(tmp_path, monkeypatch):
    seed = tmp_path / "seed"
    kernel = seed / "cache/cuda/kernel"
    kernel.parent.mkdir(parents=True)
    kernel.write_bytes(b"old")
    (seed / "identity").write_text("a" * 64)
    monkeypatch.setattr(warmup, "SEED", seed)
    monkeypatch.setenv("HOME", str(tmp_path))
    key = "b" * 64
    monkeypatch.setattr(warmup, "identity", lambda *_: key)
    target = tmp_path / ".cache/elesim-curobo" / ("runtime-" + key)
    for i in range(2):
        with monkeypatch.context() as worker:
            worker.setenv("CUDA_CACHE_PATH", "")
            worker.setenv("XDG_CACHE_HOME", "")
            assert warmup.restore(tmp_path, tmp_path) == "incompatible"
            assert os.environ["CUDA_CACHE_PATH"] == str(target / "cuda")
            assert os.environ["XDG_CACHE_HOME"] == str(target / "xdg")
            local = target / "cuda/kernel"
            if i == 0:
                assert not local.exists()
                local.write_bytes(b"runtime compiled")
            assert local.read_bytes() == b"runtime compiled"
    assert kernel.read_bytes() == b"old"


def test_cache_permission_failure_cannot_partially_switch_environment(tmp_path, monkeypatch, capsys):
    seed = tmp_path / "seed"
    seed.mkdir()
    key = "b" * 64
    (seed / "identity").write_text(key)
    monkeypatch.setattr(warmup, "SEED", seed)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CUDA_CACHE_PATH", "original")
    monkeypatch.setenv("XDG_CACHE_HOME", "existing")
    monkeypatch.setattr(warmup, "identity", lambda *_: key)
    target = tmp_path / ".cache/elesim-curobo" / key
    target.mkdir(parents=True)
    probe = warmup.tempfile.NamedTemporaryFile
    def denied(*, dir):
        if dir == target / "xdg":
            raise PermissionError("read only Warp cache")
        return probe(dir=dir)
    monkeypatch.setattr(warmup.tempfile, "NamedTemporaryFile", denied)
    assert warmup.restore(tmp_path, tmp_path) == "unavailable"
    assert "read only Warp cache" in capsys.readouterr().out
    assert os.environ["CUDA_CACHE_PATH"] == "original"
    assert os.environ["XDG_CACHE_HOME"] == "existing"


def test_concurrent_cache_publish_preserves_first_copy(tmp_path, monkeypatch):
    seed = tmp_path / "seed"
    kernel = seed / "cache/cuda/kernel"
    kernel.parent.mkdir(parents=True)
    kernel.write_bytes(b"seed")
    key = "c" * 64
    (seed / "identity").write_text(key)
    monkeypatch.setattr(warmup, "SEED", seed)
    monkeypatch.setattr(warmup, "identity", lambda *_: key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CUDA_CACHE_PATH", "original")
    monkeypatch.setenv("XDG_CACHE_HOME", "original")
    target = tmp_path / ".cache/elesim-curobo" / key
    rename = warmup.Path.rename
    def publish_first(path, dest):
        (target / "cuda").mkdir(parents=True)
        (target / "cuda/kernel").write_bytes(b"first")
        return rename(path, dest)
    monkeypatch.setattr(warmup.Path, "rename", publish_first)
    assert warmup.restore(tmp_path, tmp_path) == "reused"
    assert (target / "cuda/kernel").read_bytes() == b"first"
    assert kernel.read_bytes() == b"seed"
