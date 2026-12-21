"""Cross-image reuse must never merge or overwrite executable caches."""

from pathlib import Path
import subprocess

import pytest

from elesim_setup import sim_quadrants_install as install


@pytest.fixture
def warmup(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    config = snapshot / "config/sim/config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("{}")
    data = snapshot / "data"
    data.mkdir()
    (data / "robot.urdf").write_text("robot")
    identity = ["1" * 64]
    calls = []

    def probe(args, **kwargs):
        if not identity:
            raise subprocess.CalledProcessError(1, args)
        return identity[0]

    def compile_scene(args, check):
        calls.append(args)
        stage = Path(next(x.removesuffix(":/seed:rw") for x in args if x.endswith(":/seed:rw")))
        (stage / "quadrants/qdcache").mkdir(parents=True)
        (stage / "quadrants/qdcache/k").write_text(str(len(calls)))
        if identity == ["3" * 64]:
            (stage / ".incomplete").touch()

    monkeypatch.setattr(subprocess, "check_output", probe)
    monkeypatch.setattr(subprocess, "run", compile_scene)

    def prepare(letter, gpu=True, environment=None):
        image = "sha256:" + letter * 64
        (tmp_path / "cache/sim-floor-numba" / image[7:]).mkdir(parents=True, exist_ok=True)
        install.prepare(tmp_path, snapshot, image, {"gpus": gpu, "environment": environment or {}})
        return install.seed_path(tmp_path, image, install.runtime_data_digest(snapshot))

    return prepare, identity, calls, snapshot


@pytest.mark.parametrize("expected,count,valid", [
    ("1", 1, True), ("2", 2, True), ("2", 1, False), ("1", 3, False),
    ("2", 0, False), ("bad", 2, False), (None, 3, True), (None, 6, True),
    (None, 1, False), (None, 2, False), ("legacy", 3, False),
])
def test_mppi_publication_checks_expected_executable_count(warmup, tmp_path, expected, count, valid):
    prepare, _, calls, _ = warmup
    prepare("a")
    script = calls[0][calls[0].index("-ec") + 1]
    assert "ELESIM_VERIFY_MPPI_SEED=1" in script
    # Run the actual cache publication branch against disposable directories.
    branch = script[script.index('if wait "$jax_pid"; then'):]
    cache = tmp_path / "cache-root"
    seed = tmp_path / "seed"
    seed.mkdir()
    if expected is not None:
        cache.mkdir()
        (cache / ".mppi-expected").write_text(expected)
    if count:
        folder = cache / "elesim-mppi-xla"
        folder.mkdir(parents=True)
        for i in range(count):
            (folder / f"jit_packed_optimize-{i}-cache").write_bytes(b"compiled")
    subprocess.check_call([
        "bash", "-ec", 'XDG_CACHE_HOME=$1; true & jax_pid=$!\n' + branch.replace("/seed/", '"$2"/'),
        "publish", str(cache), str(seed),
    ])
    assert (seed / "elesim-mppi-xla").exists() == valid
    assert (seed / ".incomplete").exists() != valid


def test_reuse_is_a_private_copy_and_preserves_existing_destination(warmup):
    prepare, _, calls, _ = warmup
    first = prepare("a")
    other = prepare("b")
    assert len(calls) == 1
    assert (other / "quadrants/qdcache/k").read_text() == "1"
    (other / "quadrants/qdcache/k").write_text("changed")
    assert (first / "quadrants/qdcache/k").read_text() == "1"
    (first / "quadrants/qdcache/k").write_text("original changed")
    assert (prepare("b") / "quadrants/qdcache/k").read_text() == "changed"
    assert (prepare("c") / "quadrants/qdcache/k").read_text() == "1"
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["model", "config", "hardware", "cpu", "no_probe", "partial"])
def test_changed_inputs_and_failed_warmup_recompile(warmup, change):
    prepare, identity, calls, snapshot = warmup
    if change == "partial":
        identity[0] = "3" * 64
    prepare("a")
    if change == "model":
        (snapshot / "data/robot.urdf").write_text("new robot")
    elif change == "config":
        (snapshot / "config/sim/config.yaml").write_text("new config")
    elif change == "hardware":
        identity[0] = "2" * 64
    elif change == "no_probe":
        identity.clear()
    prepare("b", gpu=change != "cpu")
    assert len(calls) == 2


@pytest.mark.parametrize("damage", ["bytes", "symlink", "receipt", "permissions"])
def test_invalid_source_is_neither_loaded_nor_repaired(warmup, damage):
    prepare, _, calls, _ = warmup
    first = prepare("a")
    entry = next(first.parent.glob(".reuse-*"))
    binary = entry / "seed/quadrants/qdcache/k"
    if damage == "bytes":
        binary.write_text("tampered")
    elif damage == "symlink":
        binary.unlink()
        binary.symlink_to(first / "quadrants/qdcache/k")
    elif damage == "permissions":
        entry.chmod(0o777)
    else:
        (entry / "sha256").write_text("bad")
    second = prepare("b")
    assert len(calls) == 2
    assert (second / "quadrants/qdcache/k").read_text() == "2"
    assert binary.read_text() == ("tampered" if damage == "bytes" else "1")
    if damage == "symlink":
        assert binary.readlink() == first / "quadrants/qdcache/k"
    elif damage == "permissions":
        assert entry.stat().st_mode & 0o777 == 0o777
    elif damage == "receipt":
        assert (entry / "sha256").read_text() == "bad"


def test_damaged_copy_is_discarded_before_publication(warmup, monkeypatch):
    prepare, _, calls, _ = warmup
    first = prepare("a")
    source = next(first.parent.glob(".reuse-*")) / "seed"
    copytree = install.shutil.copytree
    damaged = []

    def corrupt_copy(src, dst, *args, **kwargs):
        result = copytree(src, dst, *args, **kwargs)
        if src == source:
            damaged.append(dst)
            (dst / "quadrants/qdcache/k").write_text("broken copy")
        return result

    monkeypatch.setattr(install.shutil, "copytree", corrupt_copy)
    second = prepare("b")
    assert len(damaged) == 1, "expected restore from the verified reuse entry"
    assert len(calls) == 2, "damaged copy must trigger fresh compilation"
    assert (second / "quadrants/qdcache/k").read_text() == "2"
    assert not damaged[0].exists()


@pytest.mark.parametrize("variant", ["compatible", "changed", "corrupt", "no_probe", "unsafe"])
def test_numba_reuse_only_copies_complete_compatible_groups(tmp_path, monkeypatch, variant):
    images = ["sha256:" + ch * 64 for ch in "ab"]
    calls = []
    identity = ["e" * 64]

    def probe(command, **kwargs):
        assert "--volume" not in command
        if not identity:
            raise subprocess.CalledProcessError(1, command)
        return identity[0]

    def precompile(command, check):
        calls.append(command)
        root = Path(command[command.index("--volume") + 1].removesuffix(":/seed:rw")) / "utils_abc"
        root.mkdir()
        for name, count in (("quat_mul", 1), ("quat_to_R", 2), ("quat_to_xyz", 1),
                            ("transform_by_quat", 2), ("z_up_to_R", 2)):
            stem = root / f"geom._np_{name}-123.py310"
            Path(f"{stem}.nbi").write_bytes(b"index")
            for n in range(1, count + 1):
                Path(f"{stem}.{n}.nbc").write_bytes(bytes([len(calls)]))

    monkeypatch.setattr(subprocess, "check_output", probe)
    monkeypatch.setattr(subprocess, "run", precompile)
    install.prepare_numba(tmp_path, images[0])
    root = tmp_path / "cache/sim-floor-numba"
    entry = next(root.glob(".reuse-*"))
    if variant == "changed":
        identity[0] = "f" * 64
    elif variant == "corrupt":
        next((entry / "seed").rglob("*.nbc")).write_bytes(b"changed")
    elif variant == "unsafe":
        (entry / "sha256").unlink()
        (entry / "sha256").symlink_to(tmp_path / "missing")
    elif variant == "no_probe":
        identity.clear()
    install.prepare_numba(tmp_path, images[1])
    install.prepare_numba(tmp_path, images[1])
    assert len(calls) == (1 if variant == "compatible" else 2)
    first, second = [next((root / image[7:]).rglob("*.nbc")) for image in images]
    assert not first.samefile(second)
    assert first.read_bytes() == b"\x01"
    assert second.read_bytes() == bytes([len(calls)])


def test_numba_rejects_partial_output_before_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "a" * 64)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="Numba"):
        install.prepare_numba(tmp_path, "sha256:" + "b" * 64)
    assert not list((tmp_path / "cache/sim-floor-numba").iterdir())


def test_wslg_warmup_matches_sim_and_partitions_seed_by_adapter(warmup):
    prepare, _, calls, _ = warmup
    env = {"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA RTX A"}
    prepare("a", environment=env)
    prepare("b", environment=env)
    prepare("c", environment=dict(env, MESA_D3D12_DEFAULT_ADAPTER_NAME="NVIDIA RTX B"))
    prepare("d", gpu=False, environment=env)
    assert len(calls) == 3
    assert "/dev/dxg:/dev/dxg" in calls[0]
    assert "/usr/lib/wsl:/usr/lib/wsl:ro" in calls[0]
    assert "EGL_PLATFORM=surfaceless" in calls[0]
    assert "MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA RTX B" in calls[1]
    assert "/dev/dxg:/dev/dxg" not in calls[2]
