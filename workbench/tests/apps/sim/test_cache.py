from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import elesim_sim.cache as cache
from elesim_sim.floor_numba import install_seed


def test_quadrants_seed_is_added_only_to_an_uninitialized_cache(tmp_path):
    source = tmp_path / "seed"
    target = tmp_path / "cache"
    (source / "qdcache").mkdir(parents=True)
    target.mkdir()
    (source / "qdcache/index").write_bytes(b"initial index")
    (source / "qdcache/artifact").write_bytes(b"compiled kernel")

    assert cache._install_quadrants_seed(source, target)
    installed = target / "quadrants/qdcache"
    assert (installed / "artifact").read_bytes() == b"compiled kernel"
    (installed / "index").write_bytes(b"updated by Quadrants")

    assert not cache._install_quadrants_seed(source, target)
    assert (installed / "index").read_bytes() == b"updated by Quadrants"
    assert (source / "qdcache/index").read_bytes() == b"initial index"


@pytest.mark.parametrize("existing", ["quadrants", "cuda", "genesis/gsd", None])
def test_physics_seeds_are_independent_and_preserve_existing_trees(tmp_path, monkeypatch, existing):
    monkeypatch.delenv("CUDA_CACHE_PATH", raising=False)
    source, root = tmp_path / "seed", tmp_path / "cache"
    files = {
        "quadrants": ("quadrants/qdcache/index", "qdcache/index"),
        "cuda": ("cuda/ab/cd/kernel", "ab/cd/kernel"),
        "genesis/gsd": ("gsd/mesh.gsd", "mesh.gsd"),
    }
    for relative, _ in files.values():
        (source / relative).parent.mkdir(parents=True)
        (source / relative).write_bytes(b"seed")
    if existing:
        (root / existing).mkdir(parents=True)
        (root / existing / "original").write_bytes(b"keep")
    cache._install_physics_seeds(source, root)
    assert os.environ["CUDA_CACHE_PATH"] == str(root / "cuda")
    for tree, (relative, leaf) in files.items():
        if tree == existing:
            assert (root / tree / "original").read_bytes() == b"keep"
            assert not (root / tree / leaf).exists()
        else:
            installed = root / tree / leaf
            assert installed.read_bytes() == b"seed"
            installed.write_bytes(b"updated")
            assert (source / relative).read_bytes() == b"seed"
    monkeypatch.delenv("CUDA_CACHE_PATH")
    cache._install_physics_seeds(source, root)
    assert os.environ["CUDA_CACHE_PATH"] == str(root / "cuda")
    for tree, (_, leaf) in files.items():
        if tree != existing:
            assert (root / tree / leaf).read_bytes() == b"updated"


def test_physics_seeds_respect_cuda_override_and_reject_symlinks(tmp_path, monkeypatch):
    source, root = tmp_path / "seed", tmp_path / "cache"
    (source / "cuda").mkdir(parents=True)
    (source / "cuda/kernel").write_bytes(b"cuda")
    (source / "gsd").mkdir()
    (source / "gsd/mesh.gsd").symlink_to(source / "cuda/kernel")
    monkeypatch.setenv("CUDA_CACHE_PATH", str(tmp_path / "custom"))
    cache._install_physics_seeds(source, root)
    assert os.environ["CUDA_CACHE_PATH"] == str(tmp_path / "custom")
    assert not (root / "cuda").exists()
    assert not (root / "genesis/gsd").exists()
    (source / "gsd/mesh.gsd").unlink()
    (source / "gsd/mesh.gsd").write_bytes(b"mesh")
    root.mkdir(exist_ok=True)
    (root / "genesis").symlink_to(tmp_path, target_is_directory=True)
    cache._install_physics_seeds(source, root)
    assert not (tmp_path / "gsd").exists()


def test_legacy_quadrants_seed_does_not_require_cuda_or_gsd(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_CACHE_PATH", raising=False)
    source, root = tmp_path / "seed", tmp_path / "cache"
    (source / "qdcache").mkdir(parents=True)
    (source / "qdcache/index").write_bytes(b"legacy")
    cache._install_physics_seeds(source, root)
    assert (root / "quadrants/qdcache/index").read_bytes() == b"legacy"
    assert "CUDA_CACHE_PATH" not in os.environ


def test_floor_numba_seed_copies_missing_pairs_without_replacing_existing_cache(tmp_path):
    source = tmp_path / "seed"
    target = tmp_path / "cache"
    bucket = Path("utils_123abcd")
    (source / bucket).mkdir(parents=True)
    (target / bucket).mkdir(parents=True)
    stems = tuple(f"geom.{name}-42.py310" for name in (
        "_np_z_up_to_R", "_np_transform_by_quat", "_np_quat_mul",
    ))
    for stem in stems:
        for suffix in (".nbi", ".1.nbc"):
            (source / bucket / (stem + suffix)).write_bytes(b"seed")
    preserved = target / bucket / (stems[0] + ".nbi")
    preserved.write_bytes(b"existing")

    assert install_seed(source, target) == 2
    assert preserved.read_bytes() == b"existing"
    assert not (target / bucket / (stems[0] + ".1.nbc")).exists()
    assert all(
        (target / bucket / (stem + suffix)).read_bytes() == b"seed"
        for stem in stems[1:] for suffix in (".nbi", ".1.nbc")
    )
    assert install_seed(source, target) == 0


@pytest.mark.parametrize("solver", [False, True])
def test_numba_seed_keeps_each_index_with_its_own_binaries(tmp_path, solver):
    source = tmp_path / "seed"
    empty = tmp_path / "empty"
    existing = tmp_path / "existing"
    bucket = Path("utils_123abcd")
    (source / bucket).mkdir(parents=True)
    (existing / bucket).mkdir(parents=True)
    specs = {
        "_np_z_up_to_R": (".nbi", ".1.nbc", ".2.nbc"),
        "_np_quat_to_R": (".nbi", ".1.nbc"),
        "_np_transform_by_quat": (".nbi", ".1.nbc"),
        "_np_quat_mul": (".nbi", ".1.nbc"),
    }
    if solver:
        specs["_np_quat_to_xyz"] = (".nbi", ".1.nbc")
        for name in ("_np_quat_to_R", "_np_transform_by_quat"):
            specs[name] += (".2.nbc",)
    for name, suffixes in specs.items():
        for suffix in suffixes:
            (source / bucket / f"geom.{name}-42.py310{suffix}").write_bytes(b"seed")
    light_stem = "geom._np_z_up_to_R-42.py310"
    (existing / bucket / f"{light_stem}.nbi").write_bytes(b"existing index")
    (existing / bucket / f"{light_stem}.1.nbc").write_bytes(b"existing binary")

    assert install_seed(source, empty) == (8 if solver else 5)
    assert {p.name for p in (empty / bucket).iterdir()} == {
        p.name for p in (source / bucket).iterdir()
    }
    assert install_seed(source, existing) == (6 if solver else 3)
    assert (existing / bucket / f"{light_stem}.nbi").read_bytes() == b"existing index"
    assert (existing / bucket / f"{light_stem}.1.nbc").read_bytes() == b"existing binary"
    assert not (existing / bucket / f"{light_stem}.2.nbc").exists()
    assert install_seed(source, existing) == 0
    if solver:
        (source / bucket / "geom._np_transform_by_quat-42.py310.2.nbc").unlink()
        with pytest.raises(ValueError, match="incomplete Numba cache"):
            install_seed(source, tmp_path / "incomplete")
        assert not (tmp_path / "incomplete").exists()


def test_configure_numba_cache_falls_back_from_stale_mount(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A regular file at the requested XDG path models the unusable/root-owned
    # bind mount without requiring privileged ownership changes in the test.
    requested_root = tmp_path / "legacy-cache"
    requested_root.write_text("stale", encoding="utf-8")
    fallback_root = tmp_path / "private-cache"

    monkeypatch.setenv("XDG_CACHE_HOME", str(requested_root))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(requested_root / "numba"))
    monkeypatch.setattr(
        cache,
        "_new_private_cache_root",
        lambda _requested=None: fallback_root,
    )

    cache._configure_numba_cache_dir()

    assert Path(os.environ["XDG_CACHE_HOME"]) == fallback_root
    assert Path(os.environ["NUMBA_CACHE_DIR"]) == fallback_root / "numba"
    assert (fallback_root / "numba").is_dir()
    assert "using private cache" in capsys.readouterr().err


def test_private_fallback_is_stable_across_restarts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ELESIM_CACHE_NAMESPACE", str(tmp_path))
    first = cache._new_private_cache_root(tmp_path / "legacy")
    second = cache._new_private_cache_root(tmp_path / "legacy")
    try:
        assert first == second
        assert first.is_dir()
        assert first.stat().st_mode & 0o777 == 0o700
    finally:
        first.rmdir()


def test_cache_probe_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(PermissionError, match="symlink"):
        cache._prepare_cache_dir(link, private=True)


def test_cache_probe_rejects_symlink_ancestor(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(PermissionError, match="symlink ancestor"):
        cache._prepare_cache_dir(link / "numba", private=True)


@pytest.mark.parametrize("writable", [True, False])
def test_mppi_cache_is_private_bounded_and_optional(monkeypatch, tmp_path, writable) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("JAX_COMPILATION_CACHE_MAX_SIZE", raising=False)
    location = tmp_path / "elesim-mppi-xla"
    if not writable:
        location.write_text("unusable")
    values = {}
    config = SimpleNamespace(
        jax_enable_compilation_cache=True, jax_compilation_cache_dir=None,
        update=values.__setitem__,
    )
    assert cache.configure_mppi_compilation_cache(config) is writable
    if writable:
        assert location.stat().st_mode & 0o777 == 0o700
        assert values == {
            "jax_compilation_cache_dir": str(location),
            "jax_compilation_cache_max_size": 256 * 1024**2,
            "jax_persistent_cache_enable_xla_caches": "none",
        }
    else:
        assert values == {}


@pytest.mark.parametrize("state", ["new", "existing", "disabled", "custom", "symlink"])
def test_mppi_seed_only_initializes_new_default_cache(tmp_path, monkeypatch, state):
    source = tmp_path / "seed"
    source.mkdir()
    root = tmp_path / "endpoint"
    target = root / "elesim-mppi-xla"
    monkeypatch.setattr(cache, "_MPPI_SEED", source)
    monkeypatch.setenv("XDG_CACHE_HOME", str(root))
    for i in range(3):
        (source / f"jit_packed_optimize-{i}-cache").write_bytes(b"seed")
    if state == "symlink":
        (source / "bad").symlink_to(source / "jit_packed_optimize-0-cache")
    if state == "existing":
        target.mkdir(parents=True)
        (target / "jit_packed_optimize-0-cache").write_bytes(b"original")
    config = SimpleNamespace(
        jax_enable_compilation_cache=state != "disabled",
        jax_compilation_cache_dir="custom" if state == "custom" else None,
        update=lambda *args: None,
    )
    assert cache.configure_mppi_compilation_cache(config) is (state not in ("disabled", "custom"))
    if state == "new":
        assert len(list(target.iterdir())) == 3
        (target / "jit_packed_optimize-0-cache").write_bytes(b"updated")
        assert (source / "jit_packed_optimize-0-cache").read_bytes() == b"seed"
    elif state == "existing":
        assert len(list(target.iterdir())) == 1
        assert (target / "jit_packed_optimize-0-cache").read_bytes() == b"original"
    elif state == "symlink":
        assert not list(target.iterdir())
    else:
        assert not target.exists()


def test_mppi_release_warmup_uses_remote_solver_settings(monkeypatch):
    from dataclasses import replace
    from elesim_sim.config import load_app_config
    from elesim_sim.quadrants_warmup import _warm_mppi
    from elesim_sim.robot.go2 import pympc_solver

    bundle = load_app_config(str(Path(__file__).resolve().parents[4] / "payload/config/sim/config.yaml"),
                             mode="remote")
    cfg = bundle.go2_locomotion_config
    calls = []
    monkeypatch.setattr(pympc_solver, "PyMpcForceSolver", lambda **kw: calls.append(kw))
    assert _warm_mppi(bundle) is True
    assert calls == [dict(backend="jax_mppi", friction=cfg.mpc_optimization_friction,
                          max_normal_force_n=cfg.mpc_fz_max_n, gpu_samples=cfg.mpc_gpu_samples,
                          gpu_iterations=cfg.mpc_gpu_iterations, gpu_seed=cfg.mpc_gpu_seed)]
    for override in (dict(mirror_from_host=True), dict(mode="convex_mpc"), dict(mpc_solver_backend="acados")):
        assert _warm_mppi(replace(bundle, go2_locomotion_config=replace(cfg, **override))) is False, override
    for override in (dict(use_go2=False), dict(use_gpu=False)):
        assert _warm_mppi(replace(bundle, sim_config=replace(bundle.sim_config, **override))) is False, override
    assert len(calls) == 1


@pytest.mark.parametrize("visible,first", [(None, "0"), ("2,0", "2"), ("GPU-abc,GPU-def", "GPU-abc")])
def test_single_gpu_jax_warmup_preserves_operator_selection(monkeypatch, visible, first):
    from elesim_sim import quadrants_warmup

    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    calls = []
    monkeypatch.setattr(quadrants_warmup.subprocess, "run", lambda *a, **kw: calls.append((a, kw)))
    quadrants_warmup._warm_single_device("remote.yaml")
    ((command,), options), = calls
    assert command[-3:] == ["remote.yaml", "--jax-only", "--single-device"]
    assert options["env"]["CUDA_VISIBLE_DEVICES"] == first
    assert os.getenv("CUDA_VISIBLE_DEVICES") == visible
    assert options["check"]


@pytest.mark.parametrize("devices,expected", [(1, "1"), (3, "2")])
def test_mppi_seed_reports_only_completed_topologies(tmp_path, monkeypatch, devices, expected):
    from elesim_sim import quadrants_warmup as warmup

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("ELESIM_VERIFY_MPPI_SEED", "1")
    calls = []
    monkeypatch.setattr(warmup, "_warm_single_device", calls.append)
    warmup._warm_mppi_topologies("remote.yaml", devices)
    assert calls == (["remote.yaml"] if devices > 1 else [])
    assert (tmp_path / ".mppi-expected").read_text() == expected


def test_failed_single_device_warmup_does_not_issue_receipt(tmp_path, monkeypatch):
    from elesim_sim import quadrants_warmup as warmup

    def fail(path):
        raise RuntimeError("warmup failed")

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("ELESIM_VERIFY_MPPI_SEED", "1")
    monkeypatch.setattr(warmup, "_warm_single_device", fail)
    with pytest.raises(RuntimeError, match="warmup failed"):
        warmup._warm_mppi_topologies("remote.yaml", 3)
    assert not (tmp_path / ".mppi-expected").exists()


def test_extended_numba_buckets_preserve_existing_indexes_and_ignore_unknown(tmp_path):
    seed, target = tmp_path / "src", tmp_path / "numba"
    geom, render = "utils_" + "1" * 40, "pyrender_" + "a" * 40
    for name in (geom, render, "other"):
        (seed / name).mkdir(parents=True)
        (seed / name / "overload.nbc").write_bytes(b"compiled")
        (seed / name / "index.nbi").write_bytes(b"new")
    (target / geom).mkdir(parents=True)
    (target / geom / "index.nbi").write_bytes(b"old")
    cache._install_numba_buckets(seed, target)
    assert (target / geom / "index.nbi").read_bytes() == b"old"
    assert not (target / geom / "overload.nbc").exists()
    assert not (target / "other").exists()
    assert (target / render / "overload.nbc").read_bytes() == b"compiled"
    assert not (target / render / "index.nbi").samefile(seed / render / "index.nbi")


def test_extended_numba_symlink_is_not_copied(tmp_path):
    seed = tmp_path / "src"
    render = seed / ("pyrender_" + "b" * 40)
    render.mkdir(parents=True)
    (render / "bad.nbc").symlink_to(tmp_path / "untrusted")
    with pytest.raises(ValueError, match="invalid seed tree"):
        cache._install_numba_buckets(seed, tmp_path / "numba")
    assert not (tmp_path / "numba" / render.name).exists()
