"""CPU rigid-body computation can coexist with a GPU-rendered camera scene."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from elesim_sim.config import load_app_config
from elesim_sim.config.schema import gpu_physics, static_physics_arrays
from elesim_sim.config.yaml_schema import (
    ConfigValidationError, build_bundle_from_yaml, bundle_to_yaml_data,
)


CONFIG = Path(__file__).resolve().parents[4] / "payload/config/sim/config.yaml"


def _bundle(**runtime):
    return build_bundle_from_yaml({"simulation": {"runtime": runtime}}, config_dir=".")


@pytest.mark.parametrize("profile,gpu,viewer", [
    ("pc", True, True), ("remote", True, False), ("jetson", False, False)])
def test_shipped_profiles_preserve_defaults(profile, gpu, viewer):
    cfg = load_app_config(str(CONFIG), mode=profile).sim_config
    assert cfg.cpu_physics is False and cfg.use_gpu is gpu
    assert cfg.enable_viewer is viewer and gpu_physics(cfg) is gpu
    assert not static_physics_arrays(cfg)


def test_legacy_yaml_and_opt_in_round_trip_without_changing_control():
    old, new = _bundle(), _bundle(cpu_physics=True)
    assert old.sim_config.cpu_physics is False
    assert new == replace(old, sim_config=replace(old.sim_config, cpu_physics=True))
    assert bundle_to_yaml_data(new, baseline=old) == {"simulation": {"runtime": {"cpu_physics": True}}}


@pytest.mark.parametrize("value", [None, "false", "cpu", 0, 1, 1.0])
def test_cpu_physics_requires_a_boolean(value):
    with pytest.raises(ConfigValidationError, match="cpu_physics"):
        _bundle(cpu_physics=value)


@pytest.mark.parametrize("use_gpu,cpu_physics", [(True, True), (True, False), (False, True), (False, False)])
def test_only_gpu_physics_can_request_static_arrays(use_gpu, cpu_physics):
    cfg = _bundle(use_gpu=use_gpu, cpu_physics=cpu_physics, genesis_performance_mode=True).sim_config
    assert cfg.use_gpu is use_gpu
    assert gpu_physics(cfg) is (use_gpu and not cpu_physics)
    assert static_physics_arrays(cfg) is gpu_physics(cfg)
    assert not static_physics_arrays(cfg, force_cpu=True)
    assert not static_physics_arrays(replace(cfg, genesis_performance_mode=False))


@pytest.mark.parametrize("force_cpu", [False, True])
def test_runtime_selects_cpu_without_overriding_async_camera_policy(monkeypatch, force_cpu):
    pytest.importorskip("genesis")
    from elesim_sim import runtime

    class Captured(Exception):
        pass

    bundle = load_app_config(str(CONFIG), mode="remote")
    requested = replace(bundle.sim_config, cpu_physics=True, genesis_performance_mode=True)
    cfg = runtime._select_compute_backend(requested, force_cpu=force_cpu)
    app = SimpleNamespace(cfg=cfg, spawn=bundle.spawn_config, params=bundle.sim_param,
                          urdf_export_cfg=bundle.urdf_export_config,
                          mock_object_catalog=SimpleNamespace(assets=lambda: ()))
    prep = runtime.RuntimePrep(app)
    path = str(Path(cfg.build_dir) / "robot.physics.urdf")
    spec = prep.camera_render_spec(path)
    assert spec.use_gpu is (not force_cpu)
    assert requested.use_gpu and requested.cpu_physics
    assert spec.gpu_convert == requested.camera_gpu_convert
    assert spec.dt == bundle.sim_param.dt and spec.substeps == bundle.sim_param.substeps
    init = Mock(side_effect=Captured)
    monkeypatch.setattr(runtime.gs, "init", init)
    monkeypatch.setattr(runtime, "_ensure_genesis_cache_dir", lambda: None)
    monkeypatch.setattr("elesim_sim.coacd_seed.seed_collision_cache", lambda _: 0)
    with pytest.raises(Captured):
        prep.init_genesis(path, attach_scene_cameras=False)
    init.assert_called_once_with(backend=runtime.gs.cpu, logging_level="warning", performance_mode=False)


@pytest.mark.parametrize("value", [None, -2, True, 1.5, "1"])
def test_cpu_index_is_explicit(value):
    with pytest.raises(ConfigValidationError, match="physics_core"):
        _bundle(physics_core=value)


def test_affinity_scope_and_restore_on_error(monkeypatch):
    from elesim_sim.simulation import physics_cpu
    system = Mock()
    system.sched_getaffinity.return_value = {1, 6}
    monkeypatch.setattr(physics_cpu, "os", system)
    with physics_cpu.physics_affinity(_bundle().sim_config.physics_core):
        pass
    system.sched_getaffinity.assert_not_called()
    with pytest.raises(RuntimeError, match="outside"):
        with physics_cpu.physics_affinity(3):
            pytest.fail("unavailable CPU was accepted")
    system.sched_setaffinity.assert_not_called()
    with pytest.raises(InterruptedError):
        with physics_cpu.physics_affinity(_bundle(physics_core=6).sim_config.physics_core):
            system.sched_setaffinity.assert_called_once_with(0, {6})
            raise InterruptedError
    system.sched_setaffinity.assert_called_with(0, {1, 6})


def test_cpu_feedback_shares_a_single_tick_and_owns_every_field():
    import numpy as np
    from elesim_sim.simulation.genesis.control_state import EntityFeedback

    robot = SimpleNamespace(n_links=2, n_dofs=4, get_link=lambda name: SimpleNamespace(idx_local=1))
    users = {"pos": (2, 3), "quat": (2, 4), "vel": (2, 3), "ang": (2, 3), "position": (4,)}
    for index, (name, shape) in enumerate(users.items()):
        getter = "get_dofs_position" if name == "position" else "get_links_" + name
        setattr(robot, getter, Mock(return_value=np.full(shape, float(index))))
    sample = EntityFeedback.read_cpu(robot)
    for index, (name, shape) in enumerate(users.items()):
        getter = getattr(robot, "get_dofs_position" if name == "position" else "get_links_" + name)
        getter.assert_called_once_with()
        getter.return_value.fill(42.)
        value = getattr(sample, name)
        np.testing.assert_array_equal(value, np.full(shape, index))
        assert not value.flags.writeable
    assert [v[0] for v in sample.base_fields(robot)] == [0., 1., 2., 3.]
    with pytest.raises(ValueError, match="different entities"):
        sample.base_fields(object())
    assert EntityFeedback.read_cpu(robot).position[0] == 42.
    robot.get_links_vel.return_value = np.zeros((1, 2, 3))
    with pytest.raises(ValueError, match="shape"):
        EntityFeedback.read_cpu(robot)


def test_worker_placement_requires_an_explicit_core_and_round_trips():
    assert not _bundle().sim_config.physics_isolate_workers
    for invalid in (None, 1, "true"):
        with pytest.raises(ConfigValidationError, match="physics_isolate_workers"):
            _bundle(physics_core=3, physics_isolate_workers=invalid)
    with pytest.raises(ConfigValidationError, match="physics_core"):
        _bundle(physics_isolate_workers=True)
    runtime = dict(physics_core=3, physics_isolate_workers=True)
    cfg = _bundle(**runtime)
    assert bundle_to_yaml_data(cfg, baseline=_bundle()) == {"simulation": {"runtime": runtime}}


def test_worker_placement_rejects_unavailable_core_or_no_workers(monkeypatch):
    from elesim_sim.simulation import physics_cpu
    system = Mock()
    system.sched_getaffinity.return_value = {6}
    monkeypatch.setattr(physics_cpu, "os", system)
    for core, message in ((4, "outside"), (6, "two allowed")):
        with pytest.raises(RuntimeError, match=message):
            with physics_cpu.worker_affinity(core, isolate_workers=True):
                pytest.fail("invalid placement started workers")
    system.sched_setaffinity.assert_not_called()


def test_real_worker_inheritance_and_restoration_during_failed_scene_edit(monkeypatch):
    import os
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from elesim_sim.simulation import physics_cpu, runtime_scene_edit

    if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2:
        pytest.skip("requires two logical CPUs with Linux affinity")
    original = os.sched_getaffinity(0)
    core = min(original)
    workers = original - {core}

    def child_mask():
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(os.sched_getaffinity, 0).result(timeout=3.)

    def fail(_):
        assert child_mask() == workers
        raise RuntimeError("scene preparation failed")

    monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace(use_ndarray=True))
    monkeypatch.setattr(runtime_scene_edit, "import_root", fail)
    cfg = _bundle(physics_core=core, physics_isolate_workers=True).sim_config
    runtime = SimpleNamespace(app=SimpleNamespace(cfg=cfg, sim_scene=object(), operator_mailbox=None))
    with physics_cpu.worker_affinity(core, isolate_workers=True):
        assert child_mask() == workers
        with physics_cpu.worker_affinity(core, isolate_workers=True):
            with physics_cpu.physics_affinity(core):
                assert os.sched_getaffinity(0) == {core}
                with pytest.raises(RuntimeError, match="scene preparation failed"):
                    runtime_scene_edit.apply_scene_command(runtime, object())
                assert os.sched_getaffinity(0) == {core}
        assert os.sched_getaffinity(0) == workers
    assert os.sched_getaffinity(0) == original


def test_distributed_startup_restores_affinity_on_worker_failure(monkeypatch):
    import sys
    from elesim_sim import config, main
    from elesim_sim.simulation import physics_cpu

    system = Mock()
    system.sched_getaffinity.return_value = {1, 2, 4}
    monkeypatch.setattr(physics_cpu, "os", system)
    monkeypatch.setattr(sys, "argv", ["sim", "--mode", "remote", "--no-viewer"])
    bundle = _bundle(physics_core=2, physics_isolate_workers=True)
    monkeypatch.setattr(config, "load_app_config", lambda *a, **kw: bundle)

    def startup(args, sim_args, selected, started):
        assert selected is bundle and args.mode == "remote" and sim_args == ["--no-viewer"]
        system.sched_setaffinity.assert_called_once_with(0, {1, 4})
        raise RuntimeError("media startup failed")

    monkeypatch.setattr(main, "_run_configured", startup)
    with pytest.raises(RuntimeError, match="media startup failed"):
        main._run()
    system.sched_setaffinity.assert_called_with(0, {1, 2, 4})


@pytest.mark.parametrize("feedback_due", [False, True])
@pytest.mark.parametrize("isolated,dt,factor,remaining,expected_sleep", [
    (False, .01, 1., .004, .004),
    (True, .02, 1., .004, .004),
    (True, .01, 2., .004, .004),
    (True, .01, 1., .004, .0038),
    (True, .01, 1., .0001, 0.),
    (True, .01, 1., -.001, 0.),
])
def test_cpu_pacing_preserves_absolute_deadline(monkeypatch, isolated, dt, factor,
                                                remaining, expected_sleep, feedback_due):
    from elesim_sim import runtime
    scene = runtime.SimScene(scene=object(), sim_step_count=1, _sim_wall_start_s=1.,
                             _isolated_cpu_pacing=isolated)
    deadline = 1. + dt / factor
    now = deadline - remaining
    sleeps = []

    def clock():
        nonlocal now
        value = now
        now += .00001
        return value

    def sleep(seconds):
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    monkeypatch.setattr(runtime, "time", SimpleNamespace(perf_counter=clock, sleep=sleep))
    scene.throttle_realtime(dt, realtime_factor=factor, feedback_due=feedback_due)
    if feedback_due and isolated and dt == .01 and factor == 1.:
        expected_sleep = max(remaining - .0007, 0.)
    assert sleeps == (pytest.approx([expected_sleep]) if expected_sleep else [])
    assert now >= deadline


@pytest.mark.parametrize("cpu,core,separate,expected", [
    (True, 0, True, True),
    (False, 0, True, False),
    (True, -1, False, False),
    (True, 0, False, False),
])
def test_app_enables_short_spin_only_on_isolated_cpu(cpu, core, separate, expected):
    from elesim_sim.runtime import GenesisApp, SimConfig

    app = GenesisApp(cfg=SimConfig(cpu_physics=cpu, physics_core=core,
                                  physics_isolate_workers=separate))
    assert app.sim_scene.uses_isolated_pacing(.01, 1.) is expected
    assert not app.sim_scene.uses_isolated_pacing(.02, 1.)
    assert not app.sim_scene.uses_isolated_pacing(.01, .5)
