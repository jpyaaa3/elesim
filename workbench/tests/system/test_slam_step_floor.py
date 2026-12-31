"""Check floor scan isolation, nominal timing and measured completion."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.tests.system.measure_slam_step import _inspection_schedule
from workbench.tests.system.slam_step_floor import FloorScan, require_profile, summarize


HOME = np.array([-.12, 0., -np.deg2rad(34.), np.deg2rad(34.)])


def _body(step):
    return dict(sim_step_count=step, sim_time_s=.01*step, go2_base_pos=[0., 0., .32],
                go2_base_rpy=[0.]*3)


def test_floor_guard():
    options = dict(control="floor", fixed=True, steps=1200, lidar_hz=9., rgb_only=False,
                   inspection_room=False, painted=False)
    args = SimpleNamespace(**options)
    assert _inspection_schedule(args)
    for field, bad in dict(fixed=False, rgb_only=True, steps=1199, lidar_hz=10.,
                           painted=True, inspection_room=True).items():
        with pytest.raises(ValueError):
            _inspection_schedule(SimpleNamespace(**{**options, field: bad}))
    cfg = SimpleNamespace(cpu_physics=True, use_hardware=False, use_go2=True,
                          arm_control_mode="position", arm_motor_profile="normal", sim_camera_depth=True)
    bundle = SimpleNamespace(go2_locomotion_config=SimpleNamespace(mirror_from_host=False),
                             sim_param=SimpleNamespace(dt=.01))
    require_profile(args, bundle, cfg)
    for field in ("sim_camera_depth", "use_hardware"):
        broken = SimpleNamespace(**{**vars(cfg), field: not getattr(cfg, field)})
        with pytest.raises(ValueError):
            require_profile(args, bundle, broken)


def test_floor_refuses_unsettled_or_moving_start():
    phase = SimpleNamespace(value=-1)
    with pytest.raises(ValueError):
        FloorScan(phase, np.zeros(4))
    scan = FloorScan(phase, HOME)
    scan.sample(_body(2), np.zeros(4))
    phase.value = 4
    with pytest.raises(RuntimeError):
        scan.sample(_body(5), HOME)
    with pytest.raises(ValueError):
        scan.sample(dict(_body(6), go2_base_pos=[.2, 0., .32]), HOME)


def test_floor_sweep_is_rate_limited_and_requires_measured_tilt():
    phase = SimpleNamespace(value=-1)
    scan = FloorScan(phase, HOME)
    initial, _ = scan.sample(_body(0), HOME)
    np.testing.assert_array_equal(initial, HOME)
    assert scan.ready
    phase.value = 1
    q = HOME
    received, commands = [], []
    for step in range(1, 1201):
        q, feedback = scan.sample(_body(step), q)
        received.append(dict(q=q.tolist(), step=step, **feedback))
        commands.append(dict(q=q.tolist()))
    assert np.max(np.abs(np.diff([c['q'] for c in commands], axis=0))) < .0004
    result = summarize("on", received[::5], commands[::5])
    assert result["final_q"][2] == pytest.approx(-np.deg2rad(18.))
    with pytest.raises(AssertionError):
        summarize("on", [dict(s, q=HOME) for s in received], commands)
    with pytest.raises(AssertionError):
        summarize("off", received, commands)
    commands[-1]["go2_vel"] = [0., 0., 0.]
    with pytest.raises(AssertionError):
        summarize("on", received, commands)
