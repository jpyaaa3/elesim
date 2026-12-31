"""Deterministic actor and controller replay on synthetic delivered observations."""
import importlib.util
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_gen2_actor as gen2
from workbench.research.experiments import go2_gen2_steer_window as gate
from workbench.research.experiments.go2_robust_control import RobustControl, yaw_basis
from workbench.tests.research.experiments.test_go2_robust_control import sample


def _spec(tmp_path, steer=.1):
    weights = np.zeros(gen2.SHAPE)
    weights[:, 0] = np.arctanh([.02, steer, .06, .05, .1, .1, .1])
    path = tmp_path/"actor.npz"
    pin = gen2.save(path, weights, np.zeros_like(weights), updates=9)
    return dict(mode="gen2", path=str(path), sha256=pin)


def _replay(spec, *, factory=None, release=15, sign=1, catch_up=False, unloaded=False):
    s = sample()
    s.world_velocity[0, 0] = .4
    if unloaded:
        s.loads[0, 1:] = 0.
    control = RobustControl(spec, s.feet[0].copy())
    if factory:
        control.actor = factory(gen2.Actor)(spec)
    for k in range(47):
        s.rpy[0, 2] = sign*.008*k if catch_up and k >= 12 else 0.
        s.rot = Rotation.from_euler("xyz", s.rpy).inv()
        u = [.8, 0., sign*.8] if k < release else [0., 0., 0.]
        phase = ("walk" if k < release else "decel" if k < release+24 else
                 "place_FL" if k < release+26 else "hold")
        control.actor.observe(k, k, np.zeros(12), np.zeros(12))
        control.target(k, s, u, np.zeros(12), k >= release+24, phase)
    return control.export()


@pytest.mark.parametrize("sign", [1, -1])
def test_only_steering_changes_and_prior_options_are_preserved(tmp_path, sign):
    spec = _spec(tmp_path)
    old = _replay(spec, sign=sign)
    masked = _replay(spec, factory=gate.diagnostic_actor, sign=sign)
    again = _replay(spec, sign=sign)
    assert "steer_window" not in old and set(old) == set(again)
    for key in old:
        np.testing.assert_array_equal(old[key], again[key])
        if key not in ("robust_policy_raw", "robust_targets"):
            np.testing.assert_array_equal(old[key], masked[key])
    trace = masked["steer_window"]
    assert trace.shape == (47, 5)
    np.testing.assert_array_equal(trace[:, 0], np.arange(47))
    np.testing.assert_array_equal(trace[::2, 2], old["rl_index"][:, 1])
    np.testing.assert_array_equal(trace[1::2, 2], -1.)
    assert not trace[1::2, 3:].any()
    changed = np.flatnonzero(trace[:, 3] != trace[:, 4])
    np.testing.assert_array_equal(changed, [10, 12, 14])
    np.testing.assert_allclose(trace[changed, 1], sign*.008*changed)
    np.testing.assert_allclose(trace[changed, 3], .1)
    assert not trace[changed, 4].any()
    expected = np.zeros((47, 12))
    expected[10:16] = sign*.55*.1*yaw_basis(sample())
    np.testing.assert_allclose(old["robust_policy_raw"]-masked["robust_policy_raw"],
                               expected, atol=1.e-14, rtol=0.)
    # Nonzero translation survives. A release on odd tick 15 holds tick 14.
    assert masked["robust_policy_raw"][10].any()
    np.testing.assert_array_equal(masked["robust_targets"][14, 2:26],
                                  masked["robust_targets"][15, 2:26])
    assert trace[15, 1] == 0.
    assert np.max(np.abs(np.diff(masked["robust_targets"][:, 14:26], axis=0))) <= .010000001


def test_recheck_existing_option_each_decision_and_ignore_future_release(tmp_path):
    spec = _spec(tmp_path)
    early = _replay(spec, factory=gate.diagnostic_actor, catch_up=True)
    late = _replay(spec, factory=gate.diagnostic_actor, release=20, catch_up=True)
    for key in ("steer_window", "robust_targets", "robust_policy_raw"):
        np.testing.assert_array_equal(early[key][:15], late[key][:15])
    trace = early["steer_window"]
    assert trace[10, 2] == trace[12, 2] >= 0.
    assert trace[10, 4] == 0. and trace[12, 4] == pytest.approx(.1)
    assert trace[12, 1] == pytest.approx(0.)


@pytest.mark.parametrize("steer,unloaded", [(-.1, False), (.1, True), (0., False)])
def test_no_active_opposing_gain_preserves_every_motor_target(tmp_path, steer, unloaded):
    spec = _spec(tmp_path, steer)
    old = _replay(spec, unloaded=unloaded)
    new = _replay(spec, factory=gate.diagnostic_actor, unloaded=unloaded)
    for key in old:
        np.testing.assert_array_equal(old[key], new[key])
    np.testing.assert_array_equal(new["steer_window"][:, 3], new["steer_window"][:, 4])


@pytest.mark.parametrize("tick,cmd,yaw,gain", [
    (True, [0, 0, 1], 0., .1), (0, [0, 0], 0., .1), (0, [0., np.nan, .8], 0., .1),
    (0, ["0", "0", ".8"], 0., .1), (0, [0., 0., .8], False, .1),
    (0, [0., 0., .8], np.inf, .1), (0, [0., 0., .8], 0., 1.1),
    (0, [0., 0., .8], 0., np.nan),
])
def test_invalid_data_does_not_advance_clock(tick, cmd, yaw, gain):
    window = gate.YawWindow()
    with pytest.raises(ValueError):
        window.observe(tick, cmd, yaw, gain)
    assert not window.observe(0, [0., 0., .8], np.float32(0.), .1)
    assert window.observe(1, [0., 0., .8], 0.) is None
    for stale in (0, 1, 2):
        with pytest.raises(ValueError, match="decision"):
            window.suppress(stale, .1)


def test_isolated_import_deterministic_only_and_reset(tmp_path):
    spec = importlib.util.spec_from_file_location("go2_gen2_steer_window", gate.__file__)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    wrapped = worker.diagnostic_actor(gen2.Actor)
    source = _spec(tmp_path)
    with pytest.raises(ValueError, match="deterministic"):
        wrapped(dict(source, sigma=.1, noise=3))
    with pytest.raises(ValueError, match="Gen2"):
        worker.diagnostic_actor(gen2.base.Actor)
    a = wrapped(source)
    a.observe(0, 0, np.zeros(12), np.zeros(12))
    a.step(0, sample(), [.8, 0., .8], "walk", None)
    assert a.export()["steer_window"].shape == (1, 5)
    a.reset()
    assert a.export()["steer_window"].shape == (0, 5)
    assert math.isclose(a._window.error, 0.)
