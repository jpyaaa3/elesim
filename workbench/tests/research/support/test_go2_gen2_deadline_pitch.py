"""Bounded braking must be inactive outside the public forward turn stop."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support.go2_gen2_deadline_pitch import PitchBrake, score


def sensed():
    rot = SimpleNamespace(inv=lambda: SimpleNamespace(apply=lambda x: x))
    return SimpleNamespace(rpy=np.array([[0., .17, 0.]]), omega=np.zeros((1, 3)), feet=np.zeros((1, 4, 3)),
                           rot=[rot], loads=np.array([[110., 90., 0., 0.]]), q=np.zeros((1, 12)))


def test_glide_monotone_and_bounded():
    brake = PitchBrake("brace")
    last = np.array([.8, 0., -.8])
    sample = sensed()
    for age in range(25):
        nominal = last * (1.-age/24.)**4.5
        sample.rpy[0, 1] = .17 if age % 2 else .03
        old = brake.limit
        target = brake.request(age, last, sample, nominal)
        assert nominal[0] <= target[0] <= last[0] * old
        np.testing.assert_array_equal(target[1:], nominal[1:])
    assert not target.any()


@pytest.mark.parametrize("mode", ["rate", "reach", "brace"])
def test_loaded_only(monkeypatch, mode):
    def reaction(q, force):
        assert (force[:2, 0] < 0.).all() and not force[2:].any()
        return force
    monkeypatch.setitem(sys.modules, "go2_repair_finish",
                        SimpleNamespace(LEG_ORDER=np.arange(12), _reaction_torque=reaction))
    brake = PitchBrake(mode)
    sample = sensed()
    last = np.array([.8, 0., -.8])
    zero = np.zeros(3)
    base = np.zeros(12)
    def run(age, command=zero, prev=last):
        return brake.target(12, age, prev, command, sample, base)
    assert np.max(abs(run(0)*20.)) == pytest.approx(.8)
    assert not run(23).any() and not run(24).any() and not run(-1).any()
    assert not run(0, last).any() and not run(0, prev=-last).any()
    sample.loads[0, 0] = 0.
    assert not run(0).any()
    sample.loads[:] = 50.
    assert not run(0).any()
    assert np.asarray(brake.trace).shape == (4, 18)


@pytest.mark.parametrize("column,bad", [(1, 24), (6, .81), (7, np.nan)])
def test_invalid_feedback(column, bad):
    rows = np.zeros((1, 18))
    rows[0, column] = bad
    with pytest.raises(ValueError, match="invalid pitch"):
        score({}, {"pitch_brake": rows}, (), None)


def test_body_rate_and_unloaded_hind_toe(monkeypatch):
    monkeypatch.setitem(sys.modules, "go2_repair_finish",
                        SimpleNamespace(LEG_ORDER=np.arange(12), _reaction_torque=lambda q, f: f))
    sample = sensed()
    sample.rot = None
    sample.rpy[0] = [.2, .17, 2.]
    sample.omega[0] = [4., .5, -.8]
    sample.feet[0, 2:, 2] = .055
    sample.loads[0, 2] = 10.
    brake = PitchBrake("reach")
    target = brake.target(14, 14, np.array([.8, 0., .8]), np.zeros(3), sample, np.zeros(12))
    assert target[11] < 0 and target[8] == 0
    assert brake.trace[0][3] == pytest.approx(.5*np.cos(.2)+.8*np.sin(.2))
