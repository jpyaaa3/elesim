from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support.go2_gen2_deadline_footprint import Footprint, _vertical_slew


@pytest.mark.parametrize("turn", [-.8, .8])
def test_shift_and_release(monkeypatch, turn):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets
    sample = SimpleNamespace(rpy=np.array([[0., .15, 0.]]), pos=np.array([[0., 0., .32]]))
    q = np.repeat([0., .55, -1.1], 4)
    before = q.copy()
    f = Footprint()
    old = q
    for k in range(110):
        goal = f.apply(k, sample, [.8, 0., turn] if k < 80 else [0.]*3, q)
        assert abs(goal - old).max() < .0050001 and abs(goal - q).max() < .0400001
        if k < 47 or k >= 103:
            assert np.array_equal(goal, q)
        if k == 79:
            d = foot_offsets(goal.reshape(3, 4).T) - foot_offsets(q.reshape(3, 4).T)
            np.testing.assert_allclose(d, np.tile([.012, 0., 0.], (4, 1)), atol=1.e-9)
        old = goal
    assert np.array_equal(before, q)
    assert f.trace[0][0] == 47


@pytest.mark.parametrize("cmd, pitch", [([-.8, 0., .8], .2), ([.8, 0., 0.], .2),
                                        ([0., .35, .8], .2), ([.8, 0., .8], .05)])
def test_unchanged(cmd, pitch):
    f = Footprint()
    s = SimpleNamespace(rpy=np.array([[0., pitch, 0.]]), pos=np.array([[0., 0., .32]]))
    q = np.zeros(12)
    for k in range(100):
        assert f.apply(k, s, cmd, q) is q
    assert not f.trace


@pytest.mark.parametrize("vy,turn", [(.35, .8), (-.35, .8), (.35, -.8), (-.35, -.8)])
def test_lateral_only(monkeypatch, vy, turn):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    sample = SimpleNamespace(rpy=np.array([[0., .15, 0.]]), pos=np.array([[0., 0., .32]]))
    q = np.repeat([0., .55, -1.1], 4)
    f = Footprint(lateral=True)
    for k in range(100):
        assert f.apply(k, sample, [.8, 0., turn], q) is q
    for k in range(100, 147):
        assert f.apply(k, sample, [0., vy, turn], q) is q
    assert not np.array_equal(f.apply(147, sample, [0., vy, turn], q), q)
    assert f.trace[0][0] == 147


@pytest.mark.parametrize("turn", [-.8, .8])
def test_level_front_extension_and_release(monkeypatch, turn):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets
    pitch = np.deg2rad(5.)
    sample = SimpleNamespace(rpy=np.array([[0., pitch, 0.]]), pos=np.array([[0., 0., .32]]))
    q = np.repeat([0., .8, -1.6], 4)
    q[4] += .15
    before = q.copy()
    f = Footprint(level=True)
    previous = q
    for k in range(110):
        goal = f.apply(k, sample, [.8, 0., turn] if k < 80 else [0.]*3, q)
        assert abs(goal - previous).max() <= .0050001 and abs(goal - q).max() <= .0400001
        np.testing.assert_array_equal(goal.reshape(3,4)[:,2:], q.reshape(3,4)[:,2:])
        if k < 47 or k >= 103:
            assert goal is q
        if k == 79:
            original = foot_offsets(q.reshape(3,4).T)
            delta = foot_offsets(goal.reshape(3,4).T) - original
            np.testing.assert_allclose(delta[:, :2], 0., atol=1.e-10)
            np.testing.assert_allclose(delta[:2, 2], -original[:2, 0]*np.sin(np.deg2rad(1.)), atol=1.e-10)
        previous = goal
    np.testing.assert_array_equal(q, before)
    assert f.trace[0][0] == 47


def test_level_requires_forward_turn_and_complete_history():
    with pytest.raises(ValueError):
        Footprint(level=True, lateral=True)
    s = SimpleNamespace(rpy=np.array([[0., .2, 0.]]), pos=np.array([[0., 0., .32]]))
    f = Footprint(level=True)
    target = np.zeros(12)
    for k in range(100):
        assert f.apply(k, s, [0., .35, .8], target) is target
    for k in (*range(100, 147), *range(148, 195)):
        assert f.apply(k, s, [.8, 0., -.8], target) is target
    assert not f.trace


def test_vertical_slew_scales_each_front_leg_and_withdraws_unreachable_direction():
    desired = np.zeros((3,4))
    desired[:, 0] = [.012, -.06, .12]
    desired[:, 1] = [-.002, -.001, .004]
    start = _vertical_slew(np.zeros(12), desired.ravel(), .04)
    np.testing.assert_allclose(start.reshape(3,4)[:, 0], desired[:, 0] / 24)
    np.testing.assert_array_equal(start.reshape(3,4)[:, 1], desired[:, 1])
    old = start * 6
    withdrawn = _vertical_slew(old, -desired.ravel(), .04)
    np.testing.assert_allclose(withdrawn.reshape(3,4)[:, 0], start.reshape(3,4)[:, 0] * 5)
    assert abs(withdrawn-old).max() <= .00500001
    for i in range(8):
        withdrawn = _vertical_slew(withdrawn, desired.ravel(), .005 * (7-i))
        assert abs(withdrawn).max() <= .005*(7-i)+1.e-12
    assert not withdrawn.any()
