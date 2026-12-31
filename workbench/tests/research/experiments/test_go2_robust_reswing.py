"""Sensor-only gate, mirror symmetry and a separate FK of the rear leg."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_reswing import Reswing


def sample(k, side=1):
    leg = 2 if side == 1 else 3
    feet = np.zeros((1, 4, 3))
    feet[0, leg] = [0., side*(.15+.001*k), .002*k]
    q = np.array([[0.]*4+[.85]*4+[-1.55]*4])
    q[0, leg] = .08*side
    return SimpleNamespace(q=q, rpy=np.array([[.12*side, .06, .7*side]]), feet=feet,
                           loads=np.array([[120., 0., 0., 70.] if side == 1
                                           else [0., 120., 70., 0.]]))


def start(side=1, command=None):
    controller = Reswing()
    cmd = [0, .35*side, .8*side] if command is None else command
    assert not controller.step(0, sample(0, side), cmd, "walk", 0).any()
    return controller


def stop(c, k, frame=None, stamp=None):
    return c.step(k, frame or sample(k), [0., 0., 0.], "decel",
                  k if stamp is None else stamp)


def toe(q, side):
    hip, thigh, calf = q
    shank = Rotation.from_euler("y", calf).apply([0., 0., -.213])
    leg = Rotation.from_euler("y", thigh).apply(shank + [0., 0., -.213])
    return Rotation.from_euler("x", hip).apply(leg + [0., side*.0955, 0.])


def test_horizontal_only_and_exact_mirror():
    left, right = start(), start(-1)
    for k in range(1, 16):
        l = stop(left, k)
        r = stop(right, k, sample(k, -1))
        assert np.max(abs(l)) <= .01
        assert l.any() == (2 <= k <= 5)
        np.testing.assert_array_equal(r.reshape(3, 4), l.reshape(3, 4)[:, [1, 0, 3, 2]]
                                      * np.array([[-1], [1], [1]]))
        for side, leg, delta in ((1, 2, l), (-1, 3, r)):
            if not delta.any():
                continue
            assert set(np.flatnonzero(delta)) == {leg, 4+leg, 8+leg}
            f = sample(k, side)
            q = f.q[0, leg::4]
            dr = toe(q + delta[leg::4], side) - toe(q, side)
            roll, pitch, _ = f.rpy[0]
            dx, dy, dz = Rotation.from_euler("xyz", [roll, pitch, 0.]).apply(dr)
            np.testing.assert_allclose([dx, dz], 0., atol=1.e-14)
            assert .001 < dy*side <= .00350000001
    assert left.export()["reswing_log"].shape == (16, len(Reswing.columns))


@pytest.mark.parametrize("why", ["load", "single", "weak", "flat", "falling",
                                 "inward", "straight", "async", "repeat", "early"])
def test_no_valid_swing(why):
    c = start()
    a, b = sample(1), sample(2)
    times = (1, 2)
    if why == "load":
        b.loads[0, 2] = .5
    if why == "single":
        a.loads[0, 2] = 20
    if why == "weak":
        b.loads[0, 3] = 4
    if why == "flat":
        b.feet[0, 2, 2] = .0018
    if why == "falling":
        a.feet[0, 2, 2] = .0041
    if why == "inward":
        b.feet[0, 2, 1] = .14
    if why == "straight":
        b.q[0, 10] = 0.
    if why == "async":
        times = (1, (1, 2, 2, 2))
    if why == "repeat":
        times = (1, 1)
    if why == "early":
        times = (0, 1)
    assert not stop(c, 1, a, times[0]).any()
    assert not stop(c, 2, b, times[1]).any()


@pytest.mark.parametrize("cmd", [[0, 0, 0], [0, .35, -.8], [.8, .35, .8],
                                 [0, .35, 0], [0, 0, .8]])
def test_other_commands(cmd):
    c = start(command=cmd)
    for k in range(1, 7):
        assert not stop(c, k).any()


def test_odd_contact_logs_hold_and_cancels_next_even():
    c = start()
    stop(c, 1)
    active = stop(c, 2)
    assert active.any()
    f = sample(3)
    f.loads[0, 2] = 15
    np.testing.assert_array_equal(stop(c, 3, f), active)
    assert c.export()["reswing_log"][-1, -1] == 1
    for k in range(4, 9):
        assert not stop(c, k).any()
    c.step(9, sample(9), [0., .35, .8], "walk", 9)
    stop(c, 10)
    stop(c, 11)
    assert stop(c, 12).any()


def test_late_unloading_is_ineligible():
    c = start()
    for k in range(1, 18):
        f = sample(k)
        if k < 12:
            f.loads[0, 2] = 1
        assert not stop(c, k, f).any()


def test_malformed_input_and_replayed_contact():
    c = start()
    f = sample(1)
    f.loads[0, 2] = 1.
    with pytest.raises(ValueError, match="clock"):
        stop(c, 1, stamp=2)
    with pytest.raises(ValueError, match="capture"):
        stop(c, 1, f, 0)
    f.q[0, 2] = np.nan
    with pytest.raises(ValueError, match="input"):
        stop(c, 1, f)
