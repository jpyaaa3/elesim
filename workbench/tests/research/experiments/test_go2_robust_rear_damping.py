"""Independent kinematics and temporal checks for the research landing basis."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_rear_damping import RearDamping


def packet(gap=0., load=0., right=False):
    q = np.array([.1, -.05, .01, -.12, .8, .77, .65, .8, -1.4, -1.6, -1.5, -1.6])
    feet = np.array([[.2, .15, 0.], [.2, -.15, 0.], [-.2, .15, gap], [-.2, -.15, 0.]])
    loads = np.array([64., 49., load, 54.])
    v = np.array([-.018, .003, .014])
    rpy = np.array([.03, .02, 1.2])
    gyro = np.array([-.048, .04, .055])
    if right:
        q = q.reshape(3, 4)[:, [1, 0, 3, 2]]
        q[0] *= -1
        q = q.ravel()
        loads = loads[[1, 0, 3, 2]]
        feet = feet[[1, 0, 3, 2]]*[1, -1, 1]
        v[1] *= -1
        rpy *= [-1, 1, -1]
        gyro *= [-1, 1, -1]
    return SimpleNamespace(q=q[None], feet=feet[None], loads=loads[None], rpy=rpy[None],
                           omega=gyro[None], world_velocity=v[None])


def prefix(right=False, cmd=None, legs=("RR", "FL", "FR")):
    c = RearDamping()
    if cmd is None:
        cmd = [.8, 0., -.8 if right else .8]
    assert not c.step(0, packet(right=right), cmd, "walk", 0).any()
    seq = ["decel"]
    for leg in legs:
        name = leg[0]+("L" if leg[1] == "R" else "R") if right else leg
        seq += ["place_"+name]*2
    for k, p in enumerate(seq, 1):
        assert not c.step(k, packet(right=right), [0]*3, p, k).any()
    return c


def descending(c, right=False, leg=None):
    phase = "place_"+(leg or ("RR" if right else "RL"))
    for k, gap in enumerate([.003, .015, .010], len(c.log)):
        result = c.step(k, packet(gap, right=right), [0]*3, phase, k)
    return result


def fk(joints):
    centers = []
    for leg, (hip, thigh, calf) in enumerate(joints.reshape(3, 4).T):
        y = 1 if leg % 2 == 0 else -1
        x = 1 if leg < 2 else -1
        shin = Rotation.from_euler("y", calf).apply([0., 0., -.213])
        lower = Rotation.from_euler("y", thigh).apply(shin + [0., 0., -.213])
        upper = Rotation.from_euler("x", hip).apply(lower + [0., y*.0955, 0.])
        centers.append(upper + [x*.1934, y*.0465, 0.])
    return np.array(centers)


def test_reaction_sign_and_torque_by_finite_differences():
    c = prefix()
    extra = descending(c)
    s = packet(.010)
    force = c.export()["rear_force"][-1]
    q = s.q[0]
    jac = np.array([(fk(q+h)-fk(q-h))/2.e-6 for h in np.eye(12)*1.e-6])
    np.testing.assert_allclose(90.*extra, np.einsum("nli,li->n", jac, force), atol=1.e-9)
    assert not extra[2::4].any()
    v = Rotation.from_euler("xyz", s.rpy[0]).inv().apply(s.world_velocity[0])
    assert force.sum(0) @ v > 0
    assert np.cross(fk(q), force).sum(0) @ s.omega[0] > 0
    assert np.all(np.linalg.norm(force, axis=1) <= .04*np.maximum(0., s.loads[0]-5.)+1.e-12)


def test_mirror_join_two_captures_hold_and_fade():
    left, right = prefix(), prefix(True)
    previous = np.zeros(12)
    for k in range(10, 36):
        if k == 10:
            l, r = descending(left), descending(right, True)
        else:
            phase = "settle" if k < 14 else "hold"
            l = left.step(k, packet(load=50.), [0]*3, phase, k)
            r = right.step(k, packet(load=50., right=True), [0]*3, phase, k)
        assert l.any() == (k < 32)
        assert l[2::4].any() == (12 <= k < 32)
        assert abs(l).max() <= .00450000001 and abs(l-previous).max() <= .01
        if k % 2:
            np.testing.assert_array_equal(previous, l)
        previous = l
        mirrored = l.reshape(3, 4)[:, [1, 0, 3, 2]]*[[-1], [1], [1]]
        np.testing.assert_array_equal(r, mirrored.ravel())
    assert not left.export()["rear_log"][-1, -1]


@pytest.mark.parametrize("why", ["flat", "rising", "loaded", "spike", "fast",
                                 "asynchronous", "duplicate", "dropped", "weak"])
def test_requires_confirmed_descent_on_three_supports(why):
    c = prefix()
    a, b = packet(.015), packet(.010)
    stamps = [8, 9, 10]
    if why == "flat":
        a.feet[0, 2, 2] = .006
        b.feet[0, 2, 2] = .004
    if why == "rising":
        b.feet[0, 2, 2] = .016
    if why == "loaded":
        b.loads[0, 2] = 20.
    if why == "spike":
        a.loads[0, 2] = 30.
    if why == "fast":
        b.omega[0, 0] = -.5
    if why == "asynchronous":
        stamps[2] = [10, 10, 10, 9]
    if why == "duplicate":
        stamps[2] = 9
    if why == "dropped":
        stamps[1] = 8
    if why == "weak":
        b.loads[0, 3] = 7.
    for k, (frame, stamp) in enumerate(zip((packet(.005), a, b), stamps), 8):
        assert not c.step(k, frame, [0]*3, "place_RL", stamp).any()


def test_no_other_swing_or_unsupported_command():
    assert not descending(prefix(legs=("RR", "FL"))).any()
    assert not descending(prefix(), leg="FR").any()
    for cmd in ([0., 0., .8], [.8, 0., 0.], [.8, .35, .8]):
        assert not descending(prefix(cmd=cmd)).any()


def test_contact_loss_cancels_at_next_write_and_does_not_rearm():
    c = prefix()
    out = descending(c)
    f = packet(.003)
    f.loads[0, 1] = 0.
    np.testing.assert_array_equal(c.step(11, f, [0]*3, "place_RL", 11), out)
    assert c.export()["rear_log"][-1, -1] == 1
    for k in range(12, 18):
        assert not c.step(k, packet(load=50.), [0]*3, "settle", k).any()


def test_bad_clock_or_values():
    c = prefix()
    with pytest.raises(ValueError, match="clock"):
        c.step(8, packet(), [0]*3, "place_RL", 9)
    with pytest.raises(ValueError, match="capture"):
        c.step(8, packet(load=50.), [0]*3, "place_RL", 7)
    f = packet()
    f.loads[0, 0] = np.nan
    with pytest.raises(ValueError, match="contact"):
        c.step(8, f, [0]*3, "place_RL", 8)
