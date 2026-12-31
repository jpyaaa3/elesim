"""Local contracts for the one-lane CTS step-extension experiment."""
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q, mirror
from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets
from workbench.research.experiments.go2_repair_stride import StrideRepair


def sample():
    return SimpleNamespace(pos=np.array([[1., -2., .3]]), rpy=np.zeros((1, 3)),
                           loads=np.array([[60., 60., 35., 35.]]),
                           feet=np.array([[[.19, .18, .021], [.19, -.18, .021],
                                           [-.2, .18, .021], [-.2, -.18, .021]]]))


def update(control, s, command=(0., .35, .8), q=STAND_Q, n=1):
    for _ in range(n):
        delta = control.step(s, q, command)
    return delta


def test_no_retroactive_offset_and_no_reset_from_momentary_drop():
    control, s = StrideRepair(6), sample()
    q = STAND_Q.copy()
    assert not update(control, s, q=q, n=30).any()
    s.loads[0, 0] = 5.
    assert not update(control, s, q=q).any()
    s.loads[0, 0] = 20.
    assert not update(control, s, q=q).any()
    s.loads[0, 0] = 0.
    assert update(control, s, q=q, n=2).any()
    np.testing.assert_array_equal(q, STAND_Q)
    assert control.swing.tolist() == [True, False, False, False]
    control.reset()
    s.loads[0, 0] = 20.
    assert not update(control, s).any()


@pytest.mark.parametrize('mm,vy,yaw,offset', [
    (0, .35, .8, 0.), (4, .35, -.8, .004), (6, -.35, 0., -.006),
    ('auto', .35, .8, .006), ('auto', .35, 0., .004), ('auto', .35, -.8, 0.),
    ('auto', -.35, -.8, -.006), ('auto', -.35, .8, 0.), ('auto', 0., .8, 0.),
])
def test_swing_target_is_pure_lateral_in_cts_geometry(mm, vy, yaw, offset):
    control, s = StrideRepair(mm), sample()
    cmd = (0., vy, yaw)
    update(control, s, cmd)
    s.loads[0, 2] = 0.
    s.feet[0, 2, 2] += .01
    delta = update(control, s, cmd, n=6)
    feet = foot_offsets((STAND_Q + delta)[LEG_ORDER].reshape(4, 3))
    base = foot_offsets(STAND_Q[LEG_ORDER].reshape(4, 3))
    base[2, 1] += offset
    np.testing.assert_allclose(feet, base, atol=1.e-12)
    assert not update(control, s, (0., 0., 0.), n=6).any()


def test_support_uses_observed_travel_and_anchored_world_foot_not_a_clock():
    control, s = StrideRepair('auto'), sample()
    update(control, s)
    s.loads[0, 0] = 0.
    update(control, s, n=8)
    s.loads[0, 0] = 45.
    update(control, s)
    # In-place yaw does not advance stance. Keep the same loaded foot when
    # the next command changes turn direction, even after a long interval.
    s.rpy[0, 2] = np.pi/2
    next_cmd = (0., .35, -.8)
    update(control, s, next_cmd, n=90)
    assert control.offset[0] == pytest.approx(.006)
    s.pos[0, 0] -= .06
    update(control, s, next_cmd)
    assert control.offset[0] == pytest.approx(0.)
    s.feet[0, 0, 0] -= .001
    update(control, s, next_cmd)
    assert control.offset[0] == pytest.approx(-.001)
    s.pos[0, 0] -= .06
    update(control, s, next_cmd)
    assert control.offset[0] == pytest.approx(-.006)
    s.loads[0, 0] = 0.
    assert not update(control, s, next_cmd, n=6).any()


def test_joint_and_slew_bounds_survive_reversal_and_exact_left_right_reflection():
    control = StrideRepair('auto')
    reflected = StrideRepair('auto')
    s = sample()
    q = STAND_Q.copy() + np.linspace(-.1, .1, 12)
    prev = np.zeros(12)
    order = [1, 0, 3, 2]
    for k in range(65):
        # Asymmetric loads, orientation and joint angles prevent a spurious
        # match from testing the symmetric stand alone.
        s.loads[0] = [30. if (k+i*5) % 17 < 10 else 0. for i in range(4)]
        s.pos[0, 1] += .006
        s.rpy[0, 2] += .01
        s.feet[0, :, 1] += np.array([.0001, 0., -.0002, -.0001])
        other = SimpleNamespace(pos=s.pos*[1, -1, 1], rpy=s.rpy*[-1, 1, -1],
                                feet=s.feet[:, order]*[1, -1, 1], loads=s.loads[:, order])
        cmd = np.array([0., .35, .8]) * (1 if k < 30 else -1)
        actual = update(control, s, cmd, q)
        reflected_joint = mirror(q[LEG_ORDER]).reshape(4, 3).T.ravel()
        opposite = update(reflected, other, cmd*[1, -1, -1], reflected_joint)
        np.testing.assert_allclose(mirror(actual[LEG_ORDER]), opposite[LEG_ORDER], atol=1.e-12)
        assert np.max(abs(actual)) <= .04+1.e-12
        assert np.max(abs(actual-prev)) <= .01+1.e-12
        prev = actual
    assert not update(control, s, (.8, 0., .8), q, n=6).any()


def test_reject_bad_amplitude_and_nonfinite_requests():
    with pytest.raises(ValueError):
        StrideRepair(-1)
    with pytest.raises(ValueError):
        StrideRepair(float('nan'))
    with pytest.raises(ValueError):
        update(StrideRepair('auto'), sample(), (0., np.nan, 0.))
