"""Motor-side terminal additions, independent of scene and arm labels."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.experiments.go2_arm_settle import (
    ArmSettle, _budget, _predict, footprint,
)
from workbench.research.experiments.go2_repair_finish import RepairFinish


def fixture(mode='both'):
    path = Path(__file__).resolve().parents[4]/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait'
    with np.load(path/'loaded_stand.npz') as z:
        ref = dict(z)
    finish = RepairFinish(ref, STAND_Q[LEG_ORDER], dict(mode='transfer', damp=2.25))
    finish.done = [3, 0, 2, 1]
    finish.hold = True
    finish.age = 55
    s = SimpleNamespace(q=ref['joints'][None], loads=np.array([[60., 59., 35., 38.]]),
                        world_velocity=np.zeros((1, 3)), omega=np.zeros((1, 3)),
                        feet=ref['feet'].copy()[None], rot=Rotation.from_euler('z', [0.]))
    return s, finish, ArmSettle(dict(mode=mode)), finish.stand.ravel().copy()


@pytest.mark.parametrize('config', [None, {}, {'mode': 'any'}, {'mode': 'both', 'delay': 1}])
def test_closed_interface(config):
    with pytest.raises(ValueError):
        ArmSettle(config)


def test_shape_is_internal_to_the_flat_footprint():
    s, finish, _, _ = fixture()
    pose = Rotation.from_euler('z', 1.3)
    target = finish.ref['feet']
    feet = pose.inv().apply(target) + [8., 9., .05]
    np.testing.assert_allclose(footprint(feet, target, pose), 0., atol=1.e-12)
    feet[2, :2] += [.015, -.011]
    delta = footprint(feet, target, pose)
    assert np.max(abs(delta)) > .005
    np.testing.assert_allclose(delta.sum(axis=0), 0., atol=1.e-12)
    assert abs(np.sum(feet[:, 0]*delta[:, 1]-feet[:, 1]*delta[:, 0])) < 1.e-12


def test_quiet_and_existing_lateral_damper_take_priority():
    s, finish, law, goal = fixture()
    for _ in range(80):
        assert law.apply(finish, s, goal) is goal
    s.feet[0, 2, 1] -= .04
    assert law.apply(finish, s, goal) is goal
    law = ArmSettle({'mode': 'shape'})
    finish.damping_ticks = 3
    for _ in range(8):
        assert law.apply(finish, s, goal) is goal


def test_only_correct_four_bearing_feet_and_finish_on_time():
    s, finish, law, goal = fixture('shape')
    s.feet[0, :, 1] += [-.018, .018, -.018, .018]
    finish.done.pop()
    assert law.apply(finish, s, goal) is goal and law.ticks == 0
    finish.done.append(1)
    finish.fault = 'unloaded_stand'
    assert law.apply(finish, s, goal) is goal and law.ticks == 0
    finish.fault = ''
    assert law.apply(finish, s, None) is None
    assert law.apply(finish, s, goal) is goal
    changed = law.apply(finish, s, goal)
    hips = (changed-goal).reshape(4, 3)[:, 0]
    assert np.all(hips*[1, -1, 1, -1] > 0.)
    assert abs(changed-goal).max() < .015000001
    s.loads[0, 1] = 5.
    assert law.apply(finish, s, goal) is goal
    s.loads[0, 1] = 55.
    assert law.apply(finish, s, goal) is goal
    for _ in range(60):
        assert abs(law.apply(finish, s, goal)-goal).max() <= .015000001
    assert law.apply(finish, s, goal) is goal
    np.testing.assert_equal(goal, STAND_Q[LEG_ORDER])


def test_prediction_rejects_reversal_noise_and_deceleration():
    g = np.array([0., 0., .07])
    assert _predict(g, .8*g, g) == pytest.approx(.02/.07)
    for previous, latest in ((-g, g), (1.1*g, g), (.9*g, 1.5*g), (None, None)):
        assert _predict(g, previous, latest) == 0.
    assert _predict(np.zeros(3), g, np.zeros(3)) == 0.


def test_prediction_uses_the_same_couple_once_and_handles_yaw_wrap():
    s, finish, law, goal = fixture('predict')
    # Simulate the existing damping calculation with a real RepairFinish.
    heading = np.pi-.0003
    for i, rate in enumerate([.04, .05, .06, .07]):
        heading += rate*.01
        s.rot = Rotation.from_euler('z', [-heading])
        s.omega[0, 2] = rate
        baseline = finish.command(s, np.zeros(12))
        combined = law.apply(finish, s, baseline)
        assert abs(combined-goal).max() <= .015000001
        if i < 2:
            np.testing.assert_equal(combined, baseline)
        else:
            assert abs(combined-goal).max() > abs(baseline-goal).max()
    assert abs(law.rate[2]-.07) < 1.e-9


def test_total_force_and_joint_reserve_includes_prior():
    loads = np.array([20., 40., 30., 10.])
    prior = np.full((4, 3), .25)
    change = np.full((4, 3), .5)
    q = np.full((4, 3), .014)
    extra = np.full((4, 3), .01)
    scale = _budget(loads, prior, change, q, extra)
    assert scale == pytest.approx(.1)
    assert np.max(abs(q+scale*extra)) <= .015000001
    assert np.all(np.linalg.norm(prior+scale*change, axis=1) <= .14*(loads-5.))
    prior[3] *= 3.
    assert _budget(loads, prior, change, q, extra) == 0.
