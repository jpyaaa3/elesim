"""Physical limits and observation timing for the research-only settle correction."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_arm_settle import ArmSettle
from workbench.research.experiments.go2_timed_settle import TimedSettle, _angular_lead


def inputs():
    feet = np.array([[.2, .14, -.32], [.2, -.14, -.32],
                     [-.2, .14, -.32], [-.2, -.14, -.32]])
    pose = SimpleNamespace(rot=Rotation.identity(1), feet=feet[None].copy(),
                           q=np.repeat([[.1, .8, -1.5]], 4, axis=1),
                           omega=np.zeros((1, 3)), world_velocity=np.zeros((1, 3)),
                           loads=np.full((1, 4), 45.))
    finish = SimpleNamespace(done=[0, 3, 1, 2], leg=None, fault='', phase='settle',
                             damp=2.25, landing_age=-1, ref={'feet': feet}, kp=np.full((4, 3), 90.))
    return pose, finish, np.linspace(-1.4, .7, 12)


def step(state, k, speed):
    rates = [.04, .05, .06, .07, .08]
    state.rot = Rotation.from_rotvec([[0., 0., -.01*sum(rates[:k+1])]])
    state.omega[0, 2] = rates[k]
    state.world_velocity[0, 0] = speed


def test_one_early_sample_then_no_duplicate_or_state_mutation():
    law = TimedSettle()
    state, finish, goal = inputs()
    saved = goal.copy()
    for k, value in enumerate((.036, .031, .026, .0255, .0251)):
        step(state, k, value)
        result = law.apply(finish, state, goal)
        assert law.early == (k >= 2)
        if k == 2:
            assert 0. < abs(result-goal).max() <= .015+1.e-12
        else:
            np.testing.assert_array_equal(result, goal)
    np.testing.assert_array_equal(goal, saved)
    assert finish.landing_age == -1 and finish.done == [0, 3, 1, 2]


@pytest.mark.parametrize('condition', ['unloaded', 'missing', 'swing', 'fault', 'disabled',
                                        'late', 'lateral', 'inactive', 'fast', 'reverse', 'noisy'])
def test_no_early_assistance_outside_valid_window(condition):
    state, finish, goal = inputs()
    law = TimedSettle()
    for k, v in enumerate((.036, .031, .026)):
        step(state, k, v)
        if condition == 'unloaded' and k == 1:
            state.loads[0, 1] = 5.
        if k == 2:
            if condition == 'unloaded':
                state.loads[0, 1] = 45.
            elif condition == 'missing':
                finish.done.pop()
            elif condition == 'swing':
                finish.leg = 0
            elif condition == 'fault':
                finish.fault = 'unloaded_stand'
            elif condition == 'disabled':
                finish.damp = 0.
            elif condition == 'late':
                finish.landing_age = 37
            elif condition == 'lateral':
                finish.damping_ticks = 4
            elif condition == 'inactive':
                finish.phase = 'transfer'
            elif condition == 'fast':
                state.world_velocity[0, 0] = .030
            elif condition == 'reverse':
                state.world_velocity[0, 0] = -.026
            elif condition == 'noisy':
                state.omega[0, 2] = -.06
        np.testing.assert_array_equal(law.apply(finish, state, goal), goal)
    assert not law.early


def test_preserve_shape_and_ordinary_damping_when_their_clocks_are_active():
    state, finish, original = inputs()
    state.feet[0, :, 1] += [-.018, .018, -.018, .018]
    law, reference = TimedSettle(), ArmSettle({'mode': 'both'})
    for k in range(64):
        step(state, min(k, 4), .036-.005*min(k, 4))
        if k >= 3:
            finish.landing_age = k-2
        goal = law.apply(finish, state, original)
        np.testing.assert_array_equal(goal, reference.apply(finish, state, original))
        assert abs(goal-original).max() <= .015+1.e-12
        if k == 2:
            assert law.armed and not np.array_equal(goal, original)
        if k >= 60:
            np.testing.assert_array_equal(goal, original)
    assert not law.early


def test_angular_lead_rejects_sensor_disagreement_and_bounds_magnitude():
    current = np.array([-.027, .036, -.013])
    before = np.array([-.009, .037, -.029])
    newest = np.array([-.017, .034, -.014])
    prior = np.array([0., .037, -.031])
    result = _angular_lead(current, before, newest, prior)
    assert result[0] < current[0] and result[2] > 0.
    assert np.linalg.norm(result) <= min(.1, np.linalg.norm(current)+.02)
    assert _angular_lead(current, 2.*current-before, newest, prior) is None
    assert _angular_lead(current, before, -newest, prior) is None


def test_near_contact_force_reserve_and_joint_saturation():
    def peak(load, kp):
        state, finish, goal = inputs()
        law = TimedSettle()
        state.loads[0, 0] = load
        finish.kp.fill(kp)
        for i in range(3):
            step(state, i, .036-.005*i)
            y = law.apply(finish, state, goal)
        return abs(y-goal).max()
    assert 0. < peak(5.01, 90.) < peak(45., 90.)
    assert peak(45., .1) == pytest.approx(.015, abs=1.e-12)
