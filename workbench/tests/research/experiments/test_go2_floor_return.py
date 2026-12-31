"""The offline floor correction may only shrink a post-touchdown reach."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_floor_return import FloorReturn


def observe(minimum, gap=.001):
    feet = np.zeros((1,4,3))
    feet[0,:,2] = .021
    feet[0,1,2] += gap
    return SimpleNamespace(loads=np.array([[45.,minimum,20.,30.]]),feet=feet)


def test_stays_off_during_initial_placement():
    control = FloorReturn()
    goal = np.ones((4,3))*.03
    for value in [0.,0.,10.,5.,5.,0.,10.,10.,6.]:
        assert control.apply(observe(value),goal) is goal
    assert control.losses==5 and control.scale==1.


def test_rebound_does_not_change_reach_direction_or_sensor():
    control = FloorReturn()
    goal = np.array([[.01,-.015,-.01],[-.003,.04,-.03],[0.,0.,0.],[0.,0.,-.004]])
    original = goal.copy()
    for _ in range(2):
        control.apply(observe(16.),goal)
    state = observe(0.)
    pose = state.feet.copy()
    reduced = control.apply(state,goal)
    assert np.linalg.norm(reduced,axis=1).max()==pytest.approx(.003)
    assert 0.<control.scale<1.
    np.testing.assert_allclose(reduced,control.scale*original)
    np.testing.assert_array_equal(goal,original)
    np.testing.assert_array_equal(state.feet,pose)
    assert control.apply(observe(8.,gap=.06),goal) is goal
    assert control.scale==1.
    zero = np.zeros_like(goal)
    assert control.apply(observe(3.),zero) is zero
