"""Exercise the second landing, including a delayed lift on either diagonal."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.experiments.go2_transition_finish import TransitionFinish


def setup(leg=1):
    path = Path(__file__).resolve().parents[4]/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait'
    with np.load(path/'loaded_stand.npz') as z:
        ref = dict(z)
    cfg = dict(mode='transfer', transition_finish=True, damp=2.25)
    law = TransitionFinish(ref, STAND_Q[LEG_ORDER], cfg)
    law.age, law.leg, law.step, law.front_ticks = 30, leg^1, 11, 12
    law.done = [2+leg]
    law.attitude = np.zeros(3)
    law.targets = ref['feet'].copy()
    law.anchors = ref['feet'].copy()
    s = SimpleNamespace(q=ref['joints'][None], loads=np.array([[20., 20., 45., 45.]]),
                        pos=np.zeros((1, 3)), world_velocity=np.zeros((1, 3)),
                        omega=np.zeros((1, 3)), feet=ref['feet'].copy()[None],
                        rot=Rotation.from_euler('z', [0.]))
    s.feet[0, leg, 0] -= .06
    s.feet[0, 3-leg, 0] -= .035
    return s, law


@pytest.mark.parametrize('leg', [0, 1])
@pytest.mark.parametrize('speed', [None, 1.32])
def test_mirror_and_straight_last_command(leg, speed):
    s, law = setup(leg)
    law.swing_speed = speed
    law._support = lambda s, i: .040 if i < 2 else .055
    law._advance(s)
    assert law.leg == leg^1 and law.bearing == 1
    law._advance(s)
    assert law.done == [leg+2, leg^1]
    assert law.leg == 3-leg and law.changed_order and law.reordered == 1
    assert law.swing_ticks == 12 and law.step == 0
    assert law.phase == ('place_RR' if leg == 0 else 'place_RL')
    np.testing.assert_array_equal(law.lift, s.feet[0,3-leg])
    assert law.previous_support is None


@pytest.mark.parametrize('problem', ['prior','current','travel','tie','support','nan'])
def test_one_good_sample_cannot_trigger_order(problem):
    s, law = setup()
    def margin(s, i):
        return .040 if i < 2 else s.pos[0,1]
    law._support = margin
    s.pos[0,1] = {'prior':.030, 'support':-np.inf, 'tie':.040, 'nan':np.nan}.get(problem,.060)
    if problem == 'travel':
        s.feet[0,2,0] -= .035
    law._advance(s)
    # Mutate the original arrays to test that the snapshot was copied.
    s.pos[0,1] = .030 if problem=='current' else .060
    s.feet[0,2,0] = law.targets[2,0]-.035
    law._advance(s)
    assert law.leg == 1 and not law.changed_order and not law.reordered


def test_insufficient_support_keeps_original_wait():
    s, law = setup()
    law._support = lambda s, i: -np.inf
    law._advance(s)
    law._advance(s)
    assert law.held_transfers == 1 and law.leg is None
    assert not law.changed_order and law.phase == 'transfer'


def test_shape_bounded_and_failure_takes_precedence():
    s, law = setup()
    law.done = [3,0,2,1]
    law.hold, law.leg = True, None
    s.feet[0] = law.targets
    s.feet[0,:,1] += [-.018,.018,-.018,.018]
    goal = law.stand.ravel()
    np.testing.assert_array_equal(law.command(s,None), goal)
    assert not law.changed_shape
    assert 0. < abs(law.command(s,None)-goal).max() <= .015000001
    assert law.changed_shape and not law.settle.predict
    s.loads[0,3] = 5.
    np.testing.assert_array_equal(law.command(s,None), goal)
    assert law.fault == 'unloaded_stand'


@pytest.mark.parametrize('cfg',[dict(mode='transfer'), dict(mode='ramp', transition_finish=True),
                               dict(mode='transfer', front_pair=True, transition_finish=True)])
def test_single_mode(cfg):
    with pytest.raises(ValueError):
        TransitionFinish({}, None, cfg)
