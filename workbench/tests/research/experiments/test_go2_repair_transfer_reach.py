"""Projected stance vetoes preserve all current-state checks and timing."""
import argparse
from types import SimpleNamespace as Obj

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_repair_transfer_reach import (
    Reach, plans, project, supported, veto,
)


def setup(x=.19, yaw=-.8, sign=-1):
    contact = np.array([80., 0., 0., 70.])
    history = [contact.copy() for _ in range(4)]
    cmd = Obj(vx=sign*.8, yaw_rate=yaw)
    feet = np.array([[x, .145, .022], [x, -.145, .022],
                     [-.26, .145, .022], [-.26, -.145, .022]])
    sample = Obj(rot=Rotation.identity(1), pos=np.array([[0., 0., .30]]), feet=feet[None],
                 world_velocity=np.array([[sign*.8, 0., 0.]]))
    cfg = Obj(gait_hz=2.2, gait_duty=.6, command_yaw_accel_radps2=3., z_pos_des_m=.30)
    ctl = Obj(_config=cfg, _foot_lower=np.tile([-.95, -1.5, -2.7], (4, 1)),
              _foot_upper=np.tile([.95, 3., -.88], (4, 1)))
    return history, sample, cmd, ctl


def test_fresh_support_can_serve_either_turn_and_stale_one_cannot():
    for x, accepted in ((.19, True), (.34, False)):
        history, s, cmd, c = setup(x)
        original = s.feet.copy()
        assert supported(history) == [0, 3]
        for path in ('reach', 'reserve'):
            assert (not veto([0, 3], s, cmd, c, path)) == accepted
            assert (not veto([1, 2], s, cmd, c, path)) == accepted
        np.testing.assert_array_equal(s.feet, original)
        history[1][3] = 0.
        assert supported(history) is None
        assert supported(history[2:]) is None


def test_projection_uses_measured_speed_and_reflects_yaw():
    _, s, cmd, c = setup(.25)
    left = project(s, cmd, c._config, .22)
    cmd.yaw_rate *= -1
    right = project(s, cmd, c._config, .22)
    np.testing.assert_allclose(left[[1, 0, 3, 2]]*[1., -1., 1.], right)
    s.world_velocity[0, 0] = -1.
    extended = project(s, cmd, c._config, .22)
    assert np.all(extended[:, 0] > right[:, 0]+.04)


def test_veto_never_overrides_headroom_or_current_state_rejection():
    history, s, cmd, c = setup(.19)
    calls = []
    gait = Obj(transfer=Obj(deferred=0))
    check = Reach(c, gait, lambda: 50, 'reach')
    attempt = check.take(lambda *a: calls.append(a) or False)
    effort = np.zeros(12)
    assert not attempt(history, s, effort, cmd)
    assert calls == [(history, s, effort, cmd)] and check.decisions[-1][2] == 'native'
    s.feet[0, 0, 0] = .36
    assert not attempt(history, s, effort, cmd)
    assert len(calls) == 1 and gait.transfer.deferred == 1
    cmd.vx = .8
    assert not attempt(history, s, effort, cmd)
    assert len(calls) == 2 and len(check.decisions) == 2
    with pytest.raises(ValueError):
        Reach(c, gait, lambda: 0, 'untracked')


@pytest.mark.parametrize('mode,phase,discard', [
    ('brake', 'mpc', True), ('forward', 'mpc', False), ('brake', 'travel', False)])
def test_only_cancelled_unissued_priming_is_discarded(mode, phase, discard):
    g = Obj(transfer=Obj(wait=4), phase=phase, request='forward',
            frames=np.ones((1, 5, 45)), action=np.ones((1, 12)))
    wrapped = Reach(None, g, lambda: 0, 'reach').receive(lambda *a: a)
    assert wrapped(mode, 142) == (mode, 142)
    assert np.all(g.action == int(not discard))
    assert np.all(g.frames == int(not discard))


def test_schedules_keep_the_original_edges_and_tail():
    args = argparse.Namespace(novel=None, stress=None, keys=None, paths=['reach', 'reserve'],
                              profiles=None, seeds=None, brake='transfer', forward_power=4.5,
                              backward_power=None, film=True)
    schedule = list(plans(args))
    assert len({p['name'] for p in schedule}) == len(schedule) == 24
    assert all(p['tail'] == 220 and p['film'] for p in schedule)
    assert all(p['brake'] == dict(mode='transfer', power=4.5) for p in schedule if p['key'] == 'WQ')
    args.stress = ['cancel']
    assert all(p['edges'] == [210, 215, 225, 310] for p in plans(args))


def test_inside_load_ramp_belongs_only_to_an_exhausted_outside_stance():
    from workbench.research.experiments.go2_repair_transfer_bearing import gate
    history, sample, cmd, ctl = setup()
    ctl._dt = .01
    for row in history:
        row[:] = [0., 148., 79., 0.]
    transfer = Obj(wait=13, age=np.array([0, 8, 4, 0]), deferred=0)
    check = Reach(ctl, Obj(transfer=transfer), lambda: 322, 'reserve')
    calls = []
    wrapped = gate(check)(lambda *a: calls.append(a) or True)
    # A warning from a cancelled or earlier request must not apply.
    check.decisions = [(309, [0, 3], 'geometry')]
    assert wrapped(history, sample, None, cmd)
    check.decisions.append((310, [0, 3], 'geometry'))
    for i in (4, 5):
        transfer.age[2] = i
        assert not wrapped(history, sample, None, cmd)
    assert len(calls) == 1 and transfer.deferred == 2 and transfer.wait == 13
    transfer.age[2] = 6
    assert wrapped(history, sample, None, cmd)
    cmd.vx = .8
    transfer.age[2] = 4
    assert wrapped(history, sample, None, cmd)
    assert len(calls) == 3
