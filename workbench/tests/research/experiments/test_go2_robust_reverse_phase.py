"""Only synthetic measurements and native motor commands, no simulator."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_reverse_phase as phase
from workbench.research.experiments.go2_robust_reverse_phase_trials import phase_trials
from workbench.research.experiments.go2_robust_straight import RobustStraight, RepairRegression
from workbench.research.analysis.go2_robust_reverse_phase import authority


def rig(role):
    feet = np.array([[.2, .1, -.30], [.2, -.1, -.30], [-.2, .1, -.30], [-.2, -.1, -.30]])
    ref = dict(feet=feet, rpy=np.zeros(3), kp=np.full(12, 90.), kd=np.full(12, 6.))
    gait = SimpleNamespace(ref=ref, heading=np.array([0.]),
                           policy=SimpleNamespace(bounds=np.array([[-3.]*12, [3.]*12])))
    q = np.repeat([0., .8, -1.6], 4)
    sample = SimpleNamespace(pos=np.array([[0., 0., .32]]), world_velocity=np.zeros((1, 3)),
                             feet=feet[None]+[0., 0., .32], loads=np.full((1, 4), 50.),
                             q=q[None], dq=np.zeros((1, 12)), rot=Rotation.identity(1))
    controller = phase.ReversePhase(dict(mode='reverse_phase', role=role), 0., sample, ref)
    return sample, gait, controller


def test_support_waits_for_two_other_legs():
    travel = np.array([[.008, 0.]]*4)
    pressure = np.array([[40., 5., -20.]]*4)
    loads = np.array([90., 0., 3., 75.])
    force, _ = phase.support_request(travel, travel, loads, pressure,
                                     np.array([False, True, True, True]))
    assert force[0, 0] < 0 and force[0, 2] == 0.
    assert not force[1:3].any()
    assert 0. < force[3, 2] <= .08*(loads[3]-5.)
    assert np.all(np.linalg.norm(force[:, :2], axis=1) <= .12*np.maximum(0., loads-5.))


def test_held_support_released_on_odd_tick():
    sample, gait, controller = rig('support')
    raw = np.zeros((4, 3))
    raw[1] = phase.leg_jacobians(sample.q[0])[1].T @ [-40., 0., -15.]
    sample.loads[0, 0] = 0.
    for k in range(3):
        sample.feet[0, 1, 0] -= .003
        out = controller.command(k, sample, gait, raw, False)
    assert np.any(out[1] != raw[1])
    assert controller.legs[2][1, 9] == 0.
    sample.loads[0, 1] = 0.
    assert controller.command(3, sample, gait, raw, False) is raw
    assert not controller.axes[-1][7].any()


@pytest.mark.parametrize('role', phase.ROLES)
def test_actual_landing_only_in_descent(role):
    sample, gait, controller = rig(role)
    for k in range(92):
        if k == 45:
            sample.loads[0, 0] = 0.
            sample.feet[0, 0, 0] += .04
            sample.feet[0, 0, 2] += .022
        elif k == 46:
            sample.feet[0, 0, 2] -= .004
        elif k == 47:
            sample.loads[0, 0] = 70.
        raw = np.zeros(12) if k < 45 else sample.q[0, phase.LEG]
        out = controller.command(k, sample, gait, raw, k >= 45)
        if k == 46 and role == 'landing':
            changed = (out-raw).reshape(4, 3)
            assert not changed[1:].any()
            shift = phase.leg_jacobians(sample.q[0])[0] @ changed[0]
            assert shift[0] < 0 and abs(shift[2]) < 1.e-12
        else:
            assert out is raw


def test_limits_keep_each_leg_direction_with_two_previous_ticks():
    request = np.full(12, .1)
    margin = np.ones(12)
    margin[1] = .001
    old = np.zeros(12)
    old[8] = -phase.STEP
    applied = phase.limit_leg(request, margin, [old, np.zeros(12)])
    assert not applied[::4].any()
    np.testing.assert_allclose(applied[1::4], .001)
    assert abs(applied).max() <= phase.STEP


def test_opt_in_and_robot_restoration(monkeypatch):
    sample, gait, _ = rig('support')
    original = object()
    gait.robot = original
    wrapper = RobustStraight.__new__(RobustStraight)
    wrapper.key, wrapper.probe, wrapper.gait = 'S', None, gait
    wrapper.case = {'n': 4, 'r_robust_straight': dict(mode='reverse_phase', role='support')}
    called = []
    monkeypatch.setattr(RepairRegression, 'step', lambda self, k, s: called.append(gait.robot))
    wrapper.step(3, sample)
    assert called[-1] is original and wrapper.probe is None
    wrapper.step(4, sample)
    assert isinstance(wrapper.probe, phase.ReversePhase)
    assert called[-1].robot is original and gait.robot is original


def test_registration_and_unknown_fields():
    sample, gait, controller = rig('zero')
    with pytest.raises(ValueError):
        phase.ReversePhase(dict(mode='reverse_phase', role='support', trial=1), 0., sample, gait.ref)
    with pytest.raises(ValueError):
        controller.command(1, sample, gait, np.zeros(12), False)
    fixed = [dict(path='RFixed', key='S', name=f'full-R-RFixed-S-{i:03}',
                  r_research_arm=False, r_research_samples=False, boot=True, cmd=[-.8, 0., 0.],
                  repair_home=True, r_home=True, n=312, tail=220) for i in range(5)]
    rows = phase_trials(fixed)
    assert len(rows) == len({c['name'] for c in rows}) == 15
    assert all(set(c['r_robust_straight']) == {'mode', 'role'} for c in rows)
    with pytest.raises(ValueError):
        phase_trials(fixed[:-1])


def test_independent_guard_rejects_unconfirmed_unload():
    sample, gait, controller = rig('support')
    observed = np.zeros((3, 59))
    sent = np.zeros((3, 19))
    raw = np.zeros(12)
    raw[3:6] = phase.leg_jacobians(sample.q[0])[1].T @ [-40., 0., -15.]
    for k in range(3):
        sample.feet[0, 1, 0] -= .003
        sent[k, 7:] = controller.command(k, sample, gait, raw, False)
        observed[k, 10:14] = sample.loads[0]
        observed[k, 20:32] = sample.q[0]
        observed[k, 44:56] = sample.feet.ravel()
    data = controller.export()
    assert authority(data, observed, sent, gait, 'support')['relief_ticks'] == 1
    observed[1, 10] = 0.
    with pytest.raises(ValueError, match='uncertified'):
        authority(data, observed, sent, gait, 'support')
