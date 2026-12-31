"""Synthetic floor, sensor and angle data. No physics, solver or GPU."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_vertical as v
from workbench.research.experiments.go2_robust_vertical_trials import STARTS, vertical_trials


def rig(side=1, shift=0.):
    ref = dict(kp=np.full(12, 90.), kd=np.full(12, 6.))
    bounds = np.tile([[-1., -.5, -2.7], [1., 3., -.84]], (1, 4))
    curve = v.FloorTransfer(.2, bounds, ref)
    pos = np.array([1., 2., .32+shift])
    rot = Rotation.from_euler('xyz', [0., .02, .1]).as_matrix()
    q = np.repeat([0., .8, -1.6], 4)
    target = q.copy()
    target[8+3-side] = -1.95
    feet = v.feet_of(q)@rot.T + pos
    feet[[side, 3-side], 2] += .025
    feet[[1-side, 2+side], 2] = .022+shift
    load = np.full(4, 60.)
    load[[side, 3-side]] = 0.
    return curve, dict(q=q, dq=np.zeros(12), feet=feet, load=load, previous=load.copy(),
                       position=pos, rotation=rot, nominal=target, hold=True)


def step(curve, sample, i):
    command = curve.adjust(.01*(20+i), **sample)
    sample['previous'] = sample['load'].copy()
    return command


@pytest.mark.parametrize('side', [0, 1])
def test_transfer_cannot_approve_stale_or_separate_feet(side):
    curve, s = rig(side)
    q, hold = step(curve, s, 0)
    np.testing.assert_array_equal(q, s['nominal'])
    assert not hold
    for i in range(1, 44):
        # Transient overlap early, then alternating loads, finally two fresh pairs.
        s['load'][[side, 3-side]] = [20., 20.] if i < 10 or i >= 42 else [18.*(i % 2), 18.*(1-i % 2)]
        _, hold = step(curve, s, i)
        assert not hold
        assert (curve.ready is not None) == (i == 43)
        if i < 43:
            assert np.all(curve.legs[-1][curve.outgoing, 3] <= .022+1.e-9)
    assert curve.ticks[-1][9] > 0.
    for i in range(44, 64):
        q, hold = step(curve, s, i)
    assert hold
    np.testing.assert_array_equal(q, s['nominal'])


def test_single_apex_and_world_z_preserves_xy_during_pitch():
    curve, s = rig()
    other, identical = rig(shift=.055)
    for i in range(42):
        goal, _ = step(curve, s, i)
        second, _ = step(other, identical, i)
        np.testing.assert_allclose(goal, second, atol=1.e-12)
        nominal, bounded, logged = curve.axes[-1]
        np.testing.assert_array_equal(goal, logged)
        changed = (goal != nominal).reshape(3, 4).any(0)
        delta = (v.feet_of(goal)-v.feet_of(bounded))@s['rotation'].T
        np.testing.assert_allclose(delta[changed, :2], 0., atol=1.e-12)
    z = np.array(curve.ticks)[:, 4]
    apex = np.argmax(z)
    assert 0 < apex < 21
    assert np.all(np.diff(z[:apex+1]) >= 0.) and np.all(np.diff(z[apex:]) <= 1.e-10)
    np.testing.assert_allclose(z[21:], .022)


def test_never_infer_support_from_deadline_or_height():
    curve, sample = rig()
    for i in range(105):
        _, hold = step(curve, sample, i)
        sample['feet'][:, 2] = .022
        assert not hold and curve.ready is None
    with pytest.raises(ValueError, match='repeated'):
        step(curve, sample, 104)


@pytest.mark.parametrize('invalid', ['load', 'previous'])
def test_indeterminate_entry_rejected(invalid):
    curve, sample = rig()
    sample[invalid][0] = 0.
    with pytest.raises(ValueError, match='uncertified'):
        step(curve, sample, 0)


def test_unreachable_endpoint_reduces_only_vertical_displacement():
    curve, s = rig()
    q, r = s['q'], s['rotation']
    foot = v.feet_of(q)
    q_new, alpha = v._reachable(q, foot, r[2], curve.bounds, 2, -.5)
    assert 0 < alpha < 1.
    q[2::4] = q_new
    delta = (v.feet_of(q)-foot)@r.T
    np.testing.assert_allclose(delta[2], [0., 0., -.5*alpha], atol=1.e-12)
    assert np.all(curve.bounds[0] <= q) and np.all(q <= curve.bounds[1])


def records():
    return [dict(name=f'full-R-RFixed-W-{i:03d}', key='W', path='RFixed', r_mode='forward',
                 repair_home=True, r_home=True, r_research_arm=False, r_research_samples=False,
                 r_receive_mm=40., boot=True, phase=6, cmd=[.8, 0., 0.], n=1452, tail=220)
            for i in range(160)]


def test_registration_is_nonmutating_and_intervention_exclusive(monkeypatch):
    rows = records()
    snapshot = deepcopy(rows)
    cases = vertical_trials(rows)
    assert rows == snapshot and len(cases) == 16
    assert {int(r['name'][-3:]) for r in cases} == set(STARTS)
    assert len({r['name'] for r in cases}) == 16
    for row in cases:
        assert row['r_receive_mm'] == 40.
        with pytest.raises(ValueError):
            v.validate(dict(row, r_robust_predictive=0))
    with pytest.raises(ValueError):
        v.validate(rows[0])
    with pytest.raises(ValueError):
        vertical_trials(rows[:-1])
    def mock_init(self, case, gait):
        self.case, self.gait = case, gait

    monkeypatch.setattr(v.RepairRegression, '__init__', mock_init)
    monkeypatch.setattr(v.RepairRegression, 'step', lambda *_: None)
    native = SimpleNamespace(start=.2, ref=dict(kp=np.full(12, 90.), kd=np.full(12, 6.)))
    policy = SimpleNamespace(stand=native, bounds=np.zeros((2, 12)))
    for c in cases[:2]:
        gait = SimpleNamespace(policy=policy)
        runner = v.VerticalRegression(c, gait)
        runner.step(0, None)
        if c['r_robust_vertical'] == 'zero':
            assert policy.stand is native and runner.case is c
        else:
            assert isinstance(policy.stand, v.FloorTrajectory)
            assert runner.case['r_receive_mm'] is None and c['r_receive_mm'] == 40.
