"""W lead, touchdown anchor and handback at the original approval gate."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_front_lead as front
from workbench.research.experiments.go2_robust_foothold_trials import plans, recheck_pairs
from workbench.research.experiments.go2_robust_front_lead_trials import trials
from workbench.research.experiments.go2_compound_regression import LEG
from workbench.tests.research.experiments.test_go2_robust_vertical import records, rig, step, vertical_trials


def trial(side=1, role='long'):
    control, sample = rig(side)
    rot = Rotation.from_matrix(sample['rotation'])
    body = np.r_[sample['position'], rot.as_quat()[[3, 0, 1, 2]], .4, 0., 0.]
    probe = front.FrontLead(role, control.bounds, control.kp, control.kd)
    rows = np.zeros((50, 59))
    base = []
    for k, row in enumerate(rows):
        if k >= 20:
            sample['load'][side] = 80.
            sample['feet'][side, 0] += .0001
        if k >= 27:
            sample['load'][3-side] = 65.
        goal, _ = step(control, sample, k)
        base.append(goal)
        probe.adjust(.01*(k+20), sample['q'], sample['dq'], sample['feet'],
                     sample['load'], body, .1, goal, side, control.ready is not None)
        row[1:4] = body[:3]
        row[4:7] = rot.as_euler('xyz', degrees=True)
        row[10:14] = sample['load']
        row[14:17] = body[7:10]
        row[44:56] = sample['feet'].ravel()
    return rows, probe.export(), np.stack(base), control.bounds[:, LEG]


@pytest.mark.parametrize('side', [0, 1])
def test_incoming_front_only_and_blend_waits_for_both_feet(side):
    rows, out, base, _ = trial(side)
    p = out['r_front']
    assert not p[:20, 2].any() and p[20:, 2].all()
    assert not p[:29, 19].any() and p[29, 19] > 0. and p[40, 19] == 1.
    np.testing.assert_array_equal(p[-1, 3:5], rows[20, 44+3*side:46+3*side])
    change = out['r_front_goal']-base
    assert not change[0].any() and change[1].any() and not change[40:].any()
    assert not np.delete(change.reshape(-1, 3, 4), side, axis=2).any()


def test_only_guard_and_two_leads_on_known_inputs(monkeypatch):
    cases = plans(vertical_trials(records()), compact=True)
    registered = trials(cases)
    assert len({c['name'] for c in registered}) == 15
    assert registered[::3] == recheck_pairs(cases)[1::2]

    def init(self, case, gait):
        assert case['r_robust_foothold'] == 'guard'
        self.gait = gait
        self.catch = SimpleNamespace(start=.20, floor=SimpleNamespace(control=rig()[0]))

    monkeypatch.setattr(front.FootholdRegression, '__init__', init)
    monkeypatch.setattr(front.FootholdRegression, 'step', lambda *_: None)
    for row in registered[:3]:
        agent = front.FrontRegression(row, SimpleNamespace(policy=SimpleNamespace()))
        agent.step(1, None)
        assert (agent.front is None) == (row['r_robust_foothold'] == 'guard')
    with pytest.raises(ValueError):
        front.FrontRegression(dict(registered[0], r_robust_foothold='pitch'), None)
