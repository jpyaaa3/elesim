"""World-frame reachability and continuity tests with synthetic inputs."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_foothold as reach
from workbench.research.experiments.go2_compound_regression import LEG
from workbench.research.experiments.go2_robust_foothold_trials import plans
from workbench.research.experiments.go2_robust_vertical_trials import vertical_trials
from workbench.tests.research.experiments.test_go2_robust_vertical import records, rig, step


def test_air_projects_xy_first_contact_retains_xy():
    hip = np.array([1., 2., .394])
    requested = hip+np.array([-.283, .111, -.382])
    radius = reach.hip_radius(-.83776)
    free = reach.project(hip, requested, radius, False)
    planted = reach.project(hip, requested, radius, True)
    assert .401 < radius < .403
    assert np.linalg.norm(free-hip) <= radius+1.e-12
    assert np.linalg.norm(planted-hip) <= radius+1.e-12
    assert free[2] == pytest.approx(requested[2])
    np.testing.assert_allclose(planted[:2], requested[:2])
    assert planted[2] > requested[2]+.10
    with pytest.raises(ValueError):
        reach.project(hip, hip+[1., 0., -.1], radius, True)


def test_touchdown_zero_horizontal_velocity():
    start, velocity, destination = np.array([0., 1.]), np.array([1., .2]), np.array([.1, 1.1])
    p0, v0 = reach.horizontal(0., start, velocity, destination)
    p1, v1 = reach.horizontal(.21, start, velocity, destination)
    np.testing.assert_array_equal([p0, v0], [start, velocity])
    np.testing.assert_allclose([p1, v1], [destination, np.zeros(2)])


def synthetic(side):
    control, sample = rig(side)
    curve = reach.Foothold()
    rot = Rotation.from_matrix(sample['rotation'])
    body = np.r_[sample['position'], rot.as_quat()[[3, 0, 1, 2]], .4, 0., 0.]
    rows = np.zeros((60, 59))
    for i, row in enumerate(rows):
        if i >= 20:
            sample['load'][[side, 3-side]] = [80., 60.]
            sample['feet'][3-side, 0] += .0001
        native, _ = step(control, sample, i)
        curve.command(.20+i*.01, sample['q'], sample['feet'], sample['load'], body,
                      control, native)
        row[1:4] = body[:3]
        row[4:7] = rot.as_euler('xyz', degrees=True)
        row[10:14] = sample['load']
        row[44:56] = sample['feet'].ravel()
    return curve.export(), control.export(), rows, control.bounds[:, LEG]


@pytest.mark.parametrize('side', [0, 1])
def test_latch_once_on_first_load_preserve_other_three_legs(side):
    trace, floor, rows, _ = synthetic(side)
    rec = trace['r_foothold_tick']
    assert not rec[:20, 2].any() and rec[20:, 2].all()
    pos = rows[20, 44:56].reshape(4, 3)[3-side, :2]
    np.testing.assert_array_equal(rec[20:, 3:5], np.tile(pos, (40, 1)))
    delta = trace['r_foothold_goal']-floor['r_vertical_axis'][:, 2]
    assert not delta[0].any() and not delta[-1].any()
    assert not np.delete(delta.reshape(-1, 3, 4), 3-side, axis=2).any()
    assert delta[:, 3-side::4].any()


def test_foothold_only_on_selected_exposed_pairs(monkeypatch):
    original = vertical_trials(records())
    saved = deepcopy(original)
    compact = plans(original, compact=True)
    assert len(compact) == 10 and original == saved
    assert len(plans(original, compact=False)) == 16
    assert [c['name'][-3:] for c in compact if c['r_robust_foothold'] == 'zero'] == ['138', '000']

    def setup(self, case, gait):
        self.case, self.gait = case, gait
        self.vertical = None if case['r_robust_vertical'] == 'zero' else SimpleNamespace(start=.20)

    monkeypatch.setattr(reach.VerticalRegression, '__init__', setup)
    monkeypatch.setattr(reach.VerticalRegression, 'step', lambda *_: None)
    for case in compact[:2]:
        runner = reach.FootholdRegression(case, SimpleNamespace(policy=SimpleNamespace()))
        runner.step(0, None)
        assert (runner.catch is None) == (case['r_robust_foothold'] == 'zero')
        with pytest.raises(ValueError):
            reach.FootholdRegression(dict(case, r_robust_vertical='floor'), None)


@pytest.mark.parametrize('side', [0, 1])
def test_rear_return_requires_fresh_replacement_diagonal(side):
    curve, sample = rig(side)
    curve.recheck_support = True
    for i in range(64):
        if i >= 20:
            sample['load'][[side, 3-side]] = 60.
        if i >= 40:
            sample['load'][[1-side, 2+side]] = [60., 9.9 if i < 45 or i == 48 else 10.]
        _, hold = step(curve, sample, i)
        assert hold == (i >= 59)
    blend = curve.export()['r_vertical_tick'][:, 10]
    assert not blend[:46].any()
    assert 0. < blend[46] < blend[47] == blend[48] == blend[49] < blend[50]
    assert blend[58] < 1. == blend[59]


def test_recheck_retains_control_and_replaces_only_release_rule():
    from workbench.research.experiments.go2_robust_foothold_trials import recheck_pairs

    original = plans(vertical_trials(records()), compact=True)
    saved = deepcopy(original)
    pairs = recheck_pairs(original)
    assert original == saved and len(pairs) == 10
    assert [c['name'][-3:] for c in pairs[::2]] == ['138', '150', '009', '041', '000']
    for off, on in zip(pairs[::2], pairs[1::2], strict=True):
        assert off in original and off['r_robust_foothold'] == 'reach'
        assert on == dict(off, r_robust_foothold='guard',
                          name=off['name'].replace('-reach-', '-guard-'))


@pytest.mark.parametrize('side', [0, 1])
def test_relief_never_lifts_or_commands_the_incoming_rear(side):
    curve, sample = rig(side)
    reach.configure_guard(curve, 'damp')
    relief = curve.relief
    assert curve.recheck_support
    step(curve, sample, 0)
    pos = sample['position'].copy()
    goal = np.full(4, -.03)
    load = np.full(4, 220.)
    rot = Rotation.from_euler('y', .05).as_matrix()
    out = relief.adjust(rot, pos+[0, 0, .01], load, load, goal, curve)
    np.testing.assert_allclose(out[[0, 1, 2+side]], goal[[0, 1, 2+side]]+.008)
    assert out[3-side] == goal[3-side]
    for prev in (np.zeros(4), load):
        if prev.any():
            curve.ready = .41
        np.testing.assert_array_equal(
            relief.adjust(rot, pos, load, prev, goal, curve), goal)


def test_pressure_registration_keeps_guard_and_never_alters_exposed_cases():
    from workbench.research.experiments.go2_robust_foothold_trials import pressure_cases, recheck_pairs

    cases = plans(vertical_trials(records()), compact=True)
    saved = deepcopy(cases)
    result = pressure_cases(cases)
    assert cases == saved and len(result) == 15
    assert result[::3] == recheck_pairs(cases)[1::2]
    for i, role in enumerate(('guard', 'rear', 'damp')):
        for row in result[i::3]:
            assert row['r_robust_foothold'] == role
