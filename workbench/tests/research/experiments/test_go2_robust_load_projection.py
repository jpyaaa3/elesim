"""Independent foot gradients, support geometry and matched W branch checks."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_load_projection as project
from workbench.research.experiments.go2_robust_foothold import feet_of
from workbench.research.experiments.go2_robust_foothold_trials import plans, recheck_pairs
from workbench.research.experiments.go2_robust_load_projection_trials import trials
from workbench.research.experiments.go2_robust_vertical_trials import vertical_trials
from workbench.tests.research.experiments.test_go2_robust_vertical import records


def test_projection_uses_exposed_guard_pairs():
    bases = plans(vertical_trials(records()), compact=True)
    result = trials(bases)
    assert result[::3] == recheck_pairs(bases)[1::2]
    assert len(result) == len({r['name'] for r in result}) == 15
    for a, b, c in zip(result[::3], result[1::3], result[2::3], strict=True):
        for row, role in ((b, 'total'), (c, 'pitch')):
            assert row == dict(a, name=a['name'].replace('-guard-', f'-{role}-'),
                               r_robust_foothold=role)


def test_gradient_includes_distal_offset_under_roll_and_pitch():
    q = np.repeat([.13, .6, -1.25], 4)
    up = Rotation.from_euler('xyz', [.12, .09, .3]).as_matrix()[2]
    gradient = project.vertical_jacobian(q, up)
    for k, step in enumerate(1.e-6*np.eye(12)):
        exact = ((feet_of(q+step)-feet_of(q-step))@up)[k % 4]/2.e-6
        assert gradient.ravel()[k] == pytest.approx(exact, abs=1.e-9)


@pytest.mark.parametrize('direction', [1, -1])
def test_moment_projection_clips_worsening_roll_and_preserves_total(direction):
    x = np.array([.18, -.18])
    y = np.array([.15, -.15])*direction
    cap = np.array([[-22., -22.], [22., 22.]])
    a = project.allocate(0., -6., x, y, cap, direction)
    assert a.sum() == pytest.approx(0.)
    assert -x@a < 0.
    assert y@a == pytest.approx(2.*direction)
    b = project.allocate(-50., 0., x, y, cap, direction)
    assert b.sum() == pytest.approx(-44., abs=.02)
    assert np.all(b >= -22.)
    assert not project.allocate(-5., -1., x*.1, y, cap, direction).any()


def test_saturated_motor_and_zero_load_block_demands():
    z = np.zeros((3, 2))
    bounds = np.stack([z-1., z+1.])
    limits = project.capacity(np.array([50., 10.]), z+1., z, bounds, z+90., z+23.5,
                              z-23.5, z+23.5, z, z)
    np.testing.assert_array_equal(limits[0], 0.)
    np.testing.assert_allclose(limits[1], .45)
    with pytest.raises(ValueError):
        project.reference(np.zeros((95, 3)))


def test_guard_worker_retains_reference_and_stops_sampling_at_release(monkeypatch):
    def setup(self, case, gait):
        assert case['r_robust_foothold'] == 'guard'
        self.gait, self.catch, self.start_heading = gait, None, .1

    monkeypatch.setattr(project.FootholdRegression, '__init__', setup)
    monkeypatch.setattr(project.FootholdRegression, 'step', lambda *_: None)
    gait = SimpleNamespace(phase='walk', policy=SimpleNamespace())
    sample = SimpleNamespace(loads=np.full((1, 4), 50.), feet=np.zeros((1, 4, 3)),
                             pos=np.zeros((1, 3)))
    runner = project.ProjectionRegression(dict(r_robust_foothold='pitch'), gait)
    for i in range(96):
        runner.step(i, sample)
    gait.phase = 'brake'
    sample.loads[:] = 0.
    runner.catch = SimpleNamespace(start=.20)
    runner.step(96, sample)
    np.testing.assert_allclose(runner.projection.ref, [200., 0., 0.])
    assert runner.projection is gait.policy.stand
