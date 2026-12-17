"""Regression checks for the packaged D100 grid, without Genesis."""
from pathlib import Path
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(not shutil.which('node'), reason='Pilot mapper needs Node.js')
def test_grid_covers_all_weights_and_round_trips_anchors():
    from elesim_pilot.reconstruction.hug import HugModel
    from workbench.research.experiments.mobile_manipulation.d100_grid import grid

    model = HugModel(Path(__file__).resolve().parents[4] / 'payload/data/policies/hug-d100')
    cases = grid(model, 8)
    primary = [r for r in cases if r['rank'] == 0]
    assert len(primary) == 45
    assert len({tuple(r['xy_mm']) for r in cases}) == len(cases)
    for r in cases:
        first = primary[r['point'] - 1]
        assert r['mu_min'] >= first['mu_min']
        assert r['weights'] == first['weights']
        np.testing.assert_array_equal(model.commands(r), model.commands(first))
    for index, anchor in enumerate(model.meta['anchors']):
        row, = [r for r in primary if r['weights'][index] == 1.]
        np.testing.assert_allclose(row['xy_mm'], anchor['xy_mm'], atol=1e-7)
        np.testing.assert_array_equal(model.commands(row)[:model.paths.shape[1]], model.paths[index])


def test_incomplete_run_cannot_shrink_denominator(tmp_path):
    import json
    from workbench.research.experiments.mobile_manipulation.d100_grid import summarize

    (tmp_path / 'cases.json').write_text(json.dumps({'cases': [{'point': 1}]}))
    (tmp_path / 'run.log').write_text('RESULT []\n')
    with pytest.raises(ValueError, match='shorter'):
        summarize(tmp_path)
    assert not (tmp_path / 'results.json').exists()
    assert not (tmp_path / 'results.csv').exists()


def test_offsets_keep_command_and_use_solver_axes():
    from workbench.research.experiments.mobile_manipulation.d100_offsets import placements

    cases = [dict(rank=k, xy_mm=[3., 4.]) for k in (1, 0)]
    rows, source = placements(cases)
    assert source == [1]*97
    assert len({(r['radius_mm'],r['angle_deg']) for r in rows}) == 97
    np.testing.assert_allclose(rows[1]['actual_xy_mm'], [5., 4.])
    np.testing.assert_allclose(rows[5]['actual_xy_mm'], [3., 6.])
    for row in rows:
        assert row['xy_mm'] == [3., 4.]
        assert np.linalg.norm(np.subtract(row['actual_xy_mm'],row['xy_mm'])) == pytest.approx(row['radius_mm'])


def test_later_success_does_not_fill_a_failed_ring():
    from workbench.research.analysis.d100_tolerance import prefix
    assert prefix([True, True, False, True, True, True]) == 5
    assert prefix([False]*6) == 0
    assert prefix([True]*6) == 30


def test_free_body_shadow_agrees_with_pilot_and_freezes():
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from elesim_pilot.mobile_manipulation.base_planner import solver_xy
    from workbench.research.experiments.mobile_manipulation.d100_body import BodyMonitor

    node = np.eye(4)
    node[:3,3] = [.2,0,.1]
    p = np.array([[0.,0.,.3]])
    r = Rotation.from_euler('xyz', [[.02,.03,.1]]).as_matrix()
    rows = [dict(xy_mm=[-120.,270.])]
    monitor = BodyMonitor((p,r), node, rows, 144.5)
    target = SimpleNamespace(origin=np.r_[monitor.axis[0],.55], axis=np.array([0.,0.,1.]))
    for tick, degrees in enumerate([0.,.49,.51,1.,2.]):
        now = r @ Rotation.from_euler('z', degrees, degrees=True).as_matrix()
        monitor.sample(tick, (p,now), np.array([tick < 4]))
        frame = np.eye(4)
        frame[:3,:3], frame[:3,3] = now[0], p[0]
        drift = np.linalg.norm(solver_xy(target,frame@node)-rows[0]['xy_mm'])
        if tick < 4:
            assert monitor.peak[0,2] == pytest.approx(drift)
    monitor.report(rows)
    assert rows[0]['body_stop_tick'] == 2
    assert rows[0]['peak_rotation_deg'] == pytest.approx(1.)
    assert rows[0]['stop_rotation_deg'] == pytest.approx(.51)


def test_shadow_stop_separates_drift_and_translation():
    from scipy.spatial.transform import Rotation
    from workbench.research.experiments.mobile_manipulation.d100_body import BodyMonitor

    node = np.eye(4)
    node[0,3] = .5
    p = np.zeros((2,3))
    r = np.tile(np.eye(3), (2,1,1))
    rows = [dict(xy_mm=[0.,300.]) for _ in range(2)]
    m = BodyMonitor((p,r), node, rows, 144.5)
    m.sample(0, (p,r), np.ones(2, bool))
    assert m.first.tolist() == [-1,-1]
    m.sample(1, (np.array([[0.,0.,.0031],[0.,0.,0.]]),
                 Rotation.from_euler('z', [0.,.45], degrees=True).as_matrix()), np.ones(2,bool))
    m.report(rows)
    assert m.first.tolist() == [1,1]
    assert rows[0]['stop_translation_mm'] == pytest.approx(3.1)
    assert rows[0]['stop_drift_mm'] == pytest.approx(0.)
    assert rows[1]['stop_rotation_deg'] < .5
    assert rows[1]['stop_drift_mm'] > 4.
