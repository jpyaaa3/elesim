"""Paired tolerance data, whole-policy holdout and honest empirical support."""
import json

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import tolerance as tol
from workbench.research.experiments.hug_diameter.viewer import _trial


def _result(index, free=False):
    results = []
    for r in index['rows']:
        if r.get('lane') is None:
            continue
        ok = r.get('radius_mm', 0) < 20 and r['point'] != 5
        abort = free and r['point'] % 2 == 0
        results.append(dict(index=r['lane'], diameter_mm=index['diameter_mm'], xy_mm=r['xy_mm'],
                            measured_xy_mm=r.get('measured_xy_mm', r['xy_mm']),
                            success=ok, reason='success' if ok else 'timeout', hold_s=5. if ok else 1.,
                            lift=ok, grasp=True, would_abort=abort, body_stop_tick=55 if abort else -1))
    return dict(schema='hug-diameter-replay-v1', input_sha256=index['input_sha256'], free=free,
                settings=dict(hold_duration_s=5.), diameter_mm=index['diameter_mm'], mass_kg=.3,
                height_m=1.1, urdf_sha256='model', policy_sha256='policy', dt_s=.01,
                substeps=4, genesis_version='1.4.5', rows=results[::-1])


def _input(base, d, n):
    q = np.tile([-.12, 0., -.59, .59], (n, 2001, 1))
    rows = []
    for i in range(n):
        q[i, 1:, 1] = (i+1)*.0002
        rows.append(dict(point=i+1, lane=i, rank=0, method='chart', split='test',
                         weights=[i/n, 1-i/n, 0.], q_deg=[-50., -150.],
                         xy_mm=[-d/2-55.-i, 210.+i*3]))
    rows.append(dict(point=99, rank=0, method='chart', unsupported='no_contact_solution'))
    tol.write_batch(base, f'd{d}', d, rows, q)
    index, result = base/f'd{d}.json', base/f'r{d}.json'
    tol.write(result, _result(tol.read(index)))
    return index, result


def _clearances(xy, diameter, kernel):
    return [dict(blocked=-x-diameter/2 <= 44., minimum_gap_mm=-x-diameter/2-43.,
                 required_clearance_mm=1., housing_gap_mm=200.) for x, _ in xy]


def test_seven_batches_reuse_commands_and_keep_body_stop_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(tol, 'clearances', _clearances)
    sources = [_input(tmp_path, d, 10) for d in (110, 125, 140)]
    output = tmp_path/'run'
    manifest = tol.plan(output, nominal=sources, method='chart', budget=175)
    assert len(manifest['batches']) == 7
    assert all(s['excluded'] == [dict(point=99, reason='no_contact_solution')] for s in manifest['sources'])
    errors = set()
    for key, spec in manifest['batches'].items():
        assert spec['physical'] == 175
        errors.update(spec['errors_mm'])
        index = tol.read(output/f'{key}.json')
        with np.load(output/f'{key}.npz', allow_pickle=False) as batch:
            assert float(batch['diameter_mm']) == spec['actual_mm']
            commands, actual, measured = batch['commands'], batch['xy_mm'], batch['measured_xy_mm']
            assert {r['angle_deg'] for r in index['rows']} == {None, *tol.ANGLES}
            for row in index['rows']:
                assert row['diameter_error_mm'] == spec['actual_mm']-row['estimated_diameter_mm']
                assert (row['model_split'] == 'holdout') == (row['point'] in manifest['heldout_points'])
                if row['model_split'] == 'holdout':
                    assert row['probe'] in ('centre', 'heldout')
                if 'lane' not in row:
                    assert row['unsupported'] == 'preparation'
                    continue
                lane = row['lane']
                np.testing.assert_allclose(actual[lane]-measured[lane], row['delta_xy_mm'], atol=1e-12)
                assert commands[lane, 12, 1] == pytest.approx(row['point']*.0002)
        for mode in tol.MODES:
            (output/mode).mkdir(exist_ok=True)
            tol.write(output/mode/f'{key}.json', _result(index, mode == 'free'))
    assert errors == set(tol.ERRORS)
    summary = tol.report(output)
    fixed, free = summary['by_body']
    assert fixed['success'] == free['success'] > 0
    assert fixed['would_abort'] == 0 and free['would_abort'] > 0
    assert fixed['blocked'] == free['blocked'] > 0
    assert free['success_without_abort'] < free['success']
    assert {r['error_type'] for r in summary['by_error_type']} == {'control', 'xy', 'diameter', 'both'}
    assert sum(t['count'] for t in summary['paired']) == 7*175
    assert 0 < summary['validation']['free']['predicted'] <= summary['validation']['free']['eligible']
    rows = tol.read(output/'rows.json')
    assert all(_trial(r)['split'] == 'tolerance' for r in rows)
    model = tol.Model.load(output/'model.json')
    for group in model.data['groups']:
        assert not {r[4] for r in group['train']}.intersection(manifest['heldout_points'])
    d = tol.read(output/'capture.json')
    assert len(d['rows']) == 2*10*9
    assert all(len(r['physical_mm']) == 16 for r in d['rows'])
    with pytest.raises(FileExistsError):
        tol.plan(output, nominal=sources, method='chart', budget=175)


def test_invalid_inputs_and_join_keys_are_rejected(tmp_path):
    index, result = _input(tmp_path, 125, 4)
    report = tol.read(result)
    plan = tol.read(index)
    profile = tol._profile(report)
    with pytest.raises(ValueError, match='profile'):
        tol._verify(plan, report, True, profile)
    report['rows'][0]['body_stop_tick'] = 1
    with pytest.raises(ValueError, match='stop'):
        tol._verify(plan, report, False, profile)
    report['rows'][0]['index'] = 0
    with pytest.raises(ValueError, match='duplicate'):
        tol._verify(plan, report, False, profile)
    with pytest.raises(ValueError, match='source'):
        tol.plan(tmp_path/'impossible', nominal=[(index, result)], method='chart', actual=[144])
    index.with_suffix('.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash'):
        tol.plan(tmp_path/'bad', nominal=[(index, result)], method='chart', actual=[125])


def test_adaptive_selection_is_invariant_to_heldout_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(tol, 'clearances', _clearances)
    sources, _, _ = tol._sources([_input(tmp_path, 125, 12)], 'chart', '')
    heldout = {2, 5}
    rows, _, counts = tol._select(sources, heldout, 127, 220, '', 42)
    for s in sources:
        if s.point in heldout:
            s.success = not s.success
    repeated, _, _ = tol._select(sources, heldout, 127, 220, '', 42)
    assert repeated == rows
    assert counts['probes']['boundary'] > 0
    assert not any(r['point'] in heldout and r['probe'] == 'boundary' for r in rows)


def _rows():
    for i in range(5):
        for angle, shift in [(None, [0., 0.]), (0., [10., 0.]), (90., [0., 10.]),
                             (180., [-10., 0.]), (270., [0., -10.])]:
            centre = [-140.+i, 200.+i]
            yield dict(point=i, method='chart', source_lane=i, free=True,
                       model_split='holdout' if i == 0 else 'train', success=i >= 1, would_abort=i in (1, 2),
                       measured_xy_mm=centre, xy_mm=np.add(centre, shift).tolist(), delta_xy_mm=shift,
                       radius_mm=0 if angle is None else 10, angle_deg=angle, approach_margin_mm=15.,
                       diameter_mm=127, estimated_diameter_mm=125, diameter_error_mm=2, reason='success')


def test_no_holdout_outcomes_in_model_and_no_extrapolation():
    rows = list(_rows())
    model = tol.Model.fit(rows, 'chart')
    for r in rows:
        if r['model_split'] == 'holdout':
            r.update(success=True, would_abort=True)
    assert json.dumps(tol.Model.fit(rows, 'chart').data) == json.dumps(model.data)
    exact = model.predict(-140., 200., 125, 1., 1., 2, free=True)
    assert exact['supported'] and exact['policies'] == 4 and exact['p_success'] == pytest.approx(1.)
    assert 0 < exact['p_success_without_abort'] < exact['p_success']
    assert not model.predict(-140., 200., 125, 0., 0., 2)['supported']
    assert not model.predict(-140., 200., 125, 0., 0., -2, free=True)['supported']
    assert not model.predict(-141., 200., 125, 1., 1., 2, free=True)['supported']
    assert not model.predict(-140., 200., 125, 8., 8., 2, free=True)['supported']
    with pytest.raises(ValueError, match='finite'):
        model.predict(-140., np.nan, 125, 0., 0., 2, free=True)


def test_verified_prefix_never_bridges_holes_and_marks_body_abort():
    rows = [r for r in _rows() if r['point'] == 1]
    centre = rows[0]
    rows.append(dict(centre, radius_mm=2, angle_deg=0.))
    item, = tol._capture(rows)['rows']
    assert item['physical_mm'][0] == [2, 'unmeasured']
    assert item['physical_mm'][1] == [0, 'unmeasured']
    assert item['without_abort_mm'][0] == [None, 'would_abort']
