"""Paired release-independent fixtures for the measured outcome exporter."""
import json

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import outcomes, viewer
from workbench.research.experiments.hug_diameter.reuse import write_batch


def _pair(directory, d=125, *, free=False):
    rows, replay = [], []
    for method, successes in [('chart', [1, 2, 3]), ('nearest', [2, 4]), ('same_q', [])]:
        for point in range(1, 6):
            xy = [-120. + point, 200. + point]
            r = dict(diameter_mm=d, rank=int(point == 5), split='test', method=method,
                     point=point, q_deg=[-48., -140.], feature='side', root=-1,
                     preparation_passed=True, xy_mm=xy)
            rows.append(r)
            if method == 'same_q':
                r.update(unsupported='outside_lower_triangle')
                continue
            r['lane'] = len(replay)
            ok = point in successes
            stopped = free and point == 1
            replay.append(dict(index=r['lane'], xy_mm=xy, measured_xy_mm=xy, diameter_mm=d,
                               success=ok, reason='success' if ok else 'physical_fault',
                               grasp=True, lift=ok, hold_s=5. if ok else 0., best_hold_s=5. if ok else 0.,
                               first_contact_link='node2', first_proximal_tick=1, first_distal_tick=point,
                               grasp_tick=25, clearance_tick=24 if ok else None, duration_s=8. + point,
                               final_xyz_m=[.1, -.2, .6], final_quat_wxyz=[-1., 0., -1., 0.],
                               motor_travel_deg=[240., 320., 180., 340.], max_hold_slip_mm=3. if ok else 0.,
                               would_abort=stopped, body_stop_tick=3 if stopped else -1,
                               joint_fault_flags=dict(spread2=not ok)))
    name = f'd{d}-{free}'
    write_batch(directory, name, d, rows, np.zeros((len(replay), 2001, 4)))
    index = directory/f'{name}.json'
    result = directory/f'{name}-result.json'
    report = dict(schema='hug-diameter-replay-v1', diameter_mm=d, rows=replay[::-1], free=free,
                  policy_sha256='p', urdf_sha256='m', genesis_version='1.4.5', seed=71,
                  mass_kg=.3, height_m=1.1, dt_s=.01, substeps=4, settings=dict(hold_duration_s=5),
                  input_sha256=outcomes.read(index)['input_sha256'])
    result.write_text(json.dumps(report))
    return index, result


def test_physical_and_unsupported_separate_with_paired_coverage(tmp_path):
    pair = _pair(tmp_path)
    dst = tmp_path/'report'
    out = outcomes.report([pair], dst)
    assert out == outcomes.read(dst/'summary.json')
    rows = outcomes.read(dst/'rows.json')
    assert len(rows) == 15 and all(viewer._trial(row)['split'] == 'test' for row in rows)
    assert out['sources'][0]['commands_checked']
    primary = {g['method']: g for g in out['groups'] if g['rank'] == 0}
    chart = primary['chart']
    assert (chart['selected'], chart['grasp'], chart['lift'], chart['success']) == (4, 4, 3, 3)
    assert chart['faults'] == {'spread2': 1}
    assert chart['first_contact_link'] == {'node2': 4}
    assert chart['proximal_vs_distal'] == {'tie': 1, 'first_before_second': 3}
    assert chart['grasp_vs_clearance'] == {'second_before_first': 3, 'first_only': 1}
    stats = chart['distributions']
    assert stats['clearance_tick']['n'] == 3 and stats['clearance_minus_grasp_ticks']['median'] == -1
    assert stats['final_tilt_deg']['median'] == pytest.approx(90.)
    assert stats['max_hold_slip_mm']['n'] == 3 and stats['max_hold_slip_mm']['min'] == 3
    assert stats['motor_travel_deg']['max'] == [240., 320., 180., 340.]
    assert chart['physical_success']['mean'] == .75 and chart['lift_rate'] == .75
    assert primary['same_q']['physical_success']['mean'] is None
    assert primary['same_q']['geometry_valid'] == 4
    assert primary['same_q']['physical_failures'] == 0 and primary['same_q']['unsupported'] == 4
    comparisons = [(p['a'], p['b'], p) for p in out['paired'] if p['rank'] == 0]
    assert len(comparisons) == 3
    for a, b, paired in comparisons:
        if b == 'same_q':
            assert paired['excluded'] == {'a_only_supported': 4}
            assert paired['paired'] == 0 and paired['difference_a_minus_b']['mean'] is None
        else:
            assert (a, b) == ('chart', 'nearest') and paired['paired'] == 4
            assert paired['both_success'] == 1 and paired['both_failure'] == 0
            assert paired['a_only_success'] == 2 and paired['b_only_success'] == 1
            assert paired['difference_a_minus_b']['mean'] == .25
    with pytest.raises(FileExistsError):
        outcomes.report([pair], dst)


def test_cli_partitions_body_and_preserves_shadow_stop(tmp_path):
    fixed, free = _pair(tmp_path), _pair(tmp_path, free=True)
    dst = tmp_path/'out'
    outcomes.main(['--pair', *map(str, fixed), '--pair', *map(str, free), '--output', str(dst)])
    out = outcomes.read(dst/'summary.json')
    assert len(out['groups']) == 12
    for g in out['groups']:
        if g['rank'] == 0 and g['method'] == 'chart':
            assert g['success'] == 3 and g['would_abort'] == int(g['free'])
            assert g['success_without_abort'] == 3 - int(g['free'])


def test_different_centres_are_not_paired_even_when_ids_agree(tmp_path):
    index, replay = _pair(tmp_path)
    spec, actual = outcomes.read(index), outcomes.read(replay)
    source = next(r for r in spec['rows'] if r['point'] == 1 and r['method'] == 'nearest')
    result = next(r for r in actual['rows'] if r['index'] == source['lane'])
    for xy in [source['xy_mm'], result['xy_mm'], result['measured_xy_mm']]:
        xy[0] -= 1
    index.write_text(json.dumps(spec))
    replay.write_text(json.dumps(actual))
    with pytest.raises(ValueError, match='centres'):
        outcomes.report([(index, replay)], tmp_path/'out')
    # A transported pair of JSON files can still be analysed without its NPZ.
    index.with_suffix('.npz').rename(tmp_path/'commands.npz')
    out = outcomes.report([(index, replay)], tmp_path/'out')
    assert not out['sources'][0]['commands_checked']
    pair = next(p for p in out['paired'] if not p['rank'] and p['b'] == 'nearest')
    assert pair['paired'] == 3 and pair['excluded'] == {'different_xy': 1}


def test_resampling_keeps_offsets_clustered_and_handles_degenerate_data():
    result = outcomes._estimate([1, 1, 2], [1, 1, 0], 71, 500)
    assert result['n'] == 3 and result['points'] == 2 and result['mean'] == pytest.approx(2/3)
    assert result['bootstrap95'] == [0., 1.]
    assert outcomes._estimate([1, 1], [0, 1], 71, 500)['bootstrap95'] is None
    assert outcomes._estimate([1, 2], [1, 1], 71, 500)['bootstrap95'] == [1., 1.]
    assert outcomes._estimate([2, 1, 1], [0, 1, 1], 71, 500) == result


def test_reject_duplicate_trials_bad_profiles_or_changed_identity(tmp_path):
    a, b = _pair(tmp_path), _pair(tmp_path, 135)
    target = tmp_path/'report'
    with pytest.raises(ValueError, match='Duplicate'):
        outcomes.report([a, a], target)
    replay = outcomes.read(b[1])
    for change in [dict(urdf_sha256='altered'), dict(seed=42), dict(input_sha256='changed'),
                   dict(rows=replay['rows'][:-1])]:
        b[1].write_text(json.dumps(dict(replay, **change)))
        with pytest.raises(ValueError):
            outcomes.report([a, b], target)
    assert not target.exists()
