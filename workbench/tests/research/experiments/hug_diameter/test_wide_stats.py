"""Per-diameter statistics preserve replay identity and signed error design."""
import csv
from hashlib import sha256
import json
import math

import pytest

from workbench.research.experiments.hug_diameter import wide_stats as stats


def row(lane, *, mode='fixed', d=100, p=1, dd=0, angle=0, radius=0, result='pass', **changes):
    x, y = -100.+p, 200.
    dx = radius*math.cos(math.radians(angle))
    dy = radius*math.sin(math.radians(angle))
    ok = result != 'fail'
    item = dict(key=mode+'-batch', lane=lane, method='wide', family='d100', free=mode != 'fixed',
                planted=mode == 'guarded', split='tolerance' if dd or radius else 'nominal',
                diameter_mm=d, estimated_diameter_mm=d-dd, dx=dx, dy=dy, dD=dd,
                direction=angle, radius=radius, q_deg=[-20., -150.], feature='tip', root=1,
                weights=[1., 0., 0.], xy_mm=[x+dx, y+dy], measured_xy_mm=[x, y], point=p, rank=0,
                commands_sha256='a'*64, legacy_success=ok, success=ok, grasp=True, lift=True,
                would_abort=result == 'stop', initial_overlap=result == 'overlap',
                reason='success' if ok else 'timeout', accepted=ok and result!='stop',
                capture=result=='pass', peak_translation_mm=2., peak_rotation_deg=.1,
                peak_drift_mm=1., joint_fault=False, fault_links=[])
    return dict(item, **changes)


def test_methods_views_are_not_additional_lanes():
    controls = [row(1, aliases=['d100','phase','brace']),
                row(2, split='control', method='d150', commands_sha256='b'*64, result='fail'),
                row(None, split='control', method='relief', success=None, capture=None, reason='no_bend')]
    c = stats.Cohorts(controls)
    assert len(c.lanes) == 2
    methods = {v['method']: v for v in c.comparisons(100)}
    for name in ('phase','brace','d100'):
        m = methods[name]
        assert m['via_alias'] == m['same_command'] == m['both'] == m['tested'] == 1
        assert m['requested'] == 1 and m['missing'] == 44
    assert methods['wide']['via_alias'] == 0
    assert methods['d150']['left_only'] == 1
    assert methods['base']['outside'] == 45 and methods['base']['missing'] == 0
    assert methods['relief']['unsupported'] == 1 and methods['relief']['tested'] == 0
    assert 'no_bend' in methods['relief']['unsupported_reasons']
    assert {r['reason'] for r in c.rejected()} == {'timeout_hold','unsupported'}


def test_identity_and_exclusion_checks():
    with pytest.raises(ValueError, match='Reused replay'):
        stats.Cohorts([row(0), row(0, split='control', method='phase')])
    with pytest.raises(ValueError, match='Changed command'):
        stats.Cohorts([row(0), row(0, mode='off', commands_sha256='f'*64)])
    with pytest.raises(ValueError, match='Changed target'):
        stats.Cohorts([row(0), row(1, split='control', method='d100', root=-1)])
    with pytest.raises(ValueError, match='Duplicate or out-of-domain'):
        stats.Cohorts([row(0, aliases=['d100']), row(1, split='control', method='d100')])
    assert stats.failure(row(0, result='fail', reason='physical_fault', joint_fault=True)) == 'joint_fault'
    fault = stats.Cohorts([row(0, result='fail', reason='physical_fault', fault_links=['housing','cylinder'])])
    assert fault.rejected()[0]['links'] == 'cylinder + housing'


def test_prefix_and_signed_actual_diameter():
    rows = []
    for m in ('fixed','guarded'):
        rows.append(row(0, mode=m))
        for angle in stats.DIRECTIONS:
            for r in stats.RADII:
                overlapping = m == 'guarded' and angle == 270 and r == 5
                rows.append(row(len(rows), mode=m, angle=angle, radius=r,
                                result='overlap' if overlapping else 'pass'))
        rows.append(row(len(rows), mode=m, dd=2))
        rows.append(row(len(rows), mode=m, dd=-2, result='stop'))
        rows.append(row(len(rows), mode=m, dd=-2, radius=2))
    c = stats.Cohorts(rows)
    errors = list(stats._errors(c.study, 100))
    directions = list(stats._directions(c.study, 100))
    r = stats._tolerance(errors, directions)
    assert r['weakest_mm'] == 2 and r['weakest_directions_deg'] == '270'
    assert r['valid_origins'] == 1 and r['complete_directions'] == 8
    assert r['robust_2mm'] == 1 and r['robust_5mm'] == 0
    assert r['admitted_xy_tested'] == 40 and r['admitted_xy_gap_clear'] == 39
    assert r['admitted_xy_capture'] == 39 and r['parking_prefix'] == 37
    assert r['diameter_pos2_capture'] == 1 and r['diameter_neg2_capture'] == 0
    assert r['combined_neg2_capture'] == 1
    assert all(v['estimated_diameter_mm'] == 100 - v['dD'] for v in errors)


def test_blind_is_independent_and_ranked():
    records = [row(i, mode=m, d=83.424, p=101, rank=i, split='blind', probe=tag,
                   xy_mm=[-40., 180.+i], measured_xy_mm=[-40., 180.+i],
                   result='pass' if m == 'fixed' or not i else 'fail')
               for m in ('fixed','guarded') for i, tag in enumerate(('interior','alternate'))]
    c = stats.Cohorts(records)
    all_rows, *strata = stats._blind(c)
    assert c.study is None and not c.methods
    assert all_rows['paired'] == all_rows['requested'] == 2
    assert all_rows['alternate'] == all_rows['both'] == 1
    assert all_rows['unique_xy'] == 2 and all_rows['distinct_commands'] == 1
    assert len(strata) == 2 and sum(s['requested'] for s in strata) == 2
    assert all(v['tested'] == 0 for v in stats._errors(c.study, 50))
    assert sum(v['outside'] for v in stats._errors(c.study, 50) if v['condition']=='admitted') == 40
    with pytest.raises(ValueError, match='Changed target'):
        stats.Cohorts([*records[:-1], dict(records[-1], probe='different')])


def test_uses_bound_catalogue_when_present(tmp_path):
    directory = tmp_path/'library'
    directory.mkdir()
    meta = directory/'d100.json'
    source = dict(strategy='edge', references=[dict(id='a', diameter_mm=100)])
    meta.write_text(json.dumps(dict(rows=[dict(row(0), provenance=source)])))
    (directory/'index.json').write_text(json.dumps(dict(layers={'100':dict(meta_sha256=stats.digest(meta))})))
    result = stats._references(tmp_path, 100, {1:row(0)})
    assert result['reference_n'] == 1 and result['strategy'] == 'edge'
    assert result['reference_source'] == 'library'
    with pytest.raises(ValueError, match='Catalogue command'):
        stats._references(tmp_path, 100, {1:row(0, commands_sha256='f'*64)})
    meta.write_text('{}')
    with pytest.raises(ValueError, match='Changed catalogue'):
        stats._references(tmp_path, 100, {1:row(0)})


@pytest.mark.parametrize('family,kind', [('gravity_release','geometry'), ('intercept','150'),
                                         ('upright_transfer','optimized'), ('upright_regrasp','optimized'),
                                         ('closure_pocket','optimized')])
def test_distinguish_fitted_coefficients_from_imported_trajectories(tmp_path, family, kind):
    result = stats._references(tmp_path, 225, {1:row(0, d=225, family=family)})
    assert result['reference_d'] == kind
    assert result['extra'] == 0 and result['reference_n'] == int(kind == '150')


def test_report_joins_by_passed_ids_and_preserves_source(tmp_path, monkeypatch):
    geometry = tmp_path/'geometry'
    geometry.mkdir()
    layers = []
    for d in (*stats.fig.DIAMETERS,101):
        layers.append(dict(diameter_mm=d, q_valid_deg2=3, q_chart_deg2=2, lattice=dict(roots=45)))
        grid = [dict(point=p, q_deg=row(p)['q_deg'], solutions=[row(p, p=p)]) for p in range(1, 46)]
        (geometry/f'lattice-{d}.json').write_text(json.dumps(dict(lattice=grid)))
    (geometry/'summary.json').write_text(json.dumps(dict(slices=layers)))

    def fake(root, d, ids, *, prior):
        return dict(step_mm=1, geo_mm2=99, chart_mm2=77, rank0_mm2=60, switch_mm2=2,
                    hole_mm2=0, extra_mm2=15, ambiguous_mm2=2, unsampled_cells=4,
                    support_mm2=len(ids), all_pass_mm2=len(ids)+2, unknown_mm2=77-len(ids))

    monkeypatch.setattr(stats.wide_area, 'estimate', fake)
    records = [row(p, p=p, mode=m, result='fail' if p == i else 'pass')
               for i, m in enumerate(('fixed','guarded','off'), 1) for p in range(1,46)]
    records += [row(p, p=p, mode=m, d=101, key=m+'-boundary', split='boundary')
                for m in ('fixed','guarded') for p in range(1,46)]
    source = tmp_path/'records.json'
    initial = json.dumps(records)
    source.write_text(initial)
    folder = tmp_path/'report'
    arguments = dict(measurements=source, output=folder)
    s = stats.generate(tmp_path, **arguments)
    assert s['nominal']['both'] == 43 and s['distinct_replay_lanes'] == 225
    assert s['blind']['requested'] == 0
    assert s['boundary']['diameters'] == [101] and s['boundary']['both'] == 45
    assert s['boundary']['all'] == ['101']
    with (folder/'boundary.csv').open() as stream:
        extra, = csv.DictReader(stream)
    assert extra['distinct_commands'] == '1' and extra['unique_xy'] == '45'
    assert extra['admitted_support_mm2'] == '45'
    assert s['sampled_ranges']['admitted'] == dict(all=[], any=['100'])
    for filename, expected in s['files'].items():
        assert sha256((folder/filename).read_bytes()).hexdigest() == expected
    with (folder/'diameters.csv').open() as stream:
        values = list(csv.DictReader(stream))
    assert len(values) == 41 and values[0]['admitted_support_mm2'] == ''
    assert values[10]['fixed_support_mm2'] == values[10]['guarded_support_mm2'] == '44'
    assert values[10]['admitted_support_mm2'] == '43'
    assert values[10]['feedback_left_only'] == values[10]['feedback_right_only'] == '1'
    assert '피드백을 끈 대조' in (folder/'README.md').read_text()
    assert len((folder/'blind.csv').read_text().splitlines()) == 1
    assert stats.generate(tmp_path, **arguments) == s
    (folder/'README.md').write_text('preserve')
    with pytest.raises(FileExistsError):
        stats.generate(tmp_path, **arguments)
    assert (folder/'README.md').read_text() == 'preserve'
    assert source.read_text() == initial
