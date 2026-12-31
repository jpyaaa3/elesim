"""Synthetic offline study. No generated experiment tree or browser packages required."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import viewer


@pytest.fixture
def run(tmp_path):
    geometry = tmp_path / 'geometry'
    geometry.mkdir()
    vertices = [[-90, -160], [-10, -170], [-10, -160]]
    lower = dict(q_step_deg=1, mu_max=.4, lower=vertices, kernel_sha256='k')
    (geometry / 'inputs.json').write_text(json.dumps(lower))
    p, q = [-139.5, 228.5], [-135.5, 228.5]
    inside, outside = vertices[0], [-80, -150]
    # The first XY has two possible poses, only the second is inside.
    np.savez(geometry / 'd100-xy.npz', area_step_mm=1., xy_mm=[q, p, [-138.5, 228.5]],
             pixel_id=[1, 1, 0, 2], q_deg=[outside, inside, outside, inside])
    metadata = dict(diameter_mm=100, triangles={'d100': vertices},
                    rows=[dict(q_deg=inside), dict(q_deg=outside)],
                    xy=dict(step_mm=1., valid_mm2=3., covered_mm2={'d100': 2.}))
    (geometry / 'd100.json').write_text(json.dumps(metadata))
    index = dict(diameter_mm=100, kernel_sha256='k', input_sha256='sha', rows=[
        dict(method='same_q', point=1, lane=0, xy_mm=p, q_deg=inside),
        dict(method='same_q', point=1, lane=1, rank=1, xy_mm=q, q_deg=inside),
        dict(method='same_q', point=2, unsupported='no_contact_solution', q_deg=outside)])
    result = dict(diameter_mm=100, input_sha256='sha', free=False, settings=dict(hold_duration_s=5), rows=[
        dict(index=1, diameter_mm=100, success=False, reason='timeout', xy_mm=q),
        dict(index=0, diameter_mm=100, success=True, reason='success', xy_mm=p)])
    for directory, data in [('reuse', index), ('results', result)]:
        (tmp_path/directory).mkdir()
        (tmp_path/directory/'reuse-100.json').write_text(json.dumps(data))
    trial = dict(diameter_mm=125, xy_mm=p, method='chart', split='tolerance', free=True,
                 point=7, radius_mm=5, diameter_error_mm=-2)
    paired = dict(diameter_mm=100, xy_mm=p, q_deg=inside, free=False, split='development', point=1)
    extra = dict(anchors=[dict(diameter_mm=100., vertices=vertices)],
                 slices=[dict(diameter_mm=125, vertices=vertices)],
                 direct=[dict(diameter_mm=125, vertices=vertices)], rows=[
        dict(trial, angle_deg=0, reason='success', success=True, would_abort=True, model_split='train'),
        dict(trial, angle_deg=180, reason='</script><script>bad()</script>', success=False, model_split='holdout'),
        dict(trial, method='other', angle_deg=0, success=None, reason='outside', model_split='train'),
        dict(paired, region='tight', method='phase', success=True, reason='success'),
        dict(paired, region='tight', method='same_q', success=None, reason='outside_upper_triangle'),
        dict(paired, region='direct', method='phase', success=False, reason='timeout'),
        dict(paired, split='test', region='tight', method='phase', success=False, reason='timeout'),
        dict(paired, split='test', region='tight', method='nearest', success=True, reason='success', point=4),
        dict(paired, split='blind', cohort='confirmation', region='tight',
             method='square', success=True, reason='success', diameter_mm=125),
        dict(paired, split='followup', region='tight', method='steady', success=True, reason='success')])
    (tmp_path/'study.json').write_text(json.dumps(extra))
    return tmp_path


def test_join_and_area_use_independent_counts(run):
    out = viewer.collect(run)
    assert [r['success'] for r in out['rows'][-3:]] == [True, False, None]
    hundred, intermediate = out['cuts']
    assert hundred['runs'] == [[-140, -138, 228, 9], [-136, -135, 228, 0]]
    assert intermediate['d'] == 125 and not intermediate['runs']
    assert out['rows'][0]['would_abort'] is True
    assert out['rows'][0]['diameter_error_mm'] == -2
    assert viewer.collect(run, phase_a=True)['rows'] == out['rows'][-3:]


def test_unmatched_positions_and_area_are_rejected(run):
    result = run / 'results/reuse-100.json'
    payload = json.loads(result.read_text())
    payload['rows'][0]['xy_mm'][0] += 1
    result.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='mismatched replay position'):
        viewer.collect(run)
    result.rename(run/'wrong-position.json')
    scan = run / 'geometry/d100.json'
    payload = json.loads(scan.read_text())
    payload['xy']['covered_mm2']['d100'] = 3.
    scan.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='inconsistent d100 area'):
        viewer.collect(run)


def test_missing_results_and_unsupported_are_distinct(run):
    (run/'results/reuse-100.json').rename(run/'absent.json')
    rows = viewer.collect(run)['rows'][-3:]
    assert all(r['success'] is None for r in rows)
    assert [r['reason'] for r in rows] == ['missing_replay', 'missing_replay', 'no_contact_solution']


@pytest.mark.parametrize('patch', [{'free': True}, {'input_sha256': 'wrong'}, {'diameter_mm': 125},
                                   {'settings': {'hold_duration_s': 4}}, {'rows': []}])
def test_unmatched_replays_rejected(run, patch):
    path = run / 'results/reuse-100.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), **patch}))
    with pytest.raises(ValueError, match='incompatible replay'):
        viewer.collect(run)


def test_standalone_html_safe_and_exclusive(run):
    path = run / 'viewer.html'
    viewer.build(run, path)
    out = path.read_text()
    assert out.count('</script>') == 2 and 'src=' not in out
    assert '/* VIEWER_JS */' not in out and '<!-- DATA -->' not in out
    assert json.loads(out.split('id="data">')[1].split('</script>')[0]) == json.loads(json.dumps(viewer.collect(run)))
    with pytest.raises(FileExistsError):
        viewer.build(run, path)


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js unavailable')
def test_browser_logic_with_source_and_fixture(run):
    subprocess.run(['node', str(Path(__file__).with_name('viewer_check.cjs')),
                    str(Path(viewer.__file__).with_suffix('.js'))],
                   input=json.dumps(viewer.collect(run)), text=True, check=True, timeout=15)


def _chart(run, folder, upper):
    target = run / folder
    target.mkdir(parents=True)
    vertices = viewer._read(run / 'geometry/inputs.json')['lower']
    cuts = []
    for d in ([100, 107.5] if upper == 150 else [100]):
        raster = run / 'geometry/d100-xy.npz'
        if d != 100:
            extra = target / 'extra'
            extra.mkdir()
            data = viewer._read(run / 'geometry/d100.json')
            (extra / f'd{d}.json').write_text(json.dumps(dict(data, diameter_mm=d)))
            raster = shutil.copy(raster, extra / f'd{d}-xy.npz')
        cut = dict(diameter_mm=d, vertices=vertices)
        (target / f'lattice-{d}.json').write_text(json.dumps(cut))
        cuts.append(dict(cut, xy=dict(raster_sha256=viewer.digest(Path(raster)), covered_mm2={'study': 2})))
    anchors = [dict(diameter_mm=d, vertices=vertices) for d in [100, upper]]
    (target / 'summary.json').write_text(json.dumps(dict(kernel_sha256='k', slices=cuts, anchors=anchors)))
    return viewer.digest(target / 'lattice-100.json')


def test_assemble_joins_fixed_free_and_fractional_chart_without_inventing_anchors(run):
    from workbench.research.experiments.hug_diameter import tolerance as tol
    chart = _chart(run, 'chart-tight', 150)
    # A shared endpoint can have exactly the same lattice file hash.
    assert _chart(run, 'chart-extended/direct', 200) == chart
    source = dict(method='phase', split='test', point=1, lane=0, xy_mm=[-139.5, 228.5],
                  weights=[1, 0, 0], q_deg=[-90, -160])
    indices = [source, dict(source, lane=None, method='same_q', unsupported='outside_upper_triangle')]
    tol.write_batch(run/'test', 'compare-100', 100, indices, np.zeros((1, 2001, 4)),
                    kernel_sha256='k', chart_sha256=chart, bracket_mm=[100, 150])
    index, report = run/'test/compare-100.json', run/'results/compare-100.json'
    profile = dict(settings=dict(hold_duration_s=5.), mass_kg=.3, height_m=1.1,
                   urdf_sha256='model', policy_sha256='policy', dt_s=.01, substeps=4,
                   genesis_version='1.4.5')

    def outcome(path, free=False):
        spec = tol.read(path)
        r = spec['rows'][0]
        result = dict(index=0, xy_mm=r['xy_mm'], measured_xy_mm=source['xy_mm'],
                      diameter_mm=spec['diameter_mm'], success=True, reason='success',
                      grasp=True, lift=True, hold_s=5., body_stop_tick=4 if free else -1, would_abort=free)
        return dict(profile, schema='hug-diameter-replay-v1', input_sha256=spec['input_sha256'],
                    diameter_mm=spec['diameter_mm'], free=free, rows=[result])

    tol.write(report, outcome(index))
    directory = run/'tolerance'
    probe = dict(source, split='tolerance', estimated_diameter_mm=100, diameter_mm=102,
                 diameter_error_mm=2, measured_xy_mm=source['xy_mm'], xy_mm=[-139.5, 233.5],
                 radius_mm=5, angle_deg=90, model_split='holdout')
    tol.write_batch(directory, 'tol-102', 102, [probe], np.zeros((1, 2001, 4)), kernel_sha256='k')
    batch = directory/'tol-102.json'
    plan = dict(profile=profile, kernel_sha256='k', error_sign='actual - estimated',
                sources=[dict(index_sha256=tol.digest(index), replay_sha256=tol.digest(report),
                              estimated_diameter_mm=100)],
                batches={'tol-102': dict(index_sha256=tol.digest(batch), physical=1)})
    tol.write(directory/'plan.json', plan)
    for mode in tol.MODES:
        (directory/mode).mkdir()
        tol.write(directory/mode/batch.name, outcome(batch, mode == 'free'))
    assembled = run / 'all.json'
    data = viewer.assemble(run, assembled, pairs=[(index, report)])
    assert len(data['rows']) == 4
    assert all(r['region'] == 'tight' for r in data['rows'])
    assert data['rows'][1]['success'] is None
    assert data['rows'][-1]['would_abort'] is True
    assert data['rows'][-1]['measured_xy_mm'] != data['rows'][-1]['xy_mm']
    view = viewer.collect(run, assembled)
    assert list(view['anchors']) == [100]
    assert [c['d'] for c in view['cuts']] == [100, 102, 107.5]
    assert not view['cuts'][1]['runs']
    assert view['cuts'][-1]['runs'][0] == [-140, -138, 228, 9]
    assert view['cuts'][0]['runs'][0] == [-140, -138, 228, 25]
    with pytest.raises(FileExistsError):
        viewer.assemble(run, assembled)
    (directory/'fixed'/batch.name).rename(run/'results/tol-fixed-102.json')
    (directory/'free'/batch.name).rename(run/'pending-free.json')
    partial = viewer.assemble(run, run/'partial.json')
    assert partial['rows'][-2]['success'] is True
    assert partial['rows'][-1]['free'] and partial['rows'][-1]['reason'] == 'missing_replay'
    assert partial['rows'][-1]['success'] is None
    (run/'pending-free.json').rename(run/'results/tol-free-102.json')
    assert viewer.assemble(run, run/'flat.json')['rows'] == data['rows']
    spec = tol.read(index)
    index.write_text(json.dumps(dict(spec, bracket_mm=[150, 200])))
    with pytest.raises(ValueError, match='unrecognized comparison chart'):
        viewer.assemble(run, run/'bad.json')
    spec['rows'][0]['weights'] = [0, 1, 0]
    index.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='weights and chart coordinates'):
        viewer.assemble(run, run/'bad.json')
    with (run/'chart-tight/extra/d107.5-xy.npz').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='changed XY raster'):
        viewer.collect(run, assembled)


@pytest.mark.parametrize('change', [dict(angle_deg=180), dict(diameter_error_mm=5), dict(radius_mm=10)])
def test_wrong_sign_or_magnitude_of_placement_errors_is_rejected(change):
    row = dict(success=False, free=True, method='phase', split='tolerance', reason='timeout',
               diameter_mm=120, estimated_diameter_mm=125, diameter_error_mm=-5,
               xy_mm=[-120, 233], measured_xy_mm=[-125, 233], radius_mm=5, angle_deg=0)
    assert viewer._trial(row) == row
    with pytest.raises(ValueError, match='actual and estimated'):
        viewer._trial(dict(row, **change))


def test_missing_blind_batch_retains_supported_and_undefined_queries(run):
    index = run/'blind'/'compare-107.5.json'
    index.parent.mkdir()
    trial = dict(split='blind', point=2, xy_mm=[-134, 153])
    rows = [dict(trial, method='phase', lane=0),
            dict(trial, method='same_q', unsupported='outside_lower_triangle')]
    index.write_text(json.dumps(dict(diameter_mm=107.5, rows=rows)))
    result = viewer.assemble(run, run/'pending.json')
    assert [(r['split'], r['success'], r['reason']) for r in result['rows']] == [
        ('blind', None, 'missing_replay'), ('blind', None, 'outside_lower_triangle')]


def test_confirmation_grid_keeps_blind_split_and_has_no_area_estimate(run):
    _chart(run, 'chart-tight', 150)
    vertices = viewer._read(run/'geometry/inputs.json')['lower']
    grid = run/'extra-geometry/lattice-112.5.json'
    grid.parent.mkdir()
    grid.write_text(json.dumps(dict(diameter_mm=112.5, vertices=vertices)))
    trial = dict(split='blind', point=1, lane=0, method='square', xy_mm=[-134, 153],
                 q_deg=vertices[0], weights=[1, 0, 0])
    index = run/'confirmation/corrected-112.5.json'
    index.parent.mkdir()
    index.write_text(json.dumps(dict(diameter_mm=112.5, rows=[trial], split='blind',
                                     chart_sha256=viewer.digest(grid), bracket_mm=[100, 150])))
    output = run/'confirm.json'
    row, = viewer.assemble(run, output)['rows']
    assert (row['split'], row['cohort'], row['region']) == ('blind', 'confirmation', 'tight')
    cut = viewer.collect(run, output)['cuts'][-1]
    assert cut['d'] == 112.5 and cut['layers']['study'] == vertices and not cut['runs']
    grid.write_text(grid.read_text() + '\n')
    with pytest.raises(ValueError, match='unrecognized comparison chart'):
        viewer.assemble(run, run/'mismatch.json')


def test_duplicate_controls_in_expanded_studies_are_not_counted_twice(run):
    for folder, other, d in [('test', 'settle', 110), ('blind', 'frozen', 107.5)]:
        index = run/folder/f'compare-{d}.json'
        index.parent.mkdir()
        trial = dict(split=folder, point=2, xy_mm=[-134, 153])
        rows = [dict(trial, method='phase', lane=0),
                dict(trial, method='same_q', unsupported='outside_lower_triangle')]
        index.write_text(json.dumps(dict(diameter_mm=d, rows=rows)))
        expanded = run/other/f'settle-{d}.json'
        expanded.parent.mkdir()
        expanded.write_text(json.dumps(dict(diameter_mm=d, rows=[*rows, dict(trial, method='steady', lane=1)],
                                            parent_index_sha256=viewer.digest(index), prefix_lanes=1)))
    study = viewer.assemble(run, run/'expanded.json')
    assert sorted((r['split'], r['method']) for r in study['rows']) == [
        ('blind', 'phase'), ('blind', 'same_q'), ('blind', 'steady'),
        ('followup', 'steady'), ('test', 'phase'), ('test', 'same_q')]
    assert not any(source['index'].startswith('blind/') for source in study['sources'])
    for file in [run/'settle/settle-110.json', run/'frozen/settle-107.5.json']:
        original = viewer._read(file)
        altered = dict(original, prefix_lanes=2)
        file.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match='expanded trial prefix'):
            viewer.assemble(run, run/'invalid.json')
        file.write_text(json.dumps(original))
