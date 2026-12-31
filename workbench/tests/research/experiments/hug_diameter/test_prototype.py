"""D200 probe lineage and joint commands. No replay verdict is inferred here."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import prototype as p
from workbench.tests.research.support.hug_diameter_archive import ARCHIVE, d200_replay, verify_inputs


def _motion():
    # Nonlinear four-axis approach and stationary tail expose a splice or
    # a failure to trim the tail before reversing the reference.
    goal = np.r_[0., -np.pi/2, np.deg2rad([-70.5, -116.5])/5]
    home = np.array(p.geometry.MANIFEST['home'])
    t = np.linspace(0., 1., 861)
    moving = goal+(home-goal)*(.5-.5*np.cos(t[:, None]*np.pi))
    return np.vstack((moving, np.tile(home, (120, 1))))


def test_complete_reverse_then_timed_closure_and_roll():
    ga = _motion()
    for duration, delay, steps in p.SCHEDULES:
        config = dict(ga_command_sha256=p.canonical(ga.tolist()), duration=duration,
                      preload=delay, squeeze_steps=steps, q4_interval_deg=[-134., -133.],
                      squeeze_deg=14., finish_q=[-12., -148.])
        path = p.teaching_motion(ga, config)
        macros = path[::10]
        np.testing.assert_array_equal(macros[:69], p.demonstrations.approach(ga, 68))
        after = macros[68:]
        np.testing.assert_allclose(after[:delay+1, 1], -np.pi/2)
        np.testing.assert_allclose(after[delay+duration:, :2], 0.)
        np.testing.assert_allclose(after[9, 2], np.deg2rad(-12.)/5)
        if steps:
            np.testing.assert_allclose(after[9, 3], np.deg2rad(-134.)/5)
        np.testing.assert_allclose(after[9+steps:, 3], np.deg2rad(-148.)/5)
        assert np.max(abs(np.diff(path, axis=0))/p.geometry.MANIFEST['max_step']) < 1
    with pytest.raises(ValueError, match='GA reference'):
        p.teaching_motion(ga[:-1], config)
    with pytest.raises(ValueError, match='Unknown D200'):
        p.teaching_motion(ga, dict(config, finish_q=[-12., -149.]))


def test_stage_tamper_and_wrong_split_fail_before_motion(tmp_path, monkeypatch):
    folder = tmp_path/'stages/anchor/reverse/attempt-001/plan'
    folder.mkdir(parents=True)
    f = folder/'input.json'
    f.write_text('{}')
    record = dict(status='complete', result=dict(accepted=True), attempt=1,
                  artifacts={'plan/input.json': p.sha(f)})
    manifest = dict(stages={'anchor/reverse': record})
    assert p._archive(tmp_path, manifest, 'anchor', 'reverse', [f.name]) == folder
    f.write_text('[]')
    with pytest.raises(ValueError, match='Artifact changed'):
        p._archive(tmp_path, manifest, 'anchor', 'reverse', [f.name])
    record['result']['accepted'] = False
    with pytest.raises(ValueError, match='verified stage'):
        p._archive(tmp_path, manifest, 'anchor', 'reverse', [f.name])
    monkeypatch.setattr(p, 'load_study', lambda _: dict(d100_physics=True, diameter_mm=200))
    (tmp_path/'plan.json').write_text('{}')
    manifest['plan_sha256'] = p.sha(tmp_path/'plan.json')
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    cases = [dict(case_id=i, split=s, diameter_mm=200)
             for i, s in enumerate(('train', 'test', 'train'))]
    (tmp_path/'selection.json').write_text(json.dumps(dict(cases=cases)))
    with pytest.raises(ValueError, match='training vertices'):
        p.build(tmp_path, tmp_path/'probes')
    assert not (tmp_path/'probes').exists()


@pytest.mark.skipif(shutil.which('node') is None, reason='Mapper requires Node.js')
def test_archived_d200_winners_and_least_shift_match_across_all_anchors(tmp_path):
    root = Path(__file__).resolve().parents[4]/'evidence/generated/hug-diameter-20261215/results/tight200'
    if len(list(root.glob('stages/*/ppo-plan/attempt-001/plan/reference-path.npz'))) != 3:
        pytest.skip('Original D200 development archive absent')
    with d200_replay():
        p.build(root, tmp_path)
    spec = p._read(tmp_path/'proto200.json')
    assert spec['input_sha256'] == p.sha(tmp_path/'proto200.npz')
    verify_inputs('prototype/proto200.json')
    original = p._read(ARCHIVE/'prototype/proto200.json')
    for field in ('input_sha256', 'kernel_sha256', 'study_sha256', 'rows'):
        assert spec[field] == original[field], field
    rows = spec['rows']
    assert len(rows) == 480
    assert {r['split'] for r in rows} == {'train'}
    assert all(3 <= r['q4_interval_deg'][0]-r['finish_q'][1] <= 14 for r in rows)
    assert all(r['unloaded_housing_gap_mm'] > 10 for r in rows)
    cases = p._read(root/'selection.json')['cases'][:3]
    with np.load(tmp_path/'proto200.npz', allow_pickle=False) as batch:
        commands = batch['commands']
    assert commands.shape == (480, 2001, 4)
    assert np.max(abs(np.diff(commands, axis=1))/p.geometry.MANIFEST['max_step']) < 1
    for i, (case, candidates) in enumerate(zip(cases, [(74, 20), (32, 67), (32, 67)], strict=True)):
        path = root/'stages'/case['case_id']/'ppo-plan/attempt-001/plan/reference-path.npz'
        for j, origin in enumerate(('winner', 'least_shift')):
            offset = i*160+j*80
            group = rows[offset:offset+80]
            assert [r['setting'] for r in group] == list(range(80))
            assert [r['finish_q'] for r in group] == [r['finish_q'] for r in rows[:80]]
            assert {r['origin'] for r in group} == {origin}
            assert {r['candidate'] for r in group} == {candidates[j]}
            assert all(r['xy_mm'] == case['xy_mm'] for r in group)
            assert {r['initial_pose_sha256'] for r in group} == {None if j else p.sha(path)}
            with np.load(path, allow_pickle=False) as archive:
                if j:
                    with pytest.raises(ValueError, match='GA reference'):
                        p.teaching_motion(archive['command'], group[0])
                else:
                    np.testing.assert_array_equal(p.teaching_motion(archive['command'], group[0]),
                                                  commands[offset])
