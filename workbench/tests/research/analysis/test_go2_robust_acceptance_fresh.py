"""Synthetic inputs only. No original, reserved or worker data is needed."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance as acceptance
from workbench.research.analysis import go2_robust_acceptance_fresh as fresh
from workbench.research.analysis import go2_robust_acceptance_registry as reg


def _plan():
    return dict(cases=[dict(id=f'F-{d}-{n}', split='C_old', group='F', key=d,
                            condition=dict(key=d), roles=['candidate', 'MPPI'])
                       for d in reg.COMPOUND for n in ('2', '10', '3', '4', '5')])


def test_first_per_direction_is_lexical_and_fixed_before_scoring():
    plan = _plan()
    plan['cases'].append(dict(plan['cases'][0], split='C_new', id='A'))
    assert set(fresh._select(plan)) == {'F-'+d+'-10' for d in reg.COMPOUND}
    plan['cases'][0]['roles'] = ['MPPI']
    with pytest.raises(ValueError, match='candidate'):
        fresh._select(plan)
    with pytest.raises(ValueError, match='roster'):
        fresh._select(dict(cases=plan['cases'][1:]))


def _arrays(offset):
    k = 4
    ms = np.zeros((k, 5))
    ms[:, 2] = np.arange(k) + 1. + offset
    return dict(ms=ms, cycle_ms=ms[:, 2]+2., wall=np.asarray(1.+offset),
                timing=np.zeros((k, 4)), rows=np.zeros((k+1, 59)), write=np.ones((k, 19)),
                robust_targets=np.zeros((k, 50)), rl_sensors=np.zeros((k, 26)),
                robust_feedback=np.zeros((k, 52)), robust_policy_raw=np.zeros((k, 12)),
                stages=np.full(k+1, 'walk'), mu=np.full(4, .8), arm0=np.zeros(14),
                arm_dq0=np.zeros(12), history0=np.zeros(237), stand=np.zeros(12),
                servo_gain=np.empty((0, 12)))


def test_repeated_deterministic_physics_is_allowed_but_repacked_clocks_are_not():
    a, b = _arrays(1), _arrays(2)
    assert not fresh._compare(a, b)['first_differences']
    b['write'][2, 11] += .005
    b['rows'][3, 12] += 1.
    b['rl_sensors'][1, 15] += .03
    assert fresh._compare(a, b)['first_differences'] == dict(write=2, rows=3, rl_sensors=1)
    b['ms'] = a['ms']
    with pytest.raises(ValueError, match='copied raw timing'):
        fresh._compare(a, b)
    b = _arrays(2)
    b['cycle_ms'] = a['cycle_ms']
    with pytest.raises(ValueError, match='copied raw timing'):
        fresh._compare(a, b)
    b['wall'] = np.asarray(.0001)
    with pytest.raises(ValueError, match='cycle clock'):
        fresh._compare(a, b)


def test_processes_must_be_separate_ordered_and_same_build():
    a = dict(source='same', queue_sha256='first', end='2026-12-16T07:15:00+09:00')
    b = dict(source='same', queue_sha256='next', start='2026-12-16T07:15:02+09:00')
    fresh._independent(a, b)
    for defect in (dict(source='other'), dict(queue_sha256='first'),
                   dict(start='2026-12-16T07:14:00+09:00')):
        with pytest.raises(ValueError):
            fresh._independent(a, dict(b, **defect))


def test_manifest_denominator_ids_job_and_hash_cannot_be_substituted():
    selected = fresh._select(_plan())
    ctx = SimpleNamespace(scores={('other', 'candidate'):
                                 dict(path='old/results/other--candidate.npz', sha256='a'*64)})
    rows = [dict(id=s, path=f'new/results/{s}--candidate.npz', sha256=reg.digest(s))
            for s in selected]
    assert set(fresh._index(ctx, selected, rows)) == set(selected)
    bad = rows[0]
    for changed in (rows[:-1], rows+[bad], [rows[1], *rows[1:]],
                    [dict(bad, id='F-WQ-2'), *rows[1:]],
                    [dict(bad, path=bad['path'].replace('new/', 'old/')), *rows[1:]],
                    [dict(bad, path='../'+bad['path']), *rows[1:]],
                    [dict(bad, sha256='a'*64), *rows[1:]],
                    [dict(bad, sha256=rows[1]['sha256']), *rows[1:]],
                    [dict(bad, status='PASS'), *rows[1:]]):
        with pytest.raises(ValueError):
            fresh._index(ctx, selected, changed)


@pytest.fixture
def pair(tmp_path, monkeypatch):
    """Exercise record binding and dual scoring. Isolate expensive specialist readers."""
    item = next(iter(fresh._select(_plan()).values()))
    name = item['id']
    slot = name, 'candidate'
    monkeypatch.setattr(fresh, '_select', lambda plan: {name: item})
    ref, key = 'stand.npz', 'candidate.npz'
    np.savez(tmp_path/key, updates=10)
    np.savez(tmp_path/ref, **dict.fromkeys(fresh.REFERENCE, 0))
    files = {f: reg.fingerprint(tmp_path/f) for f in (ref, key)}
    policy = dict(id=reg.digest('policy'), checkpoint=key)
    ctx = acceptance.Context(root=tmp_path, freeze=dict(stand=ref, files=files,
                             policies=dict(candidate=policy)), plan=_plan(),
                             plan_hash=reg.digest('plan'), freeze_hash=reg.digest('freeze'))
    outcome = dict(status='PASS', ticks=4, independent=True, solver_free=True, fault='',
                   initial_hash='start', command_hash='walk', environment_hash='floor')
    requests, results = {}, []
    for i, job in enumerate(('old', 'new')):
        case = dict(item['condition'], path='D2', name=name+'--candidate', boot=True,
                    robust=dict(mode='actor', path='/trial/plans/a.npz', sha256=files[key]))
        tags = dict(case_id=name, role='candidate', freeze=policy['id'], plan_hash=ctx.plan_hash,
                    worker_plan_sha256=reg.digest(job), policy_sha256=files[key])
        path = tmp_path/job/'results'/(case['name']+'.npz')
        path.parent.mkdir(parents=True)
        np.savez(path, **_arrays(i), case=json.dumps(case), rl_checkpoint=files[key],
                 rl_updates=10, **tags)
        row = dict(id=name, path=path.relative_to(tmp_path).as_posix(), sha256=reg.fingerprint(path))
        queue = tmp_path/job/'logs/queue'
        queue.parent.mkdir()
        queue.write_text(f'START {job} 2026-12-16T0{i}:00:00+09:00\n'
                         f'END {job} 0 2026-12-16T0{i}:05:00+09:00\n')
        requests[job] = (case, tags, 'synthetic', row['sha256'])
        if job == 'old':
            ctx.paths[slot] = path
            ctx.scores[slot] = dict(row, **outcome, role='candidate', bundle=policy['id'],
                                    policy_sha256=files[key])
        else:
            (tmp_path/'acceptance').mkdir()
            (tmp_path/'acceptance/fresh.json').write_text(json.dumps([row]))

    def process(context, evidence, job, boot):
        assert context == ctx and boot is True
        fresh.boot._file(ctx, evidence, job, 'logs/queue')
        fresh.boot._file(ctx, evidence, job, 'results/'+name+'--candidate.npz', requests[job][3])
        return {name+'--candidate': requests[job]}, {'plans/a.npz': files[key]}

    def rescore(path, condition, stand, role):
        assert role == 'candidate' and condition == item['condition']
        results.append(path)
        return dict(outcome)

    monkeypatch.setattr(fresh.boot, '_process', process)
    monkeypatch.setattr(fresh.boot, '_trajectory', lambda *a: dict(ticks=4, fault=''))
    monkeypatch.setattr(acceptance, 'rescore', rescore)
    monkeypatch.setattr(fresh.sensors, '_trial', lambda *a: dict(ticks=4))
    return ctx, requests, results


def test_both_records_are_rescored_without_overwriting_original(pair):
    ctx, _, results = pair
    before = ctx.paths.copy()
    result = fresh.fresh_physics(ctx)
    assert result.passed and ctx.paths == before
    assert [p.parent.parent.name for p in results] == ['old', 'new']
    assert 'acceptance/fresh.json' in result.files
    assert all(result.files[p.relative_to(ctx.root).as_posix()] == reg.fingerprint(p)
               for p in results)
    reg.digest(result.measurements)


def test_changed_worker_checkpoint_is_incomplete(pair):
    ctx, worker, _ = pair
    worker['new'][1]['policy_sha256'] = 'f'*64
    with pytest.raises(ValueError, match='different policy'):
        fresh.fresh_physics(ctx)


def test_new_physical_violation_fails_even_with_identical_commands(pair, monkeypatch):
    ctx, _, _ = pair
    score = acceptance.rescore

    def missed(path, *args):
        result = score(path, *args)
        if path.parent.parent.name == 'new':
            result.update(status='FAIL', reason='home100', first_violation=125)
        return result

    monkeypatch.setattr(acceptance, 'rescore', missed)
    result = fresh.fresh_physics(ctx)
    assert not result.passed and len(result.measurements['failed']) == 1
    assert result.measurements['pairs'][0]['fresh']['score']['reason'] == 'home100'
