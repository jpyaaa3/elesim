"""Synthetic files only. No reserved conditions, solver or physical worker."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance_boot as audit
from workbench.research.analysis import go2_robust_acceptance_registry as reg


def test_exact_roster_by_split_direction_and_control():
    items = []
    for split in ('C_old', 'C_new', 'E1'):
        for key in reg.COMPOUND:
            for i in range(6):
                items.append(dict(id=f'{split}-{key}-{i}', split=split, key=key,
                                  condition=dict(key=key), group='F' if i else 'boot',
                                  roles=['candidate', 'MPPI'] if i else ['candidate']))
    slots = audit._slots(dict(cases=items))
    assert len(slots) == 144 and sum(r == 'candidate' for _, r in slots) == 24
    with pytest.raises(ValueError):
        audit._slots(dict(cases=items[:-1]))
    items[0].update(key='DE', condition=dict(key='DE'))
    with pytest.raises(ValueError):
        audit._slots(dict(cases=items))


def _store(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    return reg.fingerprint(path)


def _hashes(entries):
    return ''.join(f'{sha}  {name}\n' for name, sha in entries.items())


def _startup(boot):
    lines = ['PIN svc-test-sim-readiness-'+'a'*64+' '+audit.IMAGE+' '+audit.GPU,
             audit.GPU+', NVIDIA RTX A6000', 'CONFIG_SHA256 '+audit.CONFIG]
    if boot:
        lines += [audit.GUARD, audit.READY, 'SETUP /trial/src/go2_compound_boot.py '
                  'ServoSettings(physical_friction=0.8) '+audit.LEGS]
    else:
        lines += [f'[go2_pympc] warmup motor_bounds_rows={r} elapsed=1.123s' for r in (0, 1, 12)]
        lines += ['[go2_pympc] GPU=NVIDIA RTX A6000 device=0 batch_scorer=cuda_sm86 '
                  'visible_gpus=1 samples=4096 iterations=4 JIT warmup=3.420s',
                  '[go2_pympc] backend=jax_mppi solve_hz=50 torque_hz=100.0 (experimental)',
                  'SETUP /trial/src/pympc_controller.py Go2MpcConfig(gpu_samples=4096) '+audit.LEGS]
    return lines


def _arrays(case, tags):
    boot, n = case['boot'], case['n']
    k = n+220
    rows, w = np.zeros((k+1, 59)), np.zeros((k, 19))
    rows[:, 0] = np.arange(k+1)
    rows[:n, 56:59] = [.8, 0., .8]
    rows[2, 4:6] = [-1.24, 2.31]
    rows[-50:, 9] = 1.
    w[:, 0] = 1
    w[n:, 1] = 1
    w[:n, 7:] = .5
    trace = np.zeros((k, 39))
    trace[:n, 15:27] = .5
    src = np.tile([2, 0, -1, -1, -1, 0, 0], (k, 1))
    timing = np.zeros((k, 4))
    meta = {}
    if not boot:
        src[:, 0] = 1
        src[:, 1] = np.arange(1, k+1)
        src[:, 2:4] = [0, 1]
        src[:n, 4] = 0
        timing[0, 1] = .3
        w[:, [3, 5, 6]] = 1
        meta = dict(samples=4096, iterations=4, horizon=12, dt=.02, seed=1215000,
                    backend='jax_mppi', scorer='cuda_sm86', friction=.55, fz=180., lookahead=True)
    data = dict(tags, boot=boot, case=json.dumps(case), rows=rows, write=w, source=src,
                attempts=[], prep=np.zeros(5), boundary=np.zeros(3), timing=timing, trace=trace,
                ms=np.zeros((k, 5)), stages=np.zeros(k+1), fault='', solver_meta=json.dumps(meta))
    if boot:
        data.update(rl_checkpoint=tags['policy_sha256'], rl_updates=1,
                    robust_targets=np.zeros((k, 12)))
    return data


def _worker(ctx, boot):
    job, role = ('independent', 'candidate') if boot else ('positive', 'MPPI')
    folder = ctx.root/job
    ident = job+'-01'
    slot = (ident, role)
    name = '--'.join(slot)
    condition = dict(n=4, key='WQ')
    ctx.plan['cases'].append(dict(id=ident, split='C_old', group='boot' if boot else 'F',
                                  roles=[role], key='WQ', condition=condition))
    checkpoint = 'plans/actor.npz'
    staged = {checkpoint: _store(folder/checkpoint, 'synthetic weights')}
    policy = dict(checkpoint=job+'/'+checkpoint, id=reg.digest(role))
    ctx.freeze['policies'][role] = policy
    ctx.freeze['files'][policy['checkpoint']] = staged[checkpoint]
    tags = dict(case_id=ident, role=role, plan_hash=ctx.plan_hash, freeze=policy['id'],
                policy_sha256=staged[checkpoint])
    case = dict(condition, name=name, boot=boot, path='D2' if boot else 'A')
    if boot:
        case['robust'] = dict(path='/trial/'+checkpoint, sha256=staged[checkpoint], mode='actor')
    plan = 'plans/'+job+'.json'
    spec = dict(case, evidence=tags)
    launched = {plan: _store(folder/plan, json.dumps([spec]))}
    for script in audit.SOURCES:
        path = Path('src')/script
        launched[path.as_posix()] = _store(folder/path,
                                           (audit.RESEARCH/'experiments'/script).read_bytes())
    staged[audit.LAUNCHER] = _store(folder/audit.LAUNCHER,
                                    (audit.RESEARCH/'support'/audit.LAUNCHER).read_bytes())
    data = _arrays(case, dict(tags, worker_plan_sha256=launched[plan]))
    k = len(data['write'])
    result = 'results/'+name+'.npz'
    path = folder/result
    path.parent.mkdir()
    np.savez(path, **data)
    sha = reg.fingerprint(path)
    ctx.paths[slot] = path
    ctx.scores[slot] = dict(path=job+'/'+result, sha256=sha, ticks=k, fault='',
                            independent=boot, solver_free=boot, status='PASS' if boot else 'FAIL')
    switch = '--boot ' if boot else ''
    _store(folder/'logs/queue', f'START {job} 2026-12-16T12:00:00+09:00 go2_compound_trial.py '
           f'{switch}--plan /trial/{plan}\nEND {job} 0 2026-12-16T12:10:00+09:00\n')
    _store(folder/'checks/inputs.sha256', _hashes({**staged, **launched}))
    _store(folder/'logs'/(job+'.sha256'), _hashes(launched))
    _store(folder/'logs'/(job+'.outputs'), _hashes({result: sha}))
    counts = dict(zip(audit.COUNTERS, map(int, data['write'][-1, 2:7])))
    lines = _startup(boot)+['TRIAL '+str(spec), f'RESULT {name} {k} 3.74  tilt [1.24 2.31] '
                            f'stand 50.0 solve {counts} writes [1.]']
    _store(folder/'logs'/(job+'.log'), '\n'.join(lines)+'\n')


@pytest.fixture
def run(tmp_path, monkeypatch):
    ctx = SimpleNamespace(root=tmp_path, plan=dict(cases=[]), plan_hash='b'*64,
                          freeze=dict(files={}, policies={}), scores={}, paths={})
    _worker(ctx, True)
    _worker(ctx, False)
    # Only shrink the roster. Exercise both complete job readers and trajectory checks.
    monkeypatch.setattr(audit, '_slots', lambda plan: {
        (c['id'], c['roles'][0]): c for c in plan['cases']})
    return ctx


def test_both_processes_are_checked_even_if_positive_walk_failed(run):
    evidence = audit.boot_guard(run)
    assert evidence.passed
    assert evidence.measurements['totals']['candidate']['submit'] == 0
    assert evidence.measurements['totals']['MPPI']['applied'] == 4
    for slot, row in run.scores.items():
        assert evidence.files[row['path']] == reg.fingerprint(run.paths[slot])


@pytest.mark.parametrize('job,before,after', [
    ('independent', audit.GUARD, ''),
    ('independent', 'guard_attempts []', "guard_attempts ['constructor']"),
    ('independent', audit.GUARD, '[go2_pympc] warmup motor_bounds_rows=0\n'+audit.GUARD),
    ('independent', 'TRIAL ', 'SOLVER_VIOLATION solve\nTRIAL '),
    ('independent', 'TRIAL ', 'TRIAL forged\nTRIAL '),
    ('independent', '1.24 2.31', '1.22 2.31'),
    ('independent', "'prepare_prediction': 0", "'prepare_prediction': 1"),
    ('positive', 'iterations=4', 'iterations=2'),
    ('positive', 'motor_bounds_rows=12', 'motor_bounds_rows=6'),
    ('positive', audit.GPU, 'unregistered'),
])
def test_log_tampering(run, job, before, after):
    log = run.root/job/'logs'/(job+'.log')
    text = log.read_text()
    assert before in text
    log.write_text(text.replace(before, after))
    with pytest.raises(ValueError):
        audit.boot_guard(run)


@pytest.mark.parametrize('mutation', [
    'owner', 'attempt', 'preload', 'prediction', 'timing', 'metadata', 'trace',
    'plan', 'policy', 'boot', 'source', 'receipt', 'horizon', 'dt', 'iterations',
])
def test_rehashed_invalid_record(run, mutation):
    positive = mutation in ('source', 'receipt', 'horizon', 'dt', 'iterations')
    slot = ('positive-01', 'MPPI') if positive else ('independent-01', 'candidate')
    path = run.paths[slot]
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    if mutation == 'owner':
        data['source'][0, 0] = 1
    elif mutation == 'attempt':
        data['attempts'] = ['constructor']
    elif mutation == 'preload':
        data['boundary'][2] = .001
    elif mutation == 'prediction':
        data['prep'][2] = 1
    elif mutation == 'timing':
        data['timing'][0, 1] = 1.
    elif mutation == 'metadata':
        data['solver_meta'] = '{"samples":4096}'
    elif mutation == 'trace':
        data['trace'][0, 15] = 1.
    elif mutation == 'plan':
        data['worker_plan_sha256'] = 'e'*64
    elif mutation == 'policy':
        data['rl_checkpoint'] = 'd'*64
    elif mutation == 'boot':
        data['boot'] = False
    elif mutation == 'source':
        data['source'][1, 4] = 1
    elif mutation == 'receipt':
        data['source'][:, 4] = -1
    else:
        meta = json.loads(str(data['solver_meta']))
        meta[mutation] /= 2
        data['solver_meta'] = json.dumps(meta)
    np.savez(path, **data)
    job = path.parents[1]
    sha = reg.fingerprint(path)
    run.scores[slot]['sha256'] = sha
    (job/'logs'/(job.name+'.outputs')).write_text(_hashes({'results/'+path.name: sha}))
    with pytest.raises(ValueError):
        audit.boot_guard(run)


@pytest.mark.parametrize('attack', ['source', 'queue', 'output', 'symlink', 'duplicate'])
def test_job_provenance(run, attack):
    job = run.root/'independent'
    if attack == 'source':
        src = job/'src/go2_compound_boot.py'
        old, new = reg.fingerprint(src), _store(src, '# guard disabled\n')
        for manifest in [job/'checks/inputs.sha256', job/'logs/independent.sha256']:
            manifest.write_text(manifest.read_text().replace(old, new))
    elif attack == 'queue':
        queue = job/'logs/queue'
        queue.write_text(queue.read_text().replace('--boot ', ''))
    elif attack == 'output':
        run.paths['independent-01', 'candidate'].write_bytes(b'changed')
    elif attack == 'symlink':
        log = job/'logs/independent.log'
        other = log.with_suffix('.copy')
        log.rename(other)
        log.symlink_to(other)
    else:
        manifest = job/'logs/independent.sha256'
        manifest.write_text(manifest.read_text()*2)
    with pytest.raises(ValueError):
        audit.boot_guard(run)
