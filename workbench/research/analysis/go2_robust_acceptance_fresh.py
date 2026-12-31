"""Check independent policy reloads against the first C_old F per direction.

acceptance/fresh.json is a list of {id, path, sha256}. Its jobs must be
guarded, isolated from the original jobs and contain exactly the reruns.
No executable code is loaded from a submitted job.
"""
from collections import defaultdict
from copy import copy
from datetime import datetime
import re
import shlex

import numpy as np

from . import go2_robust_acceptance_boot as boot
from . import go2_robust_acceptance_registry as reg
from . import go2_robust_acceptance_sensors as sensors
from .go2_robust_acceptance_registry import Evidence, require
from .go2_robust_acceptance_trials import REFERENCE
from .go2_robust_motor import first_change


def _select(plan):
    """Select from the frozen denominator, before looking at run outcomes."""
    groups, ids = defaultdict(list), set()
    for case in plan['cases']:
        if (case['split'], case['group']) != ('C_old', 'F'):
            continue
        key, name = case['key'], case['id']
        require(reg.ID.fullmatch(name) and name not in ids and 'candidate' in case['roles']
                and key == case['condition']['key'], 'invalid or duplicate C_old F candidate')
        ids.add(name)
        groups[key].append(case)
    n = reg.C['C_old']['F'] // len(reg.COMPOUND)
    require({k: len(v) for k, v in groups.items()} == dict.fromkeys(reg.COMPOUND, n),
            'incomplete C_old F roster')
    first = [min(groups[k], key=lambda c: c['id']) for k in reg.COMPOUND]
    return {c['id']: c for c in first}


def _job(record):
    job = record['path'].split('/')[0]
    require(re.fullmatch(r'[A-Za-z0-9_-]+', job) and job != 'private'
            and record['path'] == f"{job}/results/{record['id']}--candidate.npz"
            and reg.SHA256.fullmatch(record['sha256']), 'invalid fresh job path or hash')
    return job


def _index(ctx, roster, manifest):
    require(isinstance(manifest, list) and len(manifest) == len(roster),
            'missing or extra fresh trials')
    used = {row['path'].split('/')[0] for row in ctx.scores.values() if row.get('path')}
    hashes = {row.get('sha256') for row in ctx.scores.values()}
    records = {}
    for record in manifest:
        require(isinstance(record, dict) and set(record) == {'id', 'path', 'sha256'},
                'invalid fresh manifest row')
        name = record['id']
        require(name in roster and name not in records, 'wrong or repeated fresh id')
        require(_job(record) not in used and record['sha256'] not in hashes,
                'fresh job or output reused')
        hashes.add(record['sha256'])
        records[name] = record
    return records


def _processes(ctx, files, originals, fresh):
    jobs, reruns = {}, defaultdict(set)
    for record in fresh.values():
        reruns[_job(record)].add(record['id']+'--candidate')
    for job in sorted({_job(r) for r in originals.values()} | set(reruns)):
        worker, inputs = boot._process(ctx, files, job, True)
        if job in reruns:
            require(set(worker) == reruns[job], 'unreported trials in fresh job '+job)
        # boot._process already checked each command, the two queue lines,
        # timestamps, guard, successful exit, input hashes and every output.
        start, end = (shlex.split(line) for line in
                      (ctx.root/job/'logs/queue').read_text().splitlines())
        source = reg.digest({p: h for p, h in inputs.items() if p.startswith('src/')})
        jobs[job] = (worker, inputs, dict(start=start[2], end=end[3], source=source,
                                         queue_sha256=files[job+'/logs/queue']))
    return jobs


def _independent(original, fresh):
    require(original['source'] == fresh['source'], 'changed worker sources')
    require(original['queue_sha256'] != fresh['queue_sha256']
            and datetime.fromisoformat(original['end']) <= datetime.fromisoformat(fresh['start']),
            'missing independent fresh boot after original job')


def _clock(z, k):
    """Physics may be identical. Use the two clocks, never gait variation, for copy checks."""
    ms, cycle, wall = z['ms'], z['cycle_ms'], z['wall']
    require(ms.shape == (k, 5) and cycle.shape == (k,) and wall.shape == () and k > 0
            and np.isfinite(ms).all() and np.isfinite(cycle).all() and np.isfinite(wall)
            and (ms >= 0).all() and (ms[:, 2] > 0).all() and (cycle >= ms.sum(axis=1)).all()
            and float(wall)*1000 >= cycle.sum() and np.array_equal(z['timing'][:, 3], ms[:, 1]),
            'invalid physics or cycle clock')
    return dict(physics_ms_sha256=reg.digest(ms[:, 2].tolist()),
                cycle_ms_sha256=reg.digest(cycle.tolist()), wall_seconds=float(wall))


def _compare(a, b):
    clocks = [_clock(z, len(z['write'])) for z in (a, b)]
    for field in ('physics_ms_sha256', 'cycle_ms_sha256'):
        require(clocks[0][field] != clocks[1][field], 'copied raw timing '+field)
    # Every signal has already been validated against its own raw history.
    # Report the first difference, including an early stop with a common prefix.
    different = {}
    for key in ('arm0', 'arm_dq0', 'stand', 'mu', 'history0', 'servo_gain'):
        if not np.array_equal(a[key], b[key]):
            different[key] = 0
    for key in ('rows', 'robust_feedback', 'rl_sensors', 'robust_policy_raw',
                'robust_targets', 'write', 'stages'):
        x, y = a[key], b[key]
        require(x.shape[1:] == y.shape[1:], 'inconsistent trace width '+key)
        tick = first_change(x, y)
        if tick is not None:
            different[key] = tick
        elif len(x) != len(y):
            different[key] = min(len(x), len(y))
    return dict(original_clock=clocks[0], fresh_clock=clocks[1], first_differences=different)


def _raw(ctx, case, record, job, model, updates, stand):
    # The main scorer writes paths into its own context. Keep the registered
    # comparison set untouched even when an independent record is invalid.
    from .go2_robust_acceptance import _trial
    local = copy(ctx)
    local.paths, local.scores = {}, {}
    slot = case['id'], 'candidate'
    worker, inputs, _ = job
    executed = worker['--'.join(slot)][0]
    request = dict(record, role=slot[1], case=executed)
    score = _trial(local, case, request, stand)
    local.scores[slot] = dict(score, path=record['path'], sha256=record['sha256'])
    boot._record(local, slot, case, worker, inputs)
    with np.load(local.paths[slot], allow_pickle=False) as z:
        replay = sensors._trial(z, case, slot[1], local, model, updates, stand)
    # A path inside a worker is only a location. Both files must independently
    # match the frozen checkpoint hash, as checked by _record and _trial.
    actor = {k: v for k, v in executed['robust'].items() if k != 'path'}
    return dict(score=score, sensor_replay=replay, path=record['path'],
                request=reg.digest(dict(executed, robust=actor)))


def fresh_physics(ctx) -> Evidence:
    """Missing or conflicting provenance raises for INCOMPLETE. Measured misses fail."""
    roster = _select(ctx.plan)
    files = {}
    manifest = reg.read(boot._file(ctx, files, 'acceptance', 'fresh.json'))
    fresh = _index(ctx, roster, manifest)
    originals = {name: ctx.scores[name, 'candidate'] for name in roster}
    for name, record in originals.items():
        require(record['id'] == name and record['role'] == 'candidate'
                and record['status'] in ('PASS', 'FAIL')
                and ctx.paths[name, 'candidate'] == ctx.root/record['path'],
                'missing or substituted registered candidate '+name)
    jobs = _processes(ctx, files, originals, fresh)
    ref = ctx.freeze['stand']
    checkpoint = ctx.freeze['policies']['candidate']['checkpoint']
    for key in (ref, checkpoint):
        files[key] = ctx.freeze['files'][key]
    with np.load(reg.checked_path(ctx.root, ref, files[ref]), allow_pickle=False) as z:
        stand = {key: z[key] for key in REFERENCE}
    model = reg.checked_path(ctx.root, checkpoint, files[checkpoint])
    with np.load(model, allow_pickle=False) as z:
        require(z['updates'].size == 1 and z['updates'].dtype.kind in 'iu'
                and z['updates'].item() > 0, 'missing learned candidate updates')
        updates = int(z['updates'].item())

    pairs, failed = [], []
    for name, case in roster.items():
        old, new = originals[name], fresh[name]
        original, rerun = jobs[_job(old)], jobs[_job(new)]
        _independent(original[2], rerun[2])
        a = _raw(ctx, case, old, original, model, updates, stand)
        b = _raw(ctx, case, new, rerun, model, updates, stand)
        left, right = a['score'], b['score']
        bindings = ('bundle', 'policy_sha256', 'initial_hash', 'command_hash', 'environment_hash')
        require(all(old[key] == left[key] for key in (*bindings, 'status', 'ticks', 'fault')),
                'registered candidate disagrees with rescore '+name)
        require(a['request'] == b['request'] and all(left[k] == right[k] for k in bindings),
                'changed initial state, policy, input or environment '+name)
        with np.load(ctx.root/a['path'], allow_pickle=False) as za, \
                np.load(ctx.root/b['path'], allow_pickle=False) as zb:
            comparison = _compare(za, zb)
        passed = (left['status'] == right['status'] == 'PASS'
                  and not comparison['first_differences'])
        if not passed:
            failed.append(name)
        pairs.append(dict(id=name, key=case['key'], passed=passed, original=a, fresh=b,
                          **comparison))
    return Evidence(not failed, files, dict(pairs=pairs, failed=failed,
                    jobs={job: process[2] for job, process in jobs.items()}))
