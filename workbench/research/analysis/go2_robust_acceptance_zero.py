"""Verify the no-learning reference in a separate process for every select/off.

acceptance/zero.json is a list of {id, path, sha256}. A path points to
JOB/results/ID--zero.npz. In an independent compound_trial --boot worker,
use the registered off case with name replaced, ablate and evidence removed
and robust={"mode":"zero"}. No actor or checkpoint is passed to this worker.
Its plan_hash is the SHA of its own staged worker plan, not the global plan.
"""
from collections import defaultdict
from pathlib import Path
import re

import numpy as np

from . import go2_robust_acceptance_boot as boot
from . import go2_robust_acceptance_registry as reg
from . import go2_robust_acceptance_trials as trials
from .go2_robust_acceptance_registry import Evidence, require


# Wall-clock costs include inference only on the masked branch. The simulation
# clock, commands, sensor samples and motor outputs are compared at every tick.
COSTS = ('wall', 'setup_seconds', 'ms', 'elapsed_ms', 'timing', 'cycle_ms')
IDENTITY = ('case', 'plan_hash', 'freeze')
REGISTERED = ('case_id', 'role', 'worker_plan_sha256', 'policy_sha256')
ACTOR = ('robust_policy_raw', 'rl_options', 'rl_index', 'rl_sensors', 'rl_updates', 'rl_checkpoint')
SHARED = frozenset("""
    rows stages write pos quat links stand arm0 prep mu trace entry boot attempts fault
    source boundary knee_z motor stride_trace arm_log arm_joint_names release_offset
    held_transfers reordered response_log solver_meta servo_gain history0
    robust_targets robust_feedback robust_phase domain_force domain_contacts
    domain_ticks domain_mass domain_live_links
""".split())


def _job(row, name):
    parts = Path(row['path']).parts
    require(len(parts) == 3 and re.fullmatch(r'[A-Za-z0-9_-]+', parts[0])
            and row['path'] == parts[0]+'/results/'+name+'.npz', 'wrong result identity '+name)
    return parts[0]


def _inventory(ctx, files):
    rows = reg.read(boot._file(ctx, files, 'acceptance', 'zero.json'))
    require(isinstance(rows, list) and rows, 'missing zero reference list')
    selected = [c for c in ctx.plan['cases'] if c['split'] == 'select']
    by_id = {c['id']: c for c in selected}
    require(len(selected) == len(by_id) and all('off' in c['roles'] and reg.ID.fullmatch(c['id'])
                                                for c in selected), 'invalid selection roster')
    used_paths = {r['path'] for r in ctx.scores.values() if r.get('path')}
    used_hashes = {r['sha256'] for r in ctx.scores.values() if r.get('sha256')}
    pairs, jobs = {}, defaultdict(set)
    for row in rows:
        require(isinstance(row, dict) and set(row) == {'id', 'path', 'sha256'}, 'zero record')
        name = row['id']
        require(name in by_id and name not in pairs and row['path'] not in used_paths
                and row['sha256'] not in used_hashes, 'unregistered or reused zero result')
        used_paths.add(row['path'])
        used_hashes.add(row['sha256'])
        job = _job(row, name+'--zero')
        off = ctx.scores[name, 'off']
        other = _job(off, name+'--off')
        require(off['status'] in ('PASS', 'FAIL') and other != job and
                ctx.paths[name, 'off'] == ctx.root/off['path'], 'missing independent off record')
        for r in (row, off):
            reg.checked_path(ctx.root, r['path'], r['sha256'])
            files[r['path']] = r['sha256']
        jobs[job].add(name+'--zero')
        pairs[name] = by_id[name], row, job, other
    require(pairs.keys() == by_id.keys(), 'missing selection zero reference')
    return pairs, jobs


def _zero_worker(ctx, files, job, names):
    """The normal actorless runner writes no registered role tags."""
    def local(name, sha=None):
        return boot._file(ctx, files, job, name, sha)

    plan = boot._command(local('logs/queue'), job, True)
    inputs = boot._manifest(local('checks/inputs.sha256'))
    prefix = 'logs/'+job
    launch = boot._manifest(local(prefix+'.sha256'))
    outputs = boot._manifest(local(prefix+'.outputs'))
    require(set(outputs) == {'results/'+name+'.npz' for name in names}
            and inputs[boot.LAUNCHER] == reg.fingerprint(boot.RESEARCH/'support'/boot.LAUNCHER)
            and plan in launch and all(inputs.get(p) == sha for p, sha in launch.items()),
            'zero worker inventory or input SHA')
    for source in (*boot.SOURCES, 'go2_robust_control.py'):
        require(launch['src/'+source] == reg.fingerprint(boot.RESEARCH/'experiments'/source),
                'wrong zero controller '+source)
    for path, sha in inputs.items():
        require(path == boot.LAUNCHER or path.split('/')[0] in ('plans', 'src', 'd100'),
                'unexpected zero worker input')
        if re.fullmatch(r'src/[^/]+\.py|src/home_gait/[^/]+|plans/[^/]+\.json|d100/[^/]+\.npz', path):
            require(path in launch, 'zero input not present at launch')
        local(path, sha)
    specs = reg.read(ctx.root/job/plan)
    lines = local(prefix+'.log').read_text().splitlines()
    start = boot._startup(lines, True)
    events = [(i, line) for i, line in enumerate(lines) if line.startswith(('TRIAL ', 'RESULT '))]
    require(isinstance(specs, list) and len(specs) == len(names) and len(events) == 2*len(specs)
            and events[0][0] > start, 'zero run missing, reused or unlogged')
    worker = {}
    for i, spec in enumerate(specs):
        name = spec['name']
        case = dict(spec, boot=True)
        require(name in names and name not in worker and spec.get('boot', True) is True
                and 'ablate' not in spec and 'evidence' not in spec and spec['robust'] == {'mode': 'zero'}
                and events[2*i][1] == 'TRIAL '+str(case), 'wrong zero plan or invocation')
        result = events[2*i+1][1]
        output = 'results/'+name+'.npz'
        require(result.startswith('RESULT '+name+' ') and outputs[output] == files[job+'/'+output],
                'wrong zero worker output')
        worker[name] = case, dict(plan_hash=launch[plan], freeze=''), result, outputs[output]
    return worker, inputs


def _controller_files(inputs):
    return {p: sha for p, sha in inputs.items() if p.startswith(('src/', 'd100/'))}


def _bound(z, record, sha):
    case, tags, result, expected = record
    require(sha == expected and len(z.files) == len(set(z.files)) and z['case'].shape == ()
            and reg.digest(reg.parse(str(z['case']))) == reg.digest(case)
            and all(z[key].shape == () and str(z[key]) == value for key, value in tags.items()),
            'NPZ differs from the launched case or worker plan')
    require(case['boot'] is True and case['path'] == 'D2' and case.get('event_stop')
            and not any(case.get(k) for k in ('stand_only', 'r_home', 'training_limit', 'correction')),
            'wrong fixed control path')
    boot._trajectory(z, case, True, result)
    return case


def _actor(off, zero, case, checkpoint, k):
    require(not any(s.startswith('rl_') or s in (*REGISTERED, 'robust_policy_raw')
                    for s in zero) and zero['arm_dq0'].shape == (0,),
            'actor or registered result copied into zero control')
    require(case['ablate'] == 'off' and set(case['robust']) == {'mode', 'path', 'sha256'}
            and case['robust']['mode'] in ('actor', 'binary', 'context')
            and str(off['rl_checkpoint']) == case['robust']['sha256'] == checkpoint
            and off['rl_updates'].shape == () and off['rl_updates'].dtype.kind in 'iu'
            and int(off['rl_updates']) > 0, 'wrong off actor')
    # The ordinary runner captures arm_dq0 only to feed an actor. The common
    # post-step arm truth, target, contacts and body/leg clock must still match.
    sensors = off['rl_sensors']
    stamps = np.maximum(0, np.arange(k)-case.get('delay', 0))
    require(sensors.shape == (k, 26) and np.isfinite(sensors).all()
            and np.array_equal(sensors[:, :2], np.c_[np.arange(k), stamps])
            and off['arm_dq0'].shape == (12,) and np.array_equal(sensors[0, 14:], off['arm_dq0'])
            and off['rl_index'].shape == ((k+1)//2, 7) and off['rl_options'].ndim == 2
            and np.isfinite(off['rl_options']).all(), 'missing off observations or actor decisions')
    require(('rl_clock' in off) == (case['robust']['mode'] == 'context'), 'wrong actor clock')
    if 'rl_clock' in off:
        require(np.array_equal(off['rl_clock'], np.repeat(stamps[:, None], 4, axis=1)),
                'wrong arm sensor delivery')
    columns = [i for i, name in enumerate(off['arm_joint_names']) if 'claw' not in name]
    require(len(columns) == 12, 'arm joint order')
    first = np.r_[off['arm0'][columns], off['arm_dq0']]
    if case.get('dynamic'):
        require('rl_arm_source' not in off and off['arm_log'].shape == (k, 3, 14)
                and off['arm_measured'].shape == (k, 12), 'missing physical arm velocity')
        source = np.vstack((first, np.c_[off['arm_measured'], off['arm_log'][:, 0, columns]]))[:-1]
    else:
        source = off['rl_arm_source']
    require(source.shape == (k, 24) and np.isfinite(source).all()
            and np.array_equal(source[0], first) and np.array_equal(source[stamps], sensors[:, 2:]),
            'off arm acquisition or delivery')


def _brake(z, case):
    n = case.get('n', 350)
    k = n+case.get('tail',220)
    w = z['write']
    entry = z['entry'].item()
    require(type(entry) is int and n+24 <= entry < k
            and np.array_equal(w[:, 1], np.arange(k) >= entry),
            'missing 24-tick deceleration or landing handoff')
    ramp = np.linalg.norm(z['trace'][n:, :3], axis=1)
    require(ramp[0] > 0 and np.all(ramp[:24] > 0) and not ramp[24:].any()
            and np.all(np.diff(ramp) <= 1.e-12), 'missing measured braking command ramp')
    phase = z['robust_phase']
    require(np.all(phase[:n] == 'walk') and np.all(phase[n:entry] == 'decel')
            and np.array_equal(phase[entry:], z['stages'][entry:k])
            and not np.isin(phase[entry:], ['walk', 'decel', 'zero', 'cts', '']).any(),
            'wrong walking, deceleration or landing phase')
    require(not z['robust_targets'][:, 2:26].any() and
            np.array_equal(z['robust_targets'][:, 26:38], z['robust_targets'][:, 38:]),
            'nonzero residual reached a request or motor command')
    require(z['knee_z'].shape == (k+1, 4) and z['arm_joint_names'].shape == (14,)
            and z['servo_gain'].shape == (4, 12), 'incomplete physical record')
    if case.get('film', True):
        links = len(z['links'])
        require(links > 0 and z['pos'].shape == (1+k//4, links, 3)
                and z['quat'].shape == (1+k//4, links, 4), 'truncated body/link trace')
    for name, shape in dict(wall=(), setup_seconds=(), ms=(k, 5), elapsed_ms=(k,),
                            timing=(k, 4), cycle_ms=(k,)).items():
        data = z[name]
        require(data.shape == shape and np.isfinite(data).all() and np.all(data >= 0),
                'missing cost timeline '+name)
    return entry


def _compare(off, zero, case):
    """Exact physical equality through the final post-step observation."""
    excluded = {*IDENTITY, *COSTS, 'arm_dq0'}
    fields = set(zero.files)-excluded
    actor_only = {*ACTOR, *REGISTERED}
    if 'rl_clock' in off:
        actor_only.add('rl_clock')
    if 'rl_arm_source' in off:
        actor_only.add('rl_arm_source')
    require(SHARED <= fields and set(off.files)-excluded == fields | actor_only,
            'unpaired or missing physical fields')
    if case.get('dynamic') or case.get('pose') == 'capture':
        require({'arm_measured', 'arm_target'} <= fields, 'missing arm response')
    if case.get('dynamic'):
        require(zero['arm_log'].shape == (len(zero['write']), 3, 14), 'truncated arm motor trace')
    changes = {}
    for name in sorted(fields):
        a, b = off[name], zero[name]
        require(a.shape == b.shape and a.dtype == b.dtype, 'different signal shape or dtype '+name)
        if a.dtype.kind in 'fc':
            require(np.isfinite(a).all() and np.isfinite(b).all(), 'nonfinite '+name)
        if not np.array_equal(a, b):
            changes[name] = int(np.argwhere(a != b)[0, 0]) if a.ndim else 0
    return changes


def _pair(ctx, stand, item, raw, off_worker, zero_worker):
    ident = item['id']
    off_index, off_inputs = off_worker
    zero_index, zero_inputs = zero_worker
    require(_controller_files(off_inputs) == _controller_files(zero_inputs),
            'changed fixed controller or model inputs')
    row = ctx.scores[ident, 'off']
    ref = ctx.paths[ident, 'off']
    name = ident+'--zero'
    zero_record = zero_index[name]
    off_record = off_index[ident+'--off']
    tags = off_record[1]
    policy = ctx.freeze['policies']['off']
    checkpoint = ctx.freeze['files'][policy['checkpoint']]
    require(tags['case_id'] == ident and tags['role'] == 'off' and tags['freeze'] == policy['id']
            and tags['plan_hash'] == ctx.plan_hash and tags['policy_sha256'] == checkpoint
            and off_inputs[boot._trial_path(off_record[0]['robust']['path'], '.npz')] == checkpoint,
            'off worker outside the selected frozen policy')
    reference = ctx.root/raw['path']
    with np.load(ref, allow_pickle=False) as off, np.load(reference, allow_pickle=False) as zero:
        case = _bound(off, off_record, row['sha256'])
        fixed = _bound(zero, zero_record, raw['sha256'])
        expected = dict(case, name=name, robust={'mode': 'zero'})
        del expected['ablate']
        require(reg.digest(expected) == reg.digest(fixed), 'altered fixed path, command or brake')
        from ..support.go2_gen2_criteria import frozen_rules
        rules = frozen_rules(ctx.freeze,item)
        tail = rules.tail if rules else 220
        trials.check_condition(item['condition'], case, tail=tail)
        k = len(off['write'])
        _actor(off, zero, case, checkpoint, k)
        changes = _compare(off, zero, case)
        if str(off['fault']) or str(zero['fault']):
            require(not changes, 'different aborted physical histories '+ident)
            raise ValueError(f"{ident} matched physical stop at tick {k} ({str(off['fault'])}), "
                             "full braking equivalence unmeasured")
        require(k == case.get('n', 350)+tail, 'truncated walking or braking history')
        entry, zero_entry = _brake(off, case), _brake(zero, fixed)
        for z, c in ((off, case), (zero, fixed)):
            if 'domain' in c:
                trials.prior_domain(z, c)
    # Shared quality issues are allowed in a matched baseline. The common
    # scorer still records them in both arms of the learning comparison.
    a = trials.rescore(ref, item['condition'], stand, 'off', v2=rules is not None)
    b = trials.rescore(reference, item['condition'], stand, 'zero', v2=rules is not None)
    keys = ('ticks', 'initial_hash', 'command_hash', 'environment_hash', 'fault', 'independent')
    require(all(a[key] == row[key] for key in keys), 'off record changed after common rescore')
    require(a['independent'] and b['independent'], 'solver dependency')
    return dict(id=ident, ticks=k, entry=entry, zero_entry=zero_entry, changed=changes,
                off_issues=a['violations'], zero_issues=b['violations'],
                exact=not changes and a['violations'] == b['violations'])


def zero_residual(ctx) -> Evidence:
    """Audit every registered select/off, never substitute the D2 baseline."""
    files = {}
    pairs, jobs = _inventory(ctx, files)
    stand_name = ctx.freeze['stand']
    files[stand_name] = ctx.freeze['files'][stand_name]
    with np.load(reg.checked_path(ctx.root, stand_name, files[stand_name]), allow_pickle=False) as z:
        stand = {field: z[field] for field in trials.REFERENCE}
    controls = {}
    for job, names in jobs.items():
        index, inputs = _zero_worker(ctx, files, job, names)
        controls[job] = index, inputs
    workers, results = {}, []
    for item, raw, job, other in (pairs[name] for name in sorted(pairs)):
        if other not in workers:
            workers[other] = boot._process(ctx, files, other, True)
        results.append(_pair(ctx, stand, item, raw, workers[other], controls[job]))
    return Evidence(all(p['exact'] for p in results), files,
                    dict(registered=len(pairs), exact=sum(p['exact'] for p in results), pairs=results))
