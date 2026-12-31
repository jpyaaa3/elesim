"""Process-start evidence for independent Go2 boots and real MPPI controls.

The regular scorer checks policy behaviour and subsequent motor ownership.
Here a process is the unit of evidence: a clean last rollout cannot hide a
failed guard, an earlier solver start or reuse of a pre-existing result.
"""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import re
import shlex

import numpy as np

from . import go2_robust_acceptance_registry as reg
from .go2_compound_audit import check_force
from .go2_compound_score import history, solver_audit
from .go2_robust_acceptance_registry import Evidence, require
from .go2_robust_acceptance_trials import check_condition
from ..experiments.go2_compound_trial import registration


SPLITS = ('C_old', 'C_new', 'E1')
COUNTERS = ('solve', 'dispatch_measured', 'prepare_prediction', 'submit', 'receive')
RESEARCH = Path(__file__).resolve().parents[1]
LAUNCHER = 'go2_repair_gpu.sh'
SOURCES = ('go2_compound_boot.py', 'go2_compound_trial.py', 'go2_flat_ab.py')
GPU = 'GPU-bad354e5-f275-d990-caab-8aa0025827d1'
IMAGE = 'sha256:ded33b0663dff0a62e1779a21c3e0a5b75f0b7ab7b04c5b3e07463ecc66ed25d'
CONFIG = 'c8f4e94c3de456d17575b8ae010d985cb19c429b103a05772fa476cf3b42b565'
URDF = 'a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157'
GUARD = 'BOOT_GUARD PyMpcForceSolver JaxMppiSolver constructors and dispatch blocked'
READY = f'BOOT_READY {URDF} legs {list(range(6, 18))} guard_attempts []'
LEGS = '[6, 9, 12, 15, 7, 10, 13, 16, 8, 11, 14, 17]'


def _slots(plan):
    selected = {}
    counts = Counter()
    for item in plan['cases']:
        split, group = item['split'], item['group']
        if split not in SPLITS or group not in ('boot', 'F'):
            continue
        role = 'candidate' if group == 'boot' else 'MPPI'
        key = (item['id'], role)
        require(key not in selected and role in item['roles'] and reg.ID.fullmatch(item['id'])
                and item['key'] == item['condition']['key'], 'missing or duplicate boot/control')
        selected[key] = item
        counts[split, group, item['key']] += 1
    expected = {(s, g, k): reg.GROUPS[s][g] // len(reg.COMPOUND)
                for s in SPLITS for g in ('boot', 'F') for k in reg.COMPOUND}
    require(counts == expected, 'incomplete boot/control direction roster')
    return selected


def _manifest(path):
    entries = {}
    for line in path.read_text().splitlines():
        sha, sep, name = line.partition('  ')
        require(sep and reg.SHA256.fullmatch(sha) and name and name not in entries,
                f'bad or duplicate checksum in {path.name}')
        entries[name] = sha
    return entries


def _trial_path(value, suffix):
    require(re.fullmatch(r'/trial/plans/[A-Za-z0-9_.-]+'+re.escape(suffix), value),
            'unexpected worker input path')
    return value.removeprefix('/trial/')


def _command(path, job, boot):
    lines = [shlex.split(line) for line in path.read_text().splitlines()]
    require(len(lines) == 2, 'expected one isolated worker invocation')
    start, end = lines
    require(start[:2] == ['START', job] and start[3] == 'go2_compound_trial.py'
            and end[:3] == ['END', job, '0'] and len(end) == 4, 'worker or queue mismatch')
    begin, finish = datetime.fromisoformat(start[2]), datetime.fromisoformat(end[3])
    require(begin.tzinfo and finish.tzinfo and begin <= finish, 'worker start/end order')
    args = start[4:]
    require(args.count('--boot') == int(boot), 'wrong boot switch')
    if boot:
        args.remove('--boot')
    if '--out' in args:
        i = args.index('--out')
        require(args[i:i+2] == ['--out', '/out'], 'unexpected worker output')
        del args[i:i+2]
    require(len(args) == 2 and args[0] == '--plan', 'unexpected worker arguments')
    return _trial_path(args[1], '.json')


def _startup(lines, boot):
    def event(prefix):
        indexes = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        require(len(indexes) == 1, 'missing or repeated '+prefix)
        return indexes[0]

    pin, device, cfg, setup = map(event, ('PIN ', 'GPU-', 'CONFIG_SHA256 ', 'SETUP '))
    require(pin < device < cfg < setup and re.fullmatch(
        r'PIN svc-test-sim-readiness-[0-9a-f]{64} '+IMAGE+' '+GPU, lines[pin])
        and lines[device] == GPU+', NVIDIA RTX A6000'
        and lines[cfg] == 'CONFIG_SHA256 '+CONFIG and lines[setup].endswith(' '+LEGS),
        'process image, device, config or leg mapping')
    require(not any('SOLVER_VIOLATION' in line or 'Independent boot attempted' in line
                    or 'Traceback (most recent call last)' in line for line in lines),
            'guard attempt or invalid worker')
    if boot:
        guard, ready = event('BOOT_GUARD'), event('BOOT_READY')
        require(cfg < guard < ready < setup and lines[guard] == GUARD and lines[ready] == READY
                and lines[setup].startswith('SETUP /trial/src/go2_compound_boot.py ServoSettings(')
                and not any('[go2_pympc]' in line or 'JIT warmup=' in line or
                            ('guard_attempts' in line and line != READY) for line in lines),
                'independent solver guard absent, late or bypassed')
    else:
        require(not any('BOOT_GUARD' in line or 'BOOT_READY' in line for line in lines),
                'guarded positive control')
        warm = [(i, line) for i, line in enumerate(lines)
                if line.startswith('[go2_pympc] warmup ')]
        gpu, solver = event('[go2_pympc] GPU='), event('[go2_pympc] backend=')
        require(len(warm) == 3 and cfg < warm[0][0] and warm[-1][0] < gpu < solver < setup
                and all(re.fullmatch(rf'\[go2_pympc\] warmup motor_bounds_rows={r} elapsed=\d+(\.\d+)?s',
                                     line) for (_, line), r in zip(warm, (0, 1, 12)))
                and re.fullmatch(r'\[go2_pympc\] GPU=NVIDIA RTX A6000 device=0 batch_scorer=cuda_sm86 '
                                 r'visible_gpus=1 samples=4096 iterations=4 JIT warmup=\d+(\.\d+)?s',
                                 lines[gpu])
                and lines[solver].startswith('[go2_pympc] backend=jax_mppi solve_hz=50 torque_hz=100.')
                and 'pympc_controller.py Go2MpcConfig(' in lines[setup],
                'unproven MPPI startup or solver quality')
    return setup


def _result(line, name, rows, fault, counts):
    # RESULT is printed after saving, so its elapsed time includes compression.
    match = re.fullmatch(r'RESULT (\S+) (\d+) ([0-9.]+) (.*?) tilt \[ *(\S+) +([^\] ]+) *\] '
                         r'stand (\S+) solve (.+) writes \[1\.\]', line)
    require(match is not None, 'malformed RESULT '+name)
    ident, ticks, elapsed, error, roll, pitch, stand, logged = match.groups()
    peak = np.max(np.abs(rows[:, 4:6]), axis=0).round(2)
    require(ident == name and int(ticks) == len(rows)-1 and 0 < float(elapsed) < np.inf
            and error == fault and np.array_equal([float(roll), float(pitch)], peak)
            and float(stand) == rows[-50:, 9].sum() and logged == str(counts),
            'logged trajectory or solver counters disagree '+name)


def _positive(z, w, k):
    src = z['source']
    meta = reg.parse(str(z['solver_meta']))
    require(meta['scorer'] == 'cuda_sm86' and type(meta['lookahead']) is bool
            and np.array_equal(src, np.rint(src)) and np.isin(src[:, 5:], [0, 1]).all(),
            'invalid MPPI metadata or source')
    increments = np.diff(w[:, 2:7], axis=0, prepend=np.zeros((1, 5)))
    sent = increments[:, 3]
    ticks = np.arange(k)
    require(np.all((sent >= 0) & (sent <= 2))
            and np.array_equal(src[:, 2], np.maximum.accumulate(np.where(sent > 0, ticks, -1))),
            'wrong submission ticks')
    issued = np.repeat(ticks, sent.astype(int))
    used = (w[:, 1] == 0) & (src[:, 4] >= 0)
    ticket = src[used, 3].astype(int)
    require(len(issued) and np.any(used) and np.all((ticket > 0) & (ticket <= len(issued)))
            and np.array_equal(issued[ticket-1], src[used, 4])
            and np.all(w[used, 6] > 0) and np.any(w[used, 7:] != 0)
            and w[-1, 3] > 0 and 0 < w[-1, 6] <= len(issued)
            and np.any(z['timing'][:, 1] > 0), 'no measured MPPI receipt applied to legs')
    return int(used.sum())


def _trajectory(z, case, boot, line):
    rows, w, fault = z['rows'], z['write'], str(z['fault'])
    k = len(w)
    physical = case.get('physical')
    check = dict(case, mu=np.asarray(physical['foot_friction'])/.8) if physical else case
    history(z, check, rows, w, z['ms'], fault)
    single, audited, solo, independent = solver_audit(z, case, w)
    timing = z['timing']
    require(k > 0 and audited and single and z['boot'].shape == () and z['boot'].item() is boot
            and timing.shape == (k, 4) and np.isfinite(timing).all() and np.all(timing >= 0)
            and z['attempts'].shape == (0,) and np.isin(w[:, 1], [0, 1]).all()
            and np.isfinite(z['prep']).all() and np.all(w[:, 2:7] >= 0)
            and np.array_equal(w[:, 2:7], np.rint(w[:, 2:7])), 'invalid solver evidence')
    counts = dict(zip(COUNTERS, map(int, w[-1, 2:7])))
    _result(line, case['name'], rows, fault, counts)
    if boot:
        require(independent and reg.parse(str(z['solver_meta'])) == {}
                and not timing[:, 1].any(), 'solver activity during independent boot')
        force = w[:case.get('n', 350), 1] == 0
        require(np.any(w[:len(force), 7:][force] != 0), 'no independent walking motor output')
    check_force(z, case, dict(audited=audited, ticks=k, fault=fault, solo=solo,
                              submits=counts['submit']))
    return dict(ticks=k, fault=fault, counters=counts, applied=0 if boot else _positive(z, w, k))


def _file(ctx, files, job, name, expected=None):
    relative = job+'/'+name
    path = Path(relative)
    require(path.as_posix() == relative and not path.is_absolute() and '..' not in path.parts
            and 'private' not in path.parts and not any((ctx.root / p).is_symlink()
                                                       for p in (path, *path.parents)),
            'unsafe job file '+relative)
    target = ctx.root / path
    require(target.is_file() and target.stat().st_size, 'empty or missing '+relative)
    sha = reg.fingerprint(target)
    if expected is not None:
        require(sha == expected, 'worker checksum '+relative)
    require(ctx.freeze['files'].get(relative, sha) == sha, 'changed frozen input '+relative)
    files[relative] = sha
    return target


def _process(ctx, files, job, boot):
    def local(name, expected=None):
        return _file(ctx, files, job, name, expected)

    plan = _command(local('logs/queue'), job, boot)
    inputs = _manifest(local('checks/inputs.sha256'))
    prefix = 'logs/'+job
    launched = _manifest(local(prefix+'.sha256'))
    outputs = _manifest(local(prefix+'.outputs'))
    require(inputs[LAUNCHER] == reg.fingerprint(RESEARCH/'support'/LAUNCHER),
            'untrusted launcher')
    for name in SOURCES:
        require(launched['src/'+name] == reg.fingerprint(RESEARCH/'experiments'/name),
                'untrusted solver guard or runner '+name)
    require(plan in launched and all(inputs.get(n) == sha for n, sha in launched.items()),
            'unregistered worker input')
    for name, sha in inputs.items():
        require(name == LAUNCHER or name.split('/')[0] in ('src', 'plans', 'd100'),
                'unexpected worker input')
        if re.fullmatch(r'src/[^/]+\.py|src/home_gait/[^/]+|plans/[^/]+\.json|d100/[^/]+\.npz',
                        name):
            require(name in launched, 'worker input missing from launch hashes '+name)
        local(name, sha)
    specs = reg.read(ctx.root / job / plan)
    require(isinstance(specs, list) and specs, 'empty worker plan')
    lines = local(prefix+'.log').read_text().splitlines()
    setup = _startup(lines, boot)
    trace = [(i, s) for i, s in enumerate(lines) if s.startswith(('TRIAL ', 'RESULT '))]
    require(len(trace) == 2*len(specs) and trace[0][0] > setup, 'skipped or extra trial')
    indexed = {}
    for j, spec in enumerate(specs):
        require(spec.get('boot', boot) is boot and 'evidence' in spec, 'unguarded worker plan')
        executed = dict(spec, boot=boot)
        case, tags = registration(executed, launched[plan], '')
        name = case['name']
        request, result = trace[2*j][1], trace[2*j+1][1]
        require(name not in indexed and request == 'TRIAL '+str(executed)
                and result.startswith('RESULT '+name+' '), 'changed or missing TRIAL '+name)
        require((case['path'] != 'A') is boot and tags['plan_hash'] == ctx.plan_hash,
                'worker branch or plan hash')
        if boot:
            require(result.endswith(' solve '+str(dict.fromkeys(COUNTERS, 0))+' writes [1.]'),
                    'other solve or motor writer in guarded process')
        output = 'results/'+name+'.npz'
        local(output, outputs[output])
        indexed[name] = case, tags, result, outputs[output]
    require(len(indexed) == len(outputs), 'unplanned worker result')
    return indexed, inputs


def _record(ctx, slot, item, worker, inputs):
    row, path = ctx.scores[slot], ctx.paths[slot]
    role, boot = slot[1], slot[1] == 'candidate'
    name = '--'.join(slot)
    case, tags, result, sha = worker[name]
    policy = ctx.freeze['policies'][role]
    checkpoint = ctx.freeze['files'][policy['checkpoint']]
    require(row['sha256'] == sha and row['status'] in ('PASS', 'FAIL')
            and tags['freeze'] == policy['id'] and tags['policy_sha256'] == checkpoint
            and tags['case_id'] == slot[0] and tags['role'] == role
            and case['path'] == ('D2' if boot else 'A'), 'different policy or output '+name)
    from ..support.go2_gen2_criteria import frozen_tail
    tail = frozen_tail(ctx.freeze, item)
    check_condition(item['condition'], case, tail=tail)
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files))
                and all(z[key].shape == () and str(z[key]) == tag for key, tag in tags.items())
                and z['case'].shape == () and reg.digest(reg.parse(str(z['case']))) == reg.digest(case),
                'unbound raw record '+name)
        if boot:
            actor = case['robust']
            require(inputs[_trial_path(actor['path'], '.npz')] == checkpoint
                    and str(z['rl_checkpoint']) == checkpoint and int(z['rl_updates']) > 0
                    and 'robust_targets' in z and not case.get('ablate'),
                    'unproven candidate loading '+name)
        evidence = _trajectory(z, case, boot, result)
    require(evidence['ticks'] == row['ticks'] and evidence['fault'] == row['fault']
            and row['independent'] is boot and row['solver_free'] is boot,
            'rescore disagrees with raw ownership '+name)
    return evidence


def boot_guard(ctx) -> Evidence:
    """Audit the 24 blocked starts and 120 F solver controls in their actual jobs."""
    slots = _slots(ctx.plan)
    jobs, files = defaultdict(list), {}
    for slot in slots:
        row = ctx.scores[slot]
        job, output, filename = Path(row['path']).parts
        require(re.fullmatch(r'[A-Za-z0-9_-]+', job) and output == 'results'
                and filename == '--'.join(slot)+'.npz' and ctx.paths[slot] == ctx.root / row['path']
                and row['path'] == '/'.join((job, output, filename)), 'invalid job path')
        jobs[job].append(slot)
    totals = {role: Counter() for role in ('candidate', 'MPPI')}
    failed, outcomes = [], {}
    for job, group in sorted(jobs.items()):
        boot = group[0][1] == 'candidate'
        worker, inputs = _process(ctx, files, job, boot)
        for slot in group:
            require(slot[1] == group[0][1], 'mixed process ownership')
            trial = _record(ctx, slot, slots[slot], worker, inputs)
            counts = totals[slot[1]]
            counts.update(trial['counters'])
            counts.update(cases=1, ticks=trial['ticks'], applied=trial['applied'])
            if boot and trial['fault']:
                failed.append(slot[0])
        outcomes[job] = dict(guarded=boot, checked=len(group), launched=len(worker))
    return Evidence(not failed, files, dict(jobs=outcomes, failed=failed,
                    totals={role: dict(counts) for role, counts in totals.items()}))
