"""Public stage-0 motion screen for one independently pinned compound worker.

Run python3 -m workbench.research.analysis.go2_gen2_gate ROOT JOB ROLE
--plan-sha256 ... --stand-sha256 ... --outputs-sha256 ...
Supply plan and Stand digests recorded before execution, and the SHA-256
of the independent collection receipt after execution. Do not trust values
reported by the worker's score summaries. One job must contain one role.

Exit 0 means the 32 public motion trials passed, 1 a measured failure, 2
invalid or missing evidence. No result certifies execution environment,
arm response, phase coverage, intervention authority, promotion or A-G.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .go2_compound_score import commanded
from .go2_robust_acceptance_registry import (
    COMPOUND, ID, SHA256, checked_path, digest, parse, read, require,
)
from .go2_robust_acceptance_trials import rescore
from ..experiments.go2_lead_admission import admission
from ..experiments.go2_repair_evaluation import controller

RELEASES = (350, 385, 432, 491)
ROLES = ('candidate', 'off', 'D2', 'MPPI')
SLOTS = {(key, n) for key in COMPOUND for n in RELEASES}


def validate_plan(plan, role):
    require(role in ROLES and isinstance(plan, list) and len(plan) == len(SLOTS), 'expected 32 cases')
    slots, names, controllers = set(), set(), set()
    for case in plan:
        key, n, name = case['key'], case.get('n', 350), case['name']
        require(type(n) is int and (key, n) in SLOTS and (key, n) not in slots, 'wrong or repeated slot')
        require(ID.fullmatch(name) and name not in names, 'invalid or repeated name')
        slots.add((key, n))
        names.add(name)
        require(case['path'] == ('A' if role == 'MPPI' else 'D2'), 'wrong controller')
        require(case.get('tail', 220) == 220 and case.get('pose', 'home') == 'home'
                and case.get('mu', 1.) == 1. and case.get('gain', 1.) == 1.
                and case.get('suite') != 'R' and case.get('group') != 'R'
                and not any(case.get(k) for k in ('switch', 'windows', 'dynamic', 'push', 'physical',
                    'domain', 'terrain', 'events', 'gyro_sigma', 'delay', 'training_limit', 'r_home'))
                and 'train_block' not in case, 'nonbaseline condition')
        require(np.array_equal(commanded(case, n), commanded(dict(key=key, n=n), n)),
                'altered command')
        require(case.get('ablate') == ('off' if role == 'off' else None), 'wrong intervention')
        if role in ('candidate', 'off'):
            actor = case['robust']
            require(actor['mode'] in ('context', 'binary', 'actor')
                    and SHA256.fullmatch(actor['sha256']), 'unregistered policy')
        else:
            require('robust' not in case and not case.get('correction'), 'augmented control')
        route = {}
        if role != 'MPPI':
            # Rebuild from the key alone. Passing the supplied case to fixed()
            # would preserve a tampered setdefault such as reverse_stop.
            route = controller({'key': key}, 'D2')
            require(digest({k:case[k] for k in route if k in case}) == digest(route),
                    'missing or altered fixed D2 route')
            if role == 'D2':
                metadata = {'name', 'cmd', 'condition', 'n', 'tail', 'pose', 'mu', 'seed', 'noise_seed', 'settle',
                            'boot', 'film', 'suite', 'group', 'split', 'evidence', 'arm_diagnostics'}
                require(not (set(case) - set(route) - metadata), 'extra D2 controls')
        controllers.add(digest({k: v for k, v in case.items() if k not in route and k not in
                                ('name', 'condition', 'key', 'cmd', 'n', 'seed', 'noise_seed', 'evidence')}))
    require(len(controllers) == 1, 'mixed configuration')
    return names


def receipt(path, names):
    hashes = {}
    for line in path.read_text().splitlines():
        sha, name = line.split()
        require(name not in hashes and SHA256.fullmatch(sha), 'invalid output entry')
        hashes[name] = sha
    require(set(hashes) == {f'results/{name}.npz' for name in names}, 'output set mismatch')
    return hashes


def trial(path, case, role, plan_hash, stand):
    spec = case.copy()
    evidence = spec.pop('evidence', None)
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), 'duplicate NPZ field')
        boot = z['boot']
        require(boot.shape == () and boot.dtype.kind == 'b', 'boot type')
        spec.setdefault('boot', bool(boot))
        require(spec['boot'] == bool(boot) and digest(parse(str(z['case']))) == digest(spec),
                'worker case substitution')
        if evidence is not None:
            require(set(evidence) == {'role', 'case_id', 'policy_sha256', 'plan_hash', 'freeze'}
                    and all(SHA256.fullmatch(evidence[k]) for k in ('policy_sha256', 'plan_hash', 'freeze')),
                    'invalid registration')
            if role in ('candidate', 'off'):
                require(evidence['policy_sha256'] == spec['robust']['sha256'], 'wrong policy registration')
            require(evidence['role'] == role and case['name'] == evidence['case_id']+'--'+role
                    and all(str(z[k]) == v for k, v in evidence.items()), 'registration mismatch')
        require(str(z['worker_plan_sha256' if evidence is not None else 'plan_hash']) == plan_hash,
                'worker plan mismatch')
        if role in ('candidate', 'off'):
            require(str(z['rl_checkpoint']) == spec['robust']['sha256'] and 'robust_policy_raw' in z,
                    'missing policy evidence')
        else:
            require('robust_targets' not in z and 'rl_checkpoint' not in z, 'baseline used actor')
        require(bool(admission(z['arm0'])[0]), 'not Home at start')
        n = spec.get('n', 350)
        rows = z['rows']
        require(rows.ndim == 2 and rows.shape[1] == 59 and len(rows) > 0, 'missing motion history')
        loads = rows[n, 10:14].tolist() if len(rows) > n else None
    motion = rescore(path, spec, stand, role, windows=[(150, 350)], v2=True)
    if motion['status'] == 'PASS':
        require(motion['execution'] == 'finished' and motion['ticks'] == n+220
                and motion['final_hold'] >= 80 and len(motion['windows']) == 1
                and len(motion['windows'][0]['ratios']) == 2, 'insufficient measurements')
    return dict(name=spec['name'], key=spec['key'], release_loads_n=loads, **motion)


def audit(root, job, role, plan_sha256, stand_sha256, outputs_sha256):
    require(ID.fullmatch(job), 'invalid job')
    plan = read(checked_path(root, f'plans/{job}.json', plan_sha256))
    names = validate_plan(plan, role)
    hashes = receipt(checked_path(root, f'logs/{job}.outputs', outputs_sha256), names)
    with np.load(checked_path(root, 'src/home_gait/loaded_stand.npz', stand_sha256),
                 allow_pickle=False) as z:
        stand = dict(z)
    results = []
    for c in plan:
        name = 'results/'+c['name']+'.npz'
        path = checked_path(root, name, hashes[name])
        results.append(dict(sha256=hashes[name], **trial(path, c, role, plan_sha256, stand)))
    by_key = Counter(row['key'] for row in results if row['status'] == 'PASS')
    counts = {k: by_key[k] for k in COMPOUND}
    return dict(stage=0, scope='public_motion_only', role=role, job=job, plan_sha256=plan_sha256,
                stand_sha256=stand_sha256, outputs_sha256=outputs_sha256,
                motion_status='PASS' if min(counts.values()) == 4 else 'FAIL',
                passed=sum(counts.values()), required=len(SLOTS), by_direction=counts,
                aborted=sum(r['execution']=='aborted' for r in results), trials=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('job')
    p.add_argument('role', choices=ROLES)
    for key in ('plan', 'stand', 'outputs'):
        p.add_argument('--'+key+'-sha256', required=True)
    args = p.parse_args()
    try:
        report = audit(**vars(args))
        print(json.dumps(report, allow_nan=False))
    except (OSError, BadZipFile, KeyError, ValueError, TypeError, IndexError, EOFError,
            AssertionError, OverflowError, AttributeError) as e:
        print(json.dumps(dict(motion_status='INCOMPLETE', reason=str(e))))
        return 2
    return int(report['motion_status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
