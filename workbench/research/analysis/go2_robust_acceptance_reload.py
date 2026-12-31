"""Reload one frozen D2 actor in a clean interpreter using recorded sensors only."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from . import go2_robust_acceptance_registry as reg
from .go2_robust_acceptance_registry import Evidence, require
from .go2_robust_acceptance_sensors import _delivery
from .go2_robust_acceptance_trials import check_condition
from .go2_robust_motor import validate_output
from .go2_robust_training_audit import replay
from ..experiments import go2_robust_actor, go2_robust_binary, go2_robust_context


_MODULE = 'workbench.research.analysis.go2_robust_acceptance_reload'
_ROOT = Path(__file__).resolve().parents[3]
_LOAD = dict(actor=go2_robust_actor.read, binary=go2_robust_binary.load,
             context=go2_robust_context.load)


def _representatives(plan):
    """Choose before reading any score. Never substitute a later successful run."""
    chosen = {}
    for item in sorted(plan['cases'], key=lambda c: c['id']):
        if item['split'] == 'C_old' and item['group'] == 'F':
            key = item['key']
            require(key == item['condition']['key'] and 'candidate' in item['roles'],
                    'wrong F command or missing candidate')
            chosen.setdefault(key, item)
    require(set(chosen) == set(reg.COMPOUND), 'incomplete C_old F directions')
    return [chosen[key] for key in reg.COMPOUND]


def _outputs(arrays):
    # Include shapes, dtype and every newly inferred value. Comparing only the
    # peak error against the saved trace would miss differences between reloads.
    result = {}
    for name, value in arrays.items():
        a = np.asarray(value)
        result[name] = [a.dtype.str, a.shape, sha256(a.tobytes()).hexdigest()]
    return reg.digest(result)


def _weights(freeze, bind, mode):
    branch = freeze['selected']
    job = freeze['training'][branch]
    require(reg.ID.fullmatch(job) and mode in _LOAD, 'unknown training job or actor')
    initial = f'{job}/plans/initial.npz'
    timeline = reg.read(bind(f'{job}/results/{branch}.json'))
    files = freeze['files']
    digest = files[initial]
    w0, v0, step = _LOAD[mode](bind(initial), digest)
    require(step == 0 and not w0.any() and not v0.any(), 'wrong initialization')
    for i, row in enumerate(timeline):
        path = f'{job}/results/{branch}-v{i+1}.npz'
        bind(path)
        require(row['batch'] == i and row['from_sha256'] == digest
                and row['to_sha256'] == files[path], 'broken checkpoint chain')
        digest = files[path]
    key = freeze['policies']['candidate']['checkpoint']
    require(timeline and digest == files[key], 'candidate differs from final training weights')
    model = bind(key)
    w, v, updates = _LOAD[mode](model, digest)
    require(updates == len(timeline) and w.any() and v.any(), 'untrained checkpoint')
    return model, dict(mode=mode, updates=updates, initial=initial, checkpoint=key,
                       parameters=_outputs(dict(actor=w, critic=v)))


def _measure(request):
    from .go2_robust_acceptance import verify_record
    root = Path(request['root'])
    files = {'acceptance/freeze.json': request['freeze_hash']}
    freeze = reg.read(reg.checked_path(root, 'acceptance/freeze.json', request['freeze_hash']))
    pinned = freeze['files']

    def bind(name):
        path = reg.checked_path(root, name, pinned[name])
        files[name] = pinned[name]
        return path

    sources = reg.read(bind('acceptance/scorers.json'))
    require(sources == reg.scoring_sources(), 'changed reload or inference source')
    items = _representatives(reg.read(bind('acceptance/registered.json')))
    require([c['id'] for c in items] == [r['id'] for r in request['records']],
            'different registered reload inputs')
    policy = freeze['policies']['candidate']
    selected = freeze['policies'][freeze['selected']]
    require(policy['id'] == reg.policy_id(pinned, policy['files']) == selected['id']
            and policy['checkpoint'] == selected['checkpoint'] in policy['files'],
            'candidate bundle or selection changed')
    for name in policy['files']:
        bind(name)
    with np.load(bind(freeze['stand']), allow_pickle=False) as ref:
        stand = {k: ref[k] for k in ('feet', 'body', 'rpy')}
    require(stand['feet'].shape == (4, 3) and np.isfinite(stand['feet']).all(), 'Stand reference')
    ctx = SimpleNamespace(plan_hash=request['plan_hash'], freeze=freeze)
    trials, weights = [], None
    for item, record in zip(items, request['records'], strict=True):
        name = record['path']
        require(name not in files, 'reused reload trace')
        source = reg.checked_path(root, name, record['sha256'])
        files[name] = record['sha256']
        with np.load(source, allow_pickle=False) as z:
            c = reg.parse(str(z['case']))
            require(c['path'] == 'D2' and c['name'] == item['id']+'--candidate'
                    and 'robust_policy_raw' in z and 'robust_targets' in z, 'missing D2 trace')
            verify_record(z, dict(role='candidate', case=c), item, ctx)
            from ..support.go2_gen2_criteria import frozen_tail
            tail = frozen_tail(freeze, item)
            check_condition(item['condition'], c, tail=tail)
            mode = c['robust']['mode']
            if weights is None:
                model, weights = _weights(freeze, bind, mode)
            require(mode == weights['mode'] and int(z['rl_updates']) == weights['updates'],
                    'different inference checkpoint')
            n = c.get('n', 350)
            clocks = _delivery(z, c, stand)
            require(len(clocks) == n + tail and not str(z['fault']), 'missing complete brake trace')
            motor_error = validate_output(z, c)
            out = replay(z, c, model, stand['feet'], return_estimate=True)
            targets = out['robust_targets']
            trials.append(dict(id=item['id'], key=item['key'], ticks=len(clocks),
                               output_sha256=_outputs(out), brake_sha256=_outputs(dict(
                                   targets=targets[n:], raw=out['robust_policy_raw'][n:])),
                               brake_ticks=len(targets[n:]), motor_error=motor_error,
                               max_error=float(np.max(abs(targets-z['robust_targets'])))))
    return dict(files=files, bundle=policy['id'], weights=weights, trials=trials)


def _fresh_process(request):
    # Only this checkout's module is executable. Pass evidence paths as JSON on
    # stdin, never as an import path, a script name, or Python source.
    args = [sys.executable, '-B', '-m', _MODULE, '--worker']
    # The offline gait helpers import Sim and the protocol package. Never
    # inherit an attachment's PYTHONPATH or any staged trial directory.
    root, env = reg.verifier_environment()
    try:
        proc = subprocess.run(args, cwd=root, input=json.dumps(request, allow_nan=False),
                              text=True, capture_output=True, shell=False, timeout=180, env=env)
    except subprocess.SubprocessError as exc:
        raise ValueError('reload worker unavailable') from exc
    require(proc.returncode == 0, 'reload worker failed '+proc.stderr[-500:])
    result = reg.parse(proc.stdout)
    require(result['parent'] == os.getpid() and type(result['pid']) is int
            and result['pid'] > 0 and result['pid'] != os.getpid(), 'no independent interpreter')
    return result


def reload(ctx):
    """Compare the same eight full histories here and after process restart."""
    records = []
    for item in _representatives(ctx.plan):
        slot = item['id'], 'candidate'
        score = ctx.scores[slot]
        require(score['status'] in ('PASS', 'FAIL') and ctx.paths[slot] == ctx.root/score['path'],
                'missing registered reload trial '+item['id'])
        records.append(dict(id=item['id'], path=score['path'], sha256=score['sha256']))
    request = dict(root=str(ctx.root.resolve()), plan_hash=ctx.plan_hash,
                   freeze_hash=ctx.freeze_hash, records=records)
    local = _measure(request)
    fresh = _fresh_process(request)
    require(reg.digest(local) == reg.digest(fresh['measurements']), 'reload output mismatch')
    files = local.pop('files')
    return Evidence(True, files, dict(parent=os.getpid(), child=fresh['pid'], **local))


if __name__ == '__main__':
    require(sys.argv[1:] == ['--worker'], 'run through the acceptance verifier')
    print(json.dumps(dict(pid=os.getpid(), parent=os.getppid(),
                          measurements=_measure(reg.parse(sys.stdin.read()))), allow_nan=False))
