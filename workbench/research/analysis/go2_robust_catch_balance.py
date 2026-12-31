"""Pre-register and replay the first loaded diagonal effort study."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_brake_swap import (read, checked_path, require, fingerprint, immutable,
                                    check_pair, plan, v)
from ..experiments.go2_robust_catch_balance import MODES, offset

REPORT = '868e5d13f578a8e9814e16fac00d6001bea54eb7d07b818d4277658dbec7f343'


def cases(prior):
    for c in plan(prior):
        if c['r_swap'] == 'both':
            for mode in MODES:
                yield dict(c, name=mode+'-'+c['name'], r_catch=mode)


def replay(raw, n, mode):
    trace = []
    for t, r in enumerate(raw['rows'][n:-1]):
        if t >= 20:
            rot = Rotation.from_euler('xyz', r[4:7], degrees=True)
            change = offset(mode, t, r[20:32], r[10:14], rot, float(raw['r_heading']))
            trace.append(np.r_[t, change])
    return np.asarray(trace)


def audit(folder, prior, dry, parent=None):
    if parent is None:
        parent = folder.parent/'jg24'
    src = read(checked_path(parent, 'checks/assessment.json', REPORT))
    hashes = {r['name']: r['sha256'] for r in src}
    registry = folder/'plans/jg26.json'
    roster = list(cases(prior))
    require(len(roster) == 28 and read(registry) == roster, 'wrong cohort')
    ref = v._load(folder/'src/home_gait/loaded_stand.npz')
    np.testing.assert_array_equal(ref['kp'], np.full(12, 90.))
    results = []
    for c in roster:
        name, mode, n = c['name'], c['r_catch'], c['n']
        base = name.split('-', 1)[1]
        p = checked_path(parent, 'results/'+base+'.npz', hashes[base])
        old = v._load(p)
        path = p if dry else folder/'results'/(name+'.npz')
        raw = old if dry else v._load(path)
        trace = replay(raw, n, mode)
        require(len(trace) >= 2 and np.max(abs(trace[:, 1:])) <= .010,
                'invalid effort window')
        changed = np.flatnonzero(np.any(trace[:, 1:], axis=1))
        if mode != 'zero':
            require(len(changed) and changed[0] == 1 and changed[-1] <= 19,
                    'expected first support at +21')
        else:
            require(not len(changed), 'contaminated control')
        if not dry:
            require(json.loads(str(raw['case'])) == c and str(raw['plan_hash']) == fingerprint(registry),
                    'unregistered trial')
            np.testing.assert_array_equal(raw['r_swap_indices'], old['r_swap_indices'])
            np.testing.assert_allclose(raw['r_catch_trace'], trace, atol=2.e-6, rtol=0)
        effect = check_pair(raw, old, n, mode != 'zero' and not dry)
        if mode != 'zero' and not dry:
            require(effect['first_write'] == 21, 'wrong first intervention')
        score, issues = v.home_score(path, c, n)
        if score['completed']:
            ready = v.measured_stop(raw['rows'], ref)
            np.testing.assert_array_equal(ready, raw['rows'][:, 9])
            hold, extra = v.stand_window(ready[n+1:], n)
            score.update(hold)
            issues.extend(extra)
        results.append(dict(name=name, sha256=fingerprint(path), effect=effect,
                            active_ticks=len(changed), score=score, violations=sorted(issues),
                            passed=bool(score['completed'] and not issues)))
    return results


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('prior', type=Path)
    cli.add_argument('--prepare', action='store_true')
    args = cli.parse_args()
    f = args.folder
    if args.prepare:
        (f/'plans').mkdir(parents=True, exist_ok=True)
        immutable(f/'plans/jg26.json', list(cases(args.prior)), create=True)
    rows = audit(f, args.prior, args.prepare)
    path = f/'checks'/('dry.json' if args.prepare else 'assessment.json')
    path.write_text(json.dumps(rows, indent=1, allow_nan=False, default=lambda x:x.item())+'\n')
    print(len(rows), sum(x['passed'] for x in rows), [x['active_ticks'] for x in rows])
