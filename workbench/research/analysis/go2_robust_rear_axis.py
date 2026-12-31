"""Reconstruct unloaded rear-foot corrections and verify paired physical effects."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_robust_swing_axis as swing
from .go2_robust_brake_swap import (read, checked_path, require, fingerprint, immutable,
                                    check_pair, v)
from ..experiments.go2_robust_rear_axis import RearAxis

REPORT = '5dcadae13ae5a85cc7b7b6e6920e12c364c710f3316a5956615e8a82a08c3cc7'


def cases(prior):
    return [dict(c, name='rear-'+c['name']) for c in swing.cases(prior)
            if c['r_axis_direction'] == 1]


def replay(raw, n):
    probe = RearAxis(swing.Probe(), 1)
    h = np.array([float(raw['r_heading'])])
    rows = raw['rows'][n:]
    for t in range(69, 91):
        r = rows[t]
        quat = Rotation.from_euler('xyz', r[4:7], degrees=True).as_quat()
        body = np.r_[r[1:4], quat[[3,0,1,2]]][None]
        probe.goals(np.array([t*.01]), r[None,20:32], None, None,
                    r[44:56].reshape(1,4,3), r[None,10:14], body, h)
    trace = np.asarray(probe.trace)
    late = trace[11:,4:]
    landing = np.flatnonzero(rows[80:,12] > 1.)
    end = min(int(landing[0]), 11) if landing.size else 11
    require(end > 0 and not late[:,np.arange(12)%4 != 2].any()
            and not late[end:].any() and late[:end].any(axis=1).all()
            and np.max(abs(trace[:,4:])) <= .035, 'invalid rear extension')
    return trace, end


def audit(folder, prior, dry):
    parent = folder.parent/'jg25'
    hashes = {r['name']:r['sha256'] for r in read(
        checked_path(parent, 'checks/assessment.json', REPORT))}
    registry = folder/'plans/jg27.json'
    roster = cases(prior)
    require(len(roster) == 7 and read(registry) == roster, 'wrong cohort')
    ref = v._load(folder/'src/home_gait/loaded_stand.npz')
    results = []
    for c in roster:
        name, n = c['name'], c['n']
        base = name.removeprefix('rear-')
        p = checked_path(parent, 'results/'+base+'.npz', hashes[base])
        old = v._load(p)
        path = p if dry else folder/'results'/(name+'.npz')
        raw = old if dry else v._load(path)
        trace, end = replay(raw, n)
        np.testing.assert_allclose(trace[:11], old['r_swing_axis'][:11], atol=2e-6, rtol=0)
        effect = check_pair(raw, old, n, not dry)
        if not dry:
            require(json.loads(str(raw['case'])) == c and
                    str(raw['plan_hash']) == fingerprint(registry), 'unregistered trial')
            np.testing.assert_allclose(raw['r_swing_axis'][:len(trace)], trace, atol=2e-6, rtol=0)
            require(not raw['r_swing_axis'][len(trace):,4:].any(), 'late command')
            require(effect['first_write'] == 80, 'wrong intervention time')
        score, issues = v.home_score(path, c, n)
        if score['completed']:
            ready = v.measured_stop(raw['rows'], ref)
            np.testing.assert_array_equal(ready, raw['rows'][:,9])
            hold, extra = v.stand_window(ready[n+1:], n)
            score.update(hold)
            issues.extend(extra)
        results.append(dict(name=name, sha256=fingerprint(path), effect=effect,
                            score=score, violations=sorted(issues), extra_ticks=end,
                            passed=bool(score['completed'] and not issues)))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('prior', type=Path)
    cli.add_argument('--prepare', action='store_true')
    args = cli.parse_args()
    if args.prepare:
        immutable(args.folder/'plans/jg27.json', cases(args.prior), create=True)
    rows = audit(args.folder, args.prior, args.prepare)
    path = args.folder/'checks'/('dry.json' if args.prepare else 'assessment.json')
    path.write_text(json.dumps(rows, indent=1, allow_nan=False, default=lambda x:x.item())+'\n')
    print(len(rows), sum(x['passed'] for x in rows), [x['extra_ticks'] for x in rows])
