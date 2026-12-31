"""Paired load and tilt response after the first cancelled launch."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_receive_pulse import sources, trigger, read, require, checked_path, COHORT


def response(rows, k, toe):
    # Only post-command physical samples. These are not policy inputs.
    after = rows[k+1:k+21]
    require(len(after) == 20 and np.isfinite(after).all(), 'short response')
    load = after[:,10+toe]
    tilt = abs(after[:,4:6]).max(axis=1)
    return dict(impulse_ns=float(load[:6].sum()*.01), unloaded_ticks=int((load[:6]<=5).sum()),
                peak_tilt_deg=float(tilt.max()), tilt_at_60ms_deg=float(tilt[5]))


def audit(root):
    report = []
    for job in COHORT:
        folder = root/job
        records = read(folder/'checks/pulse.json')
        for (case, parent, before), row in zip(sources(root,job), records, strict=True):
            name = case['name']
            require(row['name'] == name and row['prior'] == before['sha'], 'wrong parent')
            path = checked_path(folder, 'results/'+name+'.npz', row['after']['sha'])
            t = trigger(before)
            if t is None:
                require(not row['active'] and before['passed'] and row['after']['passed'],
                        'changed control')
                continue
            k = t+case['n']
            veto, = [e for e in before['events'] if e['tick'] == t]
            toe, = veto['done']
            require(row['active'] == list(range(k,k+6)), 'wrong pulse duration')
            with np.load(parent,allow_pickle=False) as x, np.load(path,allow_pickle=False) as y:
                a,b = x['rows'],y['rows']
                np.testing.assert_array_equal(a[:k+1], b[:k+1])
                np.testing.assert_array_equal(x['write'][:k], y['write'][:k])
                require(not np.array_equal(x['write'][k],y['write'][k]), 'no motor effect')
                obs = x['robust_feedback'][k]
                report.append(dict(name=name,key=case['key'],tick=t,toe=toe,delay=veto['delay'],
                                   sensed_n=float(obs[12+toe]), actual_n=float(a[k,10+toe]),
                                   before=response(a,k,toe), after=response(b,k,toe),
                                   passed=row['after']['passed'], reason=row['after']['motion']['reason']))
    require(len(report)==7, 'missing cancellation')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.root),indent=2,allow_nan=False))
