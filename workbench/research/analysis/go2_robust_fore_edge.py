"""Offline forefoot edge and capture margin in matched brake traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_early_risk import traces
from .go2_robust_first_descent import TOES, require, checked_path, read

from ..experiments.go2_robust_fore_edge import margins, short_front

def inspect(z):
    c = json.loads(str(z['case']))
    n = c['n']
    phase = z['robust_phase'][n:]
    obs = z['robust_feedback'][n:]
    stamps = z['rl_clock'][n:]
    pos = z['rows'][:, 1:4]
    starts = [i for i in range(1, len(phase)-1)
              if phase[i] in TOES and phase[i-1] != phase[i] == phase[i+1]]
    result = dict(name=c['name'], key=c['key'], order=[phase[i][6:] for i in starts],
                  starts=starts, samples={})
    handoff = next((i for i in range(24, len(phase)) if phase[i] != 'decel'), None)
    result['trigger'] = False
    if handoff is not None:
        a = obs[handoff]
        t = int(stamps[handoff, 3])
        require(0 <= t <= n+handoff, 'late pose')
        result['trigger'] = short_front(a[40:].reshape(4,3), pos[t], a[6:9], a[5], a[12:16])
        result['handoff'] = handoff
    if len(starts) < 2 or any(phase[i] not in TOES[2:] for i in starts[:2]):
        return result
    for age in (-10, 0, 6, 12, 18, 24, 30, 36):
        i = starts[1] + age
        if i < 0 or i >= len(phase):
            continue
        tick = int(stamps[i, 3])
        require(0 <= tick <= i+n, 'noncausal IMU sample')
        a = obs[i]
        feet = a[40:52].reshape(4, 3)
        gap, capture, reserve = margins(feet, pos[tick], a[6:9])
        result['samples'][str(age)] = dict(tick=i, phase=str(phase[i]),
            reserve_mm=round(1000*reserve, 2), gap_mm=round(1000*gap, 2), capture_mm=round(1000*capture, 2),
            loads_N=a[12:16].round(2).tolist(), tilt_deg=np.rad2deg(a[3:5]).round(2).tolist())
    return result


def settlement(root, job):
    require(job in ('zt01','zt02','zt03','zt04'), 'training only')
    folder = root/job
    if (folder/'checks/training.json').exists():
        reg = read(folder/'checks/training.json')
        pairs = read(folder/'checks/settlement.json')['rows']
    else:
        report = read(folder/'checks/single-settlement.json')
        reg, pairs = report['result'], report['details']['rows']
    labels = {p[k]['name']: p[k]['passed'] for p in pairs for k in ('off','on')}
    for trial in reg['trials']:
        name = trial['case']
        if trial['block'] != 2:
            continue
        rel = 'results/'+name+'.npz'
        with np.load(checked_path(folder, rel, reg['files'][job+'/'+rel])) as z:
            row = inspect(z)
            require(row['name'] == name, 'case mismatch')
            yield dict(row, group=job, passed=labels.get(name), fault=str(z['fault']), path=job+'/'+rel)


def analyze(root):
    rows = []
    for path, group, r in traces(root):
        with np.load(path) as z:
            row = inspect(z)
        rows.append(dict(row, group=group, passed=r['passed'], path=str(path.relative_to(root))))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument("--settlement", nargs="+")
    args = parser.parse_args()
    rows = ([r for job in args.settlement for r in settlement(args.root, job)]
            if args.settlement else analyze(args.root))
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
