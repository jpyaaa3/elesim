"""Paired report for the two residual MPPI diagnostics. No controller selection."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .go2_teacher96_compare import contents, require


def records(root, study, mode):
    report = json.loads(contents(root/'comparison/report.json'))
    section = report[study][mode]
    require(section['summary']['complete'], 'incomplete comparison')
    return {r['rank']: r for r in section['records']}


def paired(root, base):
    for mode in ('high', 'low'):
        prior = records(base, 'live', mode)
        new = records(root, 'live', mode)
        require(set(new) == set(prior) and len(new) == 12, 'different cohort')
        for rank, r in new.items():
            old = prior[rank]
            require(all(old[k] == r[k] for k in ('source_sha256', 'begin', 'end_exclusive', 'parent')),
                    'different window or original')
            a, b = old['after'], r['after']
            yield dict(rank=rank, mode=mode, event=r['event'], before=a['passed'], after=b['passed'],
                       before_vx_pct=a['vx_pct'], after_vx_pct=b['vx_pct'],
                       before_hold_ms=a['hold_ms'], after_hold_ms=b['hold_ms'],
                       reason=b['reason'], recovery_ticks=b['recovery_ticks'])


def metrics(root):
    with (root/'force/summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (root/'force/steps.csv').open() as f:
        steps = list(csv.DictReader(f))
    require(len(rows) == 8 and len(steps) == 8*98, 'incomplete restart data')
    for row in rows:
        block = [s for s in steps if all(s[k] == row[k] for k in ('run', 'rank', 'mode'))]
        for start, end in ((392,587), (508,516), (564,572)):
            selected = [s for s in block if start <= int(s['tick']) < end]
            weights = np.array([int(s['ticks']) for s in selected])
            require(sum(weights) == end-start, 'duration mismatch')
            for metric in ('measured_N', 'acceleration'):
                row[f'{metric}_{start}'] = np.average([float(s[metric]) for s in selected], weights=weights)
        yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    prior = args.base/'v2-review1267/verified'
    table, restart = [], []
    for run in (1270, 1271):
        root = args.base/f'v2-review{run}/verified'
        proof = json.loads(contents(root/'report.json'))['handoff']
        require(proof['limited'] and proof['front_transfer'] == (run == 1271), 'wrong variant')
        table.extend(dict(run=run, **row) for row in paired(root, prior))
        for row in metrics(root):
            if run == 1270 or row['run'] != '1268':
                restart.append(row)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (('limited12', table), ('limited_restart', restart)):
        with (args.out/(name+'.csv')).open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(data)


if __name__ == '__main__':
    main()
