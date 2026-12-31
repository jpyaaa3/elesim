"""Disjoint wall-clock attribution for the measured MPPI return studies."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, require
from .go2_robust_handover_budget import audit, intervals, load


def split(a):
    t = a['t']
    h = dict(zip(a['handover_fields'], a['handover_ms'].T, strict=True))
    # Only these calls are sequential in Driver.step and controller.step.
    # _sample includes payload and COM. _torques includes all solver calls,
    # swing and damping. Pending GPU work overlaps the host and is not added.
    parts = dict(command=t['command'], reader=h['read_walk_snapshot'],
                 takeover=h['take_running_gait'], sample=h['_sample'],
                 solver_calls=t['solver'], torque_other=h['_torques']-t['solver'])
    parts['other_controller'] = t['controller']-sum(parts.values())
    parts.update(contacts=t['contacts'], physics=t['physics'])
    return parts


def summarize(parts, total):
    matrix = np.column_stack(list(parts.values()))
    require(np.all(np.isfinite(matrix)) and np.all(matrix >= 0.), 'invalid nested clocks')
    np.testing.assert_allclose(matrix.sum(axis=1), total, atol=1e-7, rtol=0)
    return dict(n=len(total), over10=int(np.sum(total > 10)), mean_ms=float(np.mean(total)),
                mean_parts_ms={k:float(np.mean(v)) for k,v in parts.items()})


def report(root):
    result = {}
    for job, cases in audit(root, True).items():
        cohorts = dict(first=[], subsequent=[], held=[])
        for key, row in cases.items():
            path, = (root/job/'results').glob(f'*-{key}-*.npz')
            a = load(checked_path(root/job, 'results/'+path.name, row['sha256']))
            parts = split(a)
            for i, end, following, held in intervals(a):
                require(int(following.sum()+held.sum()) == end-i-1, 'missing tick')
                for label, mask in [('first',[i]), ('subsequent',following), ('held',held)]:
                    cohorts[label].append((a['tick'][mask], {k:v[mask] for k,v in parts.items()}))
        result[job] = {}
        for label, group in cohorts.items():
            total = np.concatenate([x for x,_ in group])
            spans = {k:np.concatenate([p[k] for _,p in group]) for k in group[0][1]}
            result[job][label] = summarize(spans, total)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.root), indent=2, allow_nan=False))
