"""Public training trajectories only. Distinguish arm command motion from servo drift."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import fingerprint, require


def exposure(z, case):
    n = case['n']
    command = z['rows'][:-1, 56:59]
    require(case['split'] in ('train', 'development') and 0 < n < len(command)
            and command[n-1].any() and not command[n:].any(), 'unexpected stop')
    force = z['domain_force']
    require(force.shape[1:] == (4,) and np.isfinite(force).all(), 'bad force')
    result = dict(group=case['group'], pose=case['pose'], mass_kg=float(z['domain_mass']),
                  pushed=bool(len(force)), push_after_stop=bool((force[:, 0] >= n).any()),
                  force_max_n=float(np.linalg.norm(force[:, 1:], axis=1).max(initial=0.)),
                  dynamic=case['dynamic'])
    if case['dynamic']:
        target, measured = z['arm_target'], z['arm_measured']
        require(target.shape == (len(command), 4) and measured.shape == (len(command), 12)
                and np.isfinite(target).all() and np.isfinite(measured).all(), 'missing arm')
        # The transition into the first uncommanded tick is reported separately.
        result.update(tracking=bool(z['arm_tracking_ok']),
                      moving_after_stop=bool(np.any(target[n:] != target[n])),
                      release_step_mm=float(1000*abs(target[n, 0]-target[n-1, 0])))
        for name, v in [('walk', measured[:n]), ('stop', measured[n:])]:
            result[name+'_linear_mm'] = float(np.ptp(v[:, 0])*1000)
            result[name+'_roll_deg'] = float(np.degrees(np.ptp(v[:, 1])))
    return result


def audit(folder):
    rail = folder.name == 'ra02'
    marker = 'rail-2141-b0-p' if rail else 'phase-p'
    hashes = {}
    for line in (folder/'logs'/(folder.name+'.outputs')).read_text().splitlines():
        digest, rel = line.split()
        if rel.endswith('.npz') and not rel.endswith('.credit.npz') and marker in rel:
            hashes[rel] = digest
    require(len(hashes) == (32 if rail else 128), 'incomplete public training experiment')
    rows = {}
    for rel, digest in hashes.items():
        path = folder/rel
        require(path.parent == folder/'results' and fingerprint(path) == digest, 'changed file')
        with np.load(path, allow_pickle=False) as z:
            case = json.loads(str(z['case']))
            require(path.stem == case['name'], 'wrong case')
            rows[rel] = exposure(z, case)
    arm = [r for r in rows.values() if r['dynamic']]
    summary = dict(groups=Counter(r['group'] for r in rows.values()), dynamic=len(arm),
                   pushed=sum(r['pushed'] for r in rows.values()),
                   push_after_stop=sum(r['push_after_stop'] for r in rows.values()),
                   arm_command_after_stop=sum(r['moving_after_stop'] for r in arm))
    for field in ('walk_linear_mm', 'walk_roll_deg', 'stop_linear_mm', 'stop_roll_deg',
                  'release_step_mm', 'mass_kg', 'force_max_n'):
        values = [r[field] for r in rows.values() if field in r and (field != 'force_max_n' or r['pushed'])]
        if values:
            summary[field] = [min(values), max(values)]
    return dict(summary=summary, rows=rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2, allow_nan=False))
