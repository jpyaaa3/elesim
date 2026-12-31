"""Check the measured support at deceleration and second placement for both offsets."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, require
from .go2_robust_brake_refit import _one
from .go2_robust_compare import matched_pair
from ..experiments.go2_robust_phase_pair import registered, SEEDS, jobs
from ..experiments.go2_robust_context import FEATURES


def support(root, job, plan, result):
    used = {t['case'] for t in result['trials'] if t['used'] and t['block']==2}
    rows = []
    for start in range(0, 128, 4):
        group = plan[start:start+4]
        values = []
        for a, b in (group[:2], group[2:]):
            if not {a['name'], b['name']} <= used:
                values.append(None)
                continue
            samples = []
            for c in (a, b):
                path = f"{job}/results/{c['name']}.credit.npz"
                with np.load(checked_path(root, path, result['files'][path]), allow_pickle=False) as z:
                    opt = z['options'][int(z['experiment'][0])]
                    require(opt[0]>=c['n'] and opt[1]==c['robust']['explore'], 'wrong intervention')
                    samples.append(opt)
            np.testing.assert_array_equal(samples[0][7:], samples[1][7:])
            require(samples[0][0]==samples[1][0] and {v[2] for v in samples}=={0,1}, 'unpaired')
            values.append(float(samples[0][7+FEATURES.index('diagonal')]))
        rows.append(dict(command=group[0]['key'], channel=group[0]['robust']['explore'],
                         family=group[0]['family'], stops=[c['n'] for c in group[::2]],
                         diagonal=values, opposite=None if None in values else values[0]*values[1]<0))
    return rows


def replay_pair(root, seed):
    plans, parents = registered(root, seed)
    names = jobs(seed, 'zq')
    results = [_one(root/name, plan, parent, prior, phase=True)
               for name, plan, parent, prior in zip(names, plans, jobs(seed, 'xc'), parents, strict=True)]
    require(matched_pair(*results)==seed, 'phase budgets differ')
    for job, plan, result in zip(names, plans, results, strict=True):
        rows = support(root, job, plan, result)
        folder = root/job/'checks'
        for name, data in [('support',rows), ('training',result)]:
            (folder/(name+'.json')).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        for ch in (3,4):
            flags = [row['opposite'] for row in rows if row['channel']==ch]
            print(job, ch, flags.count(True), 'opposite,', flags.count(None), 'unpaired of',len(flags))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    replay_pair(args.root, args.seed)
