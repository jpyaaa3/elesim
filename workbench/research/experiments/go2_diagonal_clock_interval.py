"""Fit a conservative clock switch on paired left stops and evaluate it without refitting."""
import argparse
import csv
from pathlib import Path

import numpy as np


def choose(x, passes, eligible):
    # Only switch inside a sensor interval witnessed at both ends. Require three
    # rescued stops and reject intervals that spoil any previously passing gate group.
    rescue = ~passes[:, 0] & passes[:, 1]
    harm = (passes[:, 0] & ~passes[:, 1]) | (eligible[:, 0] & ~eligible[:, 1])
    best = (0, 0, 0)
    interval = None
    for j in range(x.shape[1]):
        values = np.unique(x[rescue, j])
        for idx, lower in enumerate(values):
            for upper in values[idx+1:]:
                inside = (x[:, j] >= lower) & (x[:, j] <= upper)
                positive = np.count_nonzero(inside & rescue)
                if positive < 3 or np.any(inside & harm):
                    continue
                # Reward support in multiple independently sampled left batches.
                batches = np.unique(np.flatnonzero(inside & rescue)//16)
                rank = (len(batches), positive, -np.count_nonzero(inside))
                if rank > best:
                    best = rank
                    interval = (j, np.nextafter(lower, -np.inf), upper)
    if interval is None:
        return np.array([[-1., 0., -1., -1., 0.]])
    j, lower, upper = interval
    return np.array([[j, lower, 1, 2, 0], [-1, 0, -1, -1, 0], [j, upper, 3, 4, 0],
                     [-1, 0, -1, -1, 1], [-1, 0, -1, -1, 0]], dtype=float)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'brake', 'alternate', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--frozen', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with np.load(a.data) as z:
        x, passes, eligible = (z[k] for k in ('x', 'passes', 'eligible'))
        train = ~z['test']
    if a.frozen:
        with np.load(a.frozen) as z:
            tree = z['clock_tree']
    else:
        tree = choose(x[train], passes[train], eligible[train])
        with np.load(a.brake) as z:
            archive = dict(z)
        with np.load(a.alternate) as z:
            archive.update(clock_tree=tree, clock_margin=.5, clock_alternate=z['best'][0])
        np.savez_compressed(a.out/'interval.npz', **archive)
    alt = np.zeros(len(x), bool)
    if len(tree) > 1:
        col = x[:, int(tree[0, 0])]
        alt = (col > tree[0, 1]) & (col <= tree[2, 1])
    folds = {'fresh':np.ones(len(x), bool)} if a.frozen else {'train':train,'reserved':~train}
    with (a.out/'interval.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(('split','count','switched','base_pass','rule_pass','rescued','lost','eligibility_lost'))
        for name, keep in folds.items():
            rule = passes[np.arange(len(x)), alt.astype(int)]
            writer.writerow((name, keep.sum(), (keep & alt).sum(), passes[keep,0].sum(), rule[keep].sum(),
                             (keep & rule & ~passes[:,0]).sum(), (keep & ~rule & passes[:,0]).sum(),
                             (keep & alt & ~eligible[:,1] & eligible[:,0]).sum()))


if __name__ == '__main__':
    main()
