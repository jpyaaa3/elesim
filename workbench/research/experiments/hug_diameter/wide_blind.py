"""Generate independent off-grid tests after freezing the controller.

One batch per diameter. Bare invocation uses 18 seam and end-point probes.
--distributed covers only the remaining 5 mm intervals. Explicit diameters
append to the selected set, or replace it with --only. No outcomes are read.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import geometry as g
from . import wide_design as design
from .wide_geometry import digest


SEED = 84030217
DEFAULT = (51.75, 62.4, 62.5, 62.6, 83.424, 83.43, 99.9, 100.1, 127.4, 127.6,
           149.9, 150.1, 169.9, 170.1, 199.9, 200.1, 225.1, 249.9)


def _rng(seed, d):
    # Per-diameter stream is invariant to ordering, parallelism and additions.
    return np.random.Generator(np.random.PCG64([seed, round(d*10000)]))


def diameters(extra=(), *, distributed=False, only=False, seed=SEED):
    if not 0 <= seed < 2**32 or (distributed and only):
        raise ValueError('Expected a 32-bit seed and a single diameter selection')
    ds = [] if only else list(DEFAULT)
    if distributed:
        # Avoid the previous study's .5 mm probes as well as the primary grid.
        offsets = [j for j in range(750, 4251) if j % 500]
        ds = [(lo*1000 + int(_rng(seed, lo).choice(offsets)))/1000
              for lo in range(50, 250, 5) if not any(lo < d < lo+5 for d in DEFAULT)]
    ds.extend(map(float, extra))
    if not ds or len(set(ds)) != len(ds) or any(
            not 50 < d < 250 or d % 5 == 0 or float(f'{d:g}') != d for d in ds):
        raise ValueError('Use distinct non-primary diameters representable by the catalogue key D:g')
    return sorted(ds)


def _weights(rng):
    """Fixed strata independent of geometry, then a pool for geometry-only stresses."""
    probes = ['interior']*5
    w = list(.10 + .70*rng.dirichlet(np.ones(3), 5))
    for i in range(3):
        t = rng.uniform(.1, .9)
        w.append(np.roll([0., t, 1.-t], i))
        probes.append(f'edge_{i}')
    for i in range(3):
        u, v = rng.uniform(.004, .018, 2)
        w.append(np.roll([1.-u-v, u, v], i))
        probes.append(f'corner_{i}')
    pool = rng.dirichlet(np.ones(3), 384)
    edges = [np.roll([0., t, 1.-t], i) for i in range(3) for t in rng.uniform(.001, .999, 32)]
    weights = np.vstack((w, pool, edges))
    if np.any(np.max(abs(weights*8-np.rint(weights*8)), axis=1) < 1e-6):
        raise ValueError('Unexpected overlap with the nominal lattice')
    return weights, probes


def _select(weights, q, groups, probes):
    """Use contact geometry for stress slots, never commands or physical outcomes."""
    if not all(groups[:len(probes)]):
        raise ValueError('Missing contact in a fixed blind stratum')
    selected = [(i, 0, name) for i, name in enumerate(probes)]
    pool = [i for i in range(len(probes), len(groups)) if groups[i]]

    def take(name, score):
        i = min(pool, key=score)
        pool.remove(i)
        selected.append((i, 0, name))

    if len(pool) < 5:
        raise ValueError('Insufficient contact geometry for the stress probes')
    take('tight_q4', lambda i: q[i, 1])
    take('preparation', lambda i: groups[i][0]['preparation_margin_mm'])
    # Find neighbours on either side of a contact or multiplicity transition.
    branch = np.array([g._branch(groups[i][0]) for i in pool])
    multi = np.array([len(groups[i]) > 1 for i in pool])
    mask = branch[:, None] != branch[None, :]
    name = 'branch'
    if not mask.any():
        mask = multi[:, None] != multi[None, :]
        name = 'multiplicity'
    if mask.any():
        if multi.any():
            mask &= multi[:, None] | multi[None, :]
        a, b = np.nonzero(np.triu(mask, 1))
        idx = np.argmin(np.linalg.norm(weights[pool][a]-weights[pool][b], axis=1))
        left, right = pool[a[idx]], pool[b[idx]]
        for i in (left, right):
            selected.append((i, 0, name))
            pool.remove(i)
    else:
        take('mu_low', lambda i: groups[i][0]['mu_min'])
        take('mu_high', lambda i: -groups[i][0]['mu_min'])

    paired = next((i for i, _, _ in reversed(selected) if len(groups[i]) > 1), None)
    if paired is None:
        take('tight_q3', lambda i: q[i, 0])
    else:
        selected.append((paired, 1, 'alternate'))
    return selected


def points(planner, d, *, seed=SEED):
    """Return each sampled position via its unique inverse, as for a new XY query."""
    v = planner.vertices(d)
    weights, probes = _weights(_rng(seed, d))
    q = weights @ v
    groups = g.forward_many(q, d, kernel=planner.kernel)
    picks = _select(weights, q, groups, probes)
    xy = np.array([groups[i][rank]['xy_mm'] for i, rank, _ in picks])
    if np.any(np.linalg.norm(xy[:, None]-xy[None, :], axis=2) + np.eye(len(xy)) < 1e-6):
        raise ValueError('Repeated blind XY identity')
    points = []
    ids = {}
    # A second rank shares the point ID and original q but has its own XY.
    for (i, rank, label), (_, valid) in zip(picks, planner.invert(d, xy), strict=True):
        if len(valid) != 1:
            raise ValueError(f'D{d:g} {label} lacks a unique chart inverse')
        sol, w = valid[0]
        candidate = groups[i][rank]
        if (g._branch(sol) != g._branch(candidate)
                or np.linalg.norm(q[i]-sol['q_deg']) >= 1e-7
                or np.linalg.norm(weights[i]-w) >= 1e-7
                or np.linalg.norm(np.subtract(sol['xy_mm'], candidate['xy_mm'])) >= 1e-7):
            raise ValueError(f'D{d:g} {label} changed contact on inversion')
        point = dict(point=ids.setdefault(i, 101+len(ids)), q_deg=sol['q_deg'],
                     solutions=groups[i], weights=w.tolist(), rank=rank, probe=label,
                     generation_weights=weights[i].tolist())
        points.append(point)
    return points, dict(vertices=v, kernel_sha256=planner.chart.kernel_sha256,
                        pool_size=len(groups)-len(probes), pool_invalid=sum(not h for h in groups))


def experiments(planner, d, chosen):
    for p in chosen:
        (row, path), = design.plan_at(planner, d, p, rank=p['rank'])
        if row['method'] != 'wide':
            raise ValueError('Blind batches must use the frozen main method')
        row.update(probe=p['probe'], generation_weights=p['generation_weights'])
        yield design.place(row, d, 0, 0, 'blind'), path


def prepare(planner, root, d, *, seed=SEED):
    diameters([d], only=True, seed=seed)
    chosen, meta = points(planner, d, seed=seed)
    design.write(root, f'blind-{d:g}', d, experiments(planner, d, chosen),
                 design='wide-blind-v1', policy=design.strategy(d), sampling_seed=seed,
                 generator_sha256=digest(Path(__file__)), **meta)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('prior', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('extra', nargs='*', type=float)
    parser.add_argument('--seed', type=int, default=SEED)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--distributed', action='store_true')
    group.add_argument('--only', action='store_true')
    parser.add_argument('--list', action='store_true', help='Print keys without reading data or writing batches')
    args = parser.parse_intermixed_args(argv)
    ds = diameters(args.extra, distributed=args.distributed, only=args.only, seed=args.seed)
    if args.list:
        print(*(f'blind-{d:g}' for d in ds))
        return
    planner = design.Planner(args.prior)
    for d in ds:
        prepare(planner, args.root, d, seed=args.seed)


if __name__ == '__main__':
    main()
