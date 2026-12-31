"""Estimate XY support from the 45 rank-zero trials, using inverse raster centres.

A pixel is evidence of contact geometry. Even a 3/3 cell is an interpolation
estimate, never a continuous physics certificate. No XY hulls are filled.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from . import geometry as g
from .wide_geometry import digest, read


def _cells():
    """Positive and negative elementary simplices, indexed by one-based point ID."""
    index = {(i, j): n for n, (i, j) in enumerate(
        ((i, j) for i in range(9) for j in range(9-i)), 1)}
    for i in range(8):
        for j in range(8-i):
            b, c = index[i+1, j], index[i, j+1]
            yield index[i, j], b, c
            if i+j < 7:
                yield index[i+1, j+1], c, b


CELLS = np.array(list(_cells()))


def _branch(row):
    if row['root'] not in (-1, 1):
        raise ValueError('Unknown contact root')
    return {'side': 1, 'tip': 2, 'heel': 3}[row['feature']] * row['root']


def _owners(vertices, points):
    # Keep every incident cell on a shared edge. All must agree to count it.
    return np.stack([g.triangle.contains(cell, points) for cell in vertices])


@dataclass(frozen=True)
class _Table:
    step: float
    geo: int
    chart: int
    ambiguous: int
    extra: int
    owners: np.ndarray  # 64 x unique rank-0 pixels
    switch: np.ndarray
    hole: np.ndarray

    def summary(self, passed):
        unit = self.step**2

        def area(mask):
            return int(np.count_nonzero(mask))*unit

        votes = np.isin(CELLS, list(passed)).sum(1)
        unanimous = votes == 3
        good = unanimous & ~self.switch & ~self.hole
        hole = self.owners[self.hole].any(0)
        switch = self.owners[self.switch].any(0) & ~hole
        stable = ~(hole | switch)
        all_pass = ~self.owners[~unanimous].any(0)
        no_pass = ~self.owners[votes > 0].any(0)
        support = area(stable & all_pass)
        return dict(step_mm=self.step, geo_mm2=self.geo*unit, chart_mm2=self.chart*unit,
                    outside_mm2=(self.geo-self.chart)*unit,
                    ambiguous_mm2=self.ambiguous*unit, extra_mm2=self.extra*unit,
                    rank0_mm2=self.owners.shape[1]*unit, support_mm2=support,
                    unknown_mm2=self.chart*unit-support, switch_mm2=area(switch),
                    hole_mm2=area(hole), mixed_mm2=area(stable & ~all_pass & ~no_pass),
                    none_mm2=area(stable & no_pass), all_pass_mm2=area(all_pass),
                    pass_cells=int(good.sum()), switch_cells=int(self.switch.sum()),
                    hole_cells=int(self.hole.sum()), unsampled_cells=int((~self.owners.any(1)).sum()))


def _classify(layer, raster, forward):
    d = layer['diameter_mm']
    v = layer['vertices']
    grid = layer['lattice']
    ref = g.lattice(v)
    if (len(grid) != 45 or any(p['point'] != r['point'] or
            not np.allclose(p['q_deg'], r['q_deg'], atol=1e-8, rtol=0)
            for p, r in zip(grid, ref))):
        raise ValueError('Expected the ordered eight-division lattice')
    vertices = np.array([p['q_deg'] for p in grid])[CELLS-1]
    # Re-evaluate 45 vertices, 108 edge midpoints and 64 interior centroids.
    mids = [p['q_deg'] for p in g.lattice(v, 16) if any((w*16) % 2 for w in p['weights'])]
    probes = np.vstack(([p['q_deg'] for p in grid], mids, vertices.mean(1)))
    inside = g.triangle.contains(v, raster['q_deg'])
    q = raster['q_deg'][inside]
    xy = raster['xy_mm']
    ids = raster['pixel_id'][inside]
    count = np.bincount(ids, minlength=len(xy))
    if (len(count) != len(xy) or len(np.unique(xy, axis=0)) != len(xy)
            or not np.array_equal(np.unique(raster['pixel_id']), np.arange(len(xy)))):
        raise ValueError('Raster must use one pixel_id per distinct centre')

    hits = forward(np.vstack((probes, q)), d)
    for p, group in zip(grid, hits[:45], strict=True):
        if (not group or not p['solutions'] or _branch(group[0]) != _branch(p['solutions'][0])
                or not np.allclose(group[0]['xy_mm'], p['solutions'][0]['xy_mm'], atol=1e-6, rtol=0)):
            raise ValueError('Stored nominal vertex does not match the forward solver')
    primary = np.array([_branch(group[0]) if group else 0 for group in hits])
    # Inverse hits are ordered at fixed XY. Nominal rank is defined at fixed q,
    # which can have another XY with a lower friction requirement.
    rank0 = []
    for group, f, root, centre in zip(hits[len(probes):], raster['feature'][inside],
                                      raster['root'][inside], xy[ids], strict=True):
        match = [j for j, h in enumerate(group) if h['feature'] == f and h['root'] == root
                 and np.linalg.norm(np.subtract(h['xy_mm'], centre)) < 1e-4]
        if len(match) != 1:
            raise ValueError('Stored inverse does not round-trip to its contact')
        rank0.append(match[0] == 0)
    nominal = np.array(rank0, dtype=bool) & (count[ids] == 1)
    expected = primary[:45][CELLS-1]
    owner = _owners(vertices, np.vstack((probes, q)))
    if not owner.any(0).all():
        raise ValueError('Point inside the chart lacks an elementary cell')
    hole = owner[:, primary == 0].any(1)
    switch = ~hole & ((expected != expected[:, :1]).any(1)
                      | (owner & (expected[:, :1] != primary)).any(1))
    return _Table(float(raster['area_step_mm']), len(xy), int((count > 0).sum()),
                  int((count > 1).sum()), int((count == 1).sum()-nominal.sum()),
                  owner[:, len(probes):][:, nominal], switch, hole)


@lru_cache(maxsize=128)
def _table(lattice, lattice_sha, path, raster_sha, kernel, step):
    # Keys include the content hashes. Outcome sets are never cached.
    if digest(lattice) != lattice_sha or digest(path) != raster_sha:
        raise ValueError('Geometry evidence changed')
    with np.load(path, allow_pickle=False) as src:
        raster = dict(src)
    if raster['area_step_mm'].item() != step:
        raise ValueError('Raster spacing mismatch')
    return _classify(read(lattice), raster, lambda q, d: g.forward_many(q, d, kernel=kernel))


def estimate(root, d, passed, *, step_mm=None, prior=None):
    """Flat mm² estimates for one fixed D and a single outcome rule.

    Pass one-based IDs of successful nominal rank-zero points only, including
    the body guard for a guarded estimate. A missing fractional slice returns
    None. By default use the finest available raster and the adjacent D100–200
    study's pinned mapper with its updated preparation envelope.
    """
    if not np.isfinite(d) or not 50 <= d <= 250:
        raise ValueError('Expected 50 through 250 mm')
    if not isinstance(passed, (set, frozenset)) or any(
            isinstance(i, bool) or not isinstance(i, Integral) or not 1 <= i <= 45 for i in passed):
        raise ValueError('Pass a set of one-based nominal point IDs')
    if step_mm is not None and step_mm not in (.25, .5, 1.):
        raise ValueError('Expected a 0.25, 0.5 or 1 mm raster')
    folder = Path(root) / 'geometry'
    lattice = folder / f'lattice-{d:g}.json'
    for step in ([float(step_mm)] if step_mm is not None else [.25, .5, 1.]):
        source = folder if step == 1 else folder / f'xy-{step:g}mm'
        path = source / f'd{d:g}-xy.npz'
        if path.exists() or path.with_suffix('.json').exists():
            break
    else:
        if not float(d).is_integer() and step_mm is None:
            return None
        raise FileNotFoundError(f'Missing XY raster for D{d:g}')
    info = read(path.with_suffix('.json'))
    study = Path(prior) if prior is not None else folder.parent.parent / 'hug-diameter-20261215'
    kernel = g.load_kernel(study / 'geometry/kernel.js')
    if (info['diameter_mm'] != d or read(lattice)['diameter_mm'] != d or info['step_mm'] != step
            or info['kernel_sha256'] != hashlib.sha256(kernel.encode()).hexdigest()
            or info['lattice_sha256'] != digest(lattice) or info['raster_sha256'] != digest(path)):
        raise ValueError('XY raster provenance mismatch')
    table = _table(lattice, info['lattice_sha256'], path, info['raster_sha256'], kernel, step)
    result = table.summary(passed)
    if result['geo_mm2'] != info['valid_mm2'] or result['chart_mm2'] != info['covered_mm2']['study']:
        raise ValueError('Area differs from the original geometry union')
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('diameter', type=float)
    parser.add_argument('passed', type=int, nargs='*')
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--step-mm', type=float)
    args = parser.parse_args()
    print(json.dumps(estimate(args.root, args.diameter, set(args.passed),
                              prior=args.prior, step_mm=args.step_mm), indent=2))
