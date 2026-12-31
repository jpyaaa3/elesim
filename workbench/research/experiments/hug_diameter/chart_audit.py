"""Audit an explicitly supplied D150 triangle against the fixed D100 geometry.

Reuse the original study's XY rasters. Measure fractional diameters independently
and write them under the new output only. No policy or physical outcomes enter.
"""
from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import geometry as g

EXTRA = (107.5, 122.5, 142.5)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_vertices(path, kernel):
    """Retain the supplied correspondence and check any explicitly locked root."""
    raw = json.loads(path.read_text())
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError('Require three D150 vertices in D100 correspondence order')
    rows = [r if isinstance(r, dict) else dict(q_deg=r) for r in raw]
    upper = [r['q_deg'] for r in rows]
    g.lattice(upper)
    if g.signed_area(upper) <= 0:
        raise ValueError('D150 triangle must preserve D100 orientation')
    for row, hits in zip(rows, g.forward_many(upper, 150, kernel=kernel), strict=True):
        if row.get('diameter_mm', 150) != 150 or not any(
                all(row[key] == hit[key] for key in ('feature', 'root', 'xy_mm') if key in row)
                for hit in hits):
            raise ValueError(f'Invalid D150 contact or root mismatch at {row["q_deg"]}')
    return upper


def _round_trip(grid, vertices, diameter, kernel):
    cases = [(point['point'], rank, hit) for point in grid
             for rank, hit in enumerate(point['solutions'])]
    if not cases:
        return dict(total=0, recovered=0, failures=[])
    inverse = g.inverse_many([row['xy_mm'] for _, _, row in cases], diameter, kernel=kernel)
    failures, errors, weights = [], [], []
    for (point, rank, row), candidates in zip(cases, inverse, strict=True):
        matches = [c['q_deg'] for c in candidates
                   if c['feature'] == row['feature'] and c['root'] == row['root']]
        if matches:
            q = min(matches, key=lambda value: math.dist(value, row['q_deg']))
            errors.append(math.dist(q, row['q_deg']))
            weights.append(float(g.triangle.weights(vertices, q).min()))
            if errors[-1] <= 1e-6 and weights[-1] >= -1e-9:
                continue
        failures.append(dict(point=point, rank=rank, reason='inverse_mismatch' if matches else 'missing_root'))
    return dict(total=len(cases), recovered=len(cases) - len(failures), failures=failures,
                max_q_error_deg=max(errors, default=None), min_weight=min(weights, default=None))


def _coverage(directory, output, diameter, vertices, kernel, inputs):
    stem = 'd' + str(diameter)
    file = directory / f'{stem}-xy.npz'
    layers = dict(study=vertices, d100=g.D100_VERTICES)
    if diameter in inputs['diameters']:
        with np.load(file, allow_pickle=False) as raster:
            metrics = g.area_metrics(raster, layers)
            if (metrics['step_mm'] != inputs['xy_step_mm'] or
                    metrics['valid_mm2'] != json.loads((directory / f'{stem}.json').read_text())['xy']['valid_mm2']):
                raise ValueError(f'{file} incompatible with recorded geometry')
    else:
        data = g.catalog(diameter, step=inputs['q_step_deg'], kernel=kernel)
        raster = g.xy_raster(diameter, step_mm=inputs['xy_step_mm'], kernel=kernel)
        metrics = g.area_metrics(raster, layers)
        target = output / 'extra'
        target.mkdir(exist_ok=True)
        file = target / file.name
        with file.open('xb') as stream:
            np.savez_compressed(stream, **raster)
        g._write(target / f'{stem}.json', dict(data, diameter_mm=diameter, triangles=layers, xy=metrics))
    return dict(metrics, raster_sha256=_hash(file))


def audit(geometry, vertices, output, *, extra=EXTRA, integer_sweep=False):
    if output.exists():
        raise FileExistsError(output)
    inputs = json.loads((geometry / 'inputs.json').read_text())
    kernel = g.load_kernel(geometry / 'kernel.js')
    if (inputs['kernel_sha256'] != hashlib.sha256(kernel.encode()).hexdigest()
            or inputs['mu_max'] != g.MANIFEST['mu_max']
            or not np.array_equal(inputs['lower'], g.D100_VERTICES)):
        raise ValueError('Wrong D100 or preparation kernel')
    if not all(100 < d < 150 for d in extra):
        raise ValueError('Extra cuts must be strictly between 100 and 150 mm')
    upper = read_vertices(vertices, kernel)
    lower = g.D100_VERTICES
    coords = (g.band_coordinates(lower, 100, kernel=kernel),
              g.band_coordinates(upper, 150, kernel=kernel))
    summary = dict(scope='Static geometry only. No physical or training admission.',
                   kernel_sha256=inputs['kernel_sha256'], vertices_sha256=_hash(vertices),
                   anchors=[dict(diameter_mm=d, vertices=v) for d, v in [(100, lower), (150, upper)]],
                   same_q_intersection_deg2=g.overlap_area(lower, upper), slices=[])
    output.mkdir(parents=True)
    cuts = set(range(100, 151, 5)) | set(extra)
    paths = []
    for d in sorted(cuts | (set(range(100, 151)) if integer_sweep else set())):
        d = int(d) if d == int(d) else d
        v = g.band_vertices(d, lower, upper, 100, 150, kernel=kernel, coordinates=coords)
        grid = g.grid_solutions(v, d, kernel=kernel)
        paths.append([p['solutions'] for p in grid])
        entry = dict(diameter_mm=d, vertices=v, signed_area_deg2=g.signed_area(v),
                     condition_number=float(np.linalg.cond(np.diff(v, axis=0))),
                     inversion=_round_trip(grid, v, d, kernel), **g._summary_grid(grid))
        if d in cuts:
            entry['xy'] = _coverage(geometry, output, d, v, kernel, inputs)
            g._write(output / f'lattice-{d}.json', dict(diameter_mm=d, vertices=v, lattice=grid))
        summary['slices'].append(entry)
        print(d, entry['valid'], entry['inversion']['recovered'], '/', entry['roots'], flush=True)
    jumps = [g._match_path(groups)['max_jump_mm'] if all(groups) else None for groups in zip(*paths)]
    summary['rank0_minimax_adjacent_xy_jump_mm_by_point'] = jumps
    g._write(output / 'summary.json', summary, pretty=True)
    return summary


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--vertices', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extra', nargs='*', type=float, default=EXTRA)
    parser.add_argument('--integer-sweep', action='store_true',
                        help='Also check q validity and inverse errors at each integer diameter')
    args = parser.parse_args(argv)
    result = audit(**vars(args))
    if any(row['valid'] != 45 or row['inversion']['failures'] for row in result['slices']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
