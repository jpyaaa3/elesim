"""Summarize independent angle, XY and nominal contact samples by diameter."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv

import numpy as np

from . import geometry as g
from .chart_audit import _round_trip
from .extension import _mesh
from .reuse import d100
from .roll_clearance import URDF
from .wide_geometry import Chart, digest, read, save
from .wide_geo_contacts import Transport
from .wide_geo_map import coverage, write_arrays


def quantiles(a):
    return np.percentile(a, [0, 5, 50, 95, 100]).tolist()


def describe(arrays, pick):
    """Describe contact roots. q count, XY pixel count and root count differ."""
    parts = {k: v[pick] for k, v in arrays.items()}
    q = parts['q_deg']
    branches = Counter(f'{k}:{r:+d}' for k, r in zip(parts['feature'], parts['root']))
    x = parts['xy_mm']
    return dict(roots=len(q), branches=dict(branches),
                q_range_deg=[q.min(0).tolist(), q.max(0).tolist()],
                xy_range_mm=[x.min(0).tolist(), x.max(0).tolist()],
                percentiles={k: quantiles(v) for k, v in parts.items()
                             if k == 'mu_min' or k.endswith('_mm') and v.ndim == 1
                             or k in ('proximal_arc_index', 'q3_room_deg', 'q4_room_deg')},
                # 0.1 mm is a diagnostic distance bin only, never a contact criterion.
                gripper_gap_le_0p1mm=int((parts['gripper_gap_mm'] <= .1).sum()),
                proximal_gap_gt_1mm=int((parts['proximal_gap_mm'] > 1).sum()),
                rigid_roll_separated=int((parts['roll_gap_bound_mm'] > 0).sum()))


def contacts(d, catalog, grid, transport):
    catalog_rows = [(0, rank, r) for group in g._by_q(catalog['rows']).values()
                    for rank, r in enumerate(group)]
    grid_rows = [(p['point'], rank, r) for p in grid for rank, r in enumerate(p['solutions'])]
    point, rank, rows = zip(*catalog_rows, *grid_rows)
    keys = ('q_deg', 'xy_mm', 'feature', 'root', 'mu_min', 'preparation_margin_mm',
            'terminal_s_mm', 'proximal_arc_index')
    data = {k: np.asarray([r[k] for r in rows]) for k in keys}
    q3, q4 = data['q_deg'].T
    data.update(point=np.array(point), rank=np.array(rank), q3_room_deg=180 + q3, q4_room_deg=180 + q4,
                **transport.evaluate(rows, d))
    return data


def old_strategy(chart, d, reference, preload):
    """Geometric locus only. These equations carry no command authorization."""
    q3 = float(reference + .25 * (d - 100))
    fibers = g._run('fibers', d, chart.kernel, points=[q3, -55.], step=.1)
    values = {}
    for name, angle, degrees, intervals in zip(('relief', 'd150_transfer'), (q3, -55.),
                                               (preload, 13.), fibers):
        row = dict(q3_deg=angle, q4_intervals_deg=intervals)
        if len(intervals) == 1:
            limit = intervals[0][0] - degrees
            row.update(q4_before_limit_deg=limit, q4_excess_deg=max(0., -180. - limit))
        values[name] = row
    return values


def summarize(chart, transport, output, d, reference, preload):
    source = output / f'lattice-{d}.json'
    lattice = read(source)
    v, grid = lattice['vertices'], lattice['lattice']
    if lattice['diameter_mm'] != d or v != chart.vertices(d):
        raise ValueError(f'Unexpected D{d} triangle')
    xy = read(output / f'd{d}-xy.json')
    raster = output / f'd{d}-xy.npz'
    if (xy['lattice_sha256'] != digest(source) or xy['kernel_sha256'] != chart.kernel_sha256
            or xy['raster_sha256'] != digest(raster)):
        raise ValueError(f'Wrong D{d} raster provenance')
    with np.load(raster, allow_pickle=False) as z:
        for k, value in coverage(z, v).items():
            if xy[k] != value:
                raise ValueError(f'Incorrect raster coverage D{d}')
    catalog = g.catalog(d, step=1., kernel=chart.kernel)
    arrays = contacts(d, catalog, grid, transport)
    target = output / f'd{d}-contacts.npz'
    write_arrays(target, **arrays)
    on_grid, top = arrays['point'] > 0, arrays['rank'] == 0
    occupied = arrays['q_deg'][~on_grid & top]
    if len(occupied) != catalog['stages']['preparation_clear']:
        raise ValueError('q cell count differs from final admission')
    q = np.arange(-179.5, 0., 1.)
    all_q = np.stack(np.meshgrid(q, q), axis=-1).reshape(-1, 2)
    total = int(g.triangle.contains(v, all_q).sum())
    inside = int(g.triangle.contains(v, occupied).sum())
    xy0 = arrays['xy_mm'][on_grid & top]
    spacing = np.linalg.norm(xy0[:, None] - xy0[None, :], axis=2)[np.triu_indices(len(xy0), 1)]
    if not (len(xy0) == 45 and spacing.min() > 1e-6):
        raise ValueError(f'Incomplete or repeated D{d} nominal contact')
    return dict(diameter_mm=d, vertices=v, contacts_sha256=digest(target), stages=catalog['stages'],
                xy=xy, q_valid_deg2=len(occupied), q_chart_deg2=g.signed_area(v),
                q_chart_pixels=total, q_inside_valid_pixels=inside,
                min_nominal_spacing_mm=float(spacing.min()), rank0_orientation=_mesh(grid),
                inversion=_round_trip(grid, v, d, chart.kernel),
                chart_condition=float(np.linalg.cond(np.diff(v, axis=0))),
                sampled_q=describe(arrays, ~on_grid), lattice=describe(arrays, on_grid),
                nominal=describe(arrays, on_grid & top),
                legacy_loci=old_strategy(chart, d, reference, preload))


def continuity(output, slices):
    last = None
    for row in slices:
        d = row['diameter_mm']
        previous, last = last, read(output / f'lattice-{d}.json')['lattice']
        if previous is None:
            continue
        def change(a, b, key):
            return float(np.linalg.norm(np.subtract(a[key], b[key])))
        pairs = [(a['solutions'][0], b['solutions'][0]) for a, b in zip(previous, last, strict=True)]
        row['from_previous_mm'] = dict(
            switches=sum(g._branch(a) != g._branch(b) for a, b in pairs),
            max_q_jump_deg=max(change(a, b, 'q_deg') for a, b in pairs),
            max_xy_jump_mm=max(change(a, b, 'xy_mm') for a, b in pairs),
            max_nearest_xy_jump_mm=max(min(change(a, b, 'xy_mm') for b in p['solutions'])
                                       for (a, _), p in zip(pairs, last, strict=True)))


def compact(row):
    xy = row['xy']
    n = row['nominal']
    p = n['percentiles']
    return dict(diameter_mm=row['diameter_mm'], q_valid_deg2=row['q_valid_deg2'],
                q_chart_deg2=row['q_chart_deg2'], xy_valid_mm2=xy['valid_mm2'],
                xy_chart_mm2=xy['covered_mm2']['study'], xy_unique_in_chart_mm2=xy['unique_in_chart_mm2'],
                q_scan_roots=row['sampled_q']['roots'], nominal=n['roots'],
                extra_roots=row['lattice']['roots'] - n['roots'],
                min_nominal_spacing_mm=row['min_nominal_spacing_mm'],
                mu_min_median=p['mu_min'][2], mu_min_max=p['mu_min'][4],
                min_q4_room_deg=p['q4_room_deg'][0], min_home_gap_mm=p['home_gap_mm'][0],
                min_prep_margin_mm=p['preparation_margin_mm'][0],
                min_roll_bound_mm=p['roll_gap_bound_mm'][0],
                min_protected_gap_mm=p['protected_gap_bound_mm'][0],
                max_proximal_gap_mm=p['proximal_gap_mm'][4],
                gripper_gap_le_0p1mm=n['gripper_gap_le_0p1mm'], rigid_roll_separated=n['rigid_roll_separated'])


def run(study, output, workers):
    chart = Chart(study)
    transport = Transport(chart.kernel)
    reference, q4 = np.median(np.rad2deg(d100()[:, -1, 2:]) * 5, axis=0)
    lower, _ = g._bands(np.array([reference]), 100, chart.kernel)
    preload = float(lower[0] - q4)

    def scan(d):
        return summarize(chart, transport, output, d, reference, preload)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        slices = []
        for row in pool.map(scan, range(50, 251)):
            slices.append(row)
            if row['diameter_mm'] % 5 == 0:
                print(row['diameter_mm'], row['sampled_q']['roots'], row['inversion']['recovered'],
                      row['nominal']['rigid_roll_separated'], flush=True)
    continuity(output, slices)
    report = dict(schema='hug-wide-geometry-v1', scope='Static samples only. No dynamic admission.',
                  kernel_sha256=chart.kernel_sha256, physics_urdf_sha256=digest(URDF),
                  preparation_assets_sha256=transport.prep['model_sha256'],
                  q_step_deg=1., xy_step_mm=1., percentiles=[0, 5, 50, 95, 100],
                  mu_limit=g.MANIFEST['mu_max'], relief_reference_deg=float(reference),
                  relief_preload_deg=preload, slices=slices)
    save(output / 'summary.json', report)
    rows = [compact(r) for r in slices]
    table = output / 'geometry.csv'
    if table.exists():
        with table.open(newline='') as stream:
            if list(csv.DictReader(stream)) != [{k: str(v) for k, v in r.items()} for r in rows]:
                raise ValueError('Conflicting table')
    else:
        with table.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    options = parser.parse_args()
    run(options.study, options.output, options.workers)
