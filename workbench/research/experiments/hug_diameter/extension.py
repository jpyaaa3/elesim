"""Compare the D150–200 normalized q4 chart with direct D100–200 transport.

Use the study's fixed node0 kernel and admitted endpoints. Linear transport
means raw interpolation of total angles without any clipping to the band.
XY areas count each pixel once even when multiple contacts pass.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import chart_audit as audit
from . import geometry as g

EXTENDED = tuple(sorted((*range(150, 201, 5), 162.5, 187.5)))
DIRECT = (100, 125, 150, 175, 200)


def _read(path):
    return json.loads(path.read_text())


def _context(study):
    geometry = study / 'geometry'
    inputs = _read(geometry / 'inputs.json')
    kernel = g.load_kernel(geometry / 'kernel.js')
    if (inputs['kernel_sha256'] != sha256(kernel.encode()).hexdigest()
            or inputs['mu_max'] != g.MANIFEST['mu_max']
            or not np.array_equal(inputs['lower'], g.D100_VERTICES)
            or inputs['q_step_deg'] != 1 or inputs['xy_step_mm'] != 1):
        raise ValueError('Geometry kernel, angular or XY resolution changed')
    anchors = {100: g.D100_VERTICES, 150: audit.read_vertices(study / 'plans/vertex150.json', kernel),
               200: _read(study / 'plans/vertex200.json')}
    for v in anchors.values():
        g.lattice(v)
        if g.signed_area(v) <= 0 or np.any(np.diff(np.asarray(v)[:, 0]) <= 0):
            raise ValueError('Expected positive orientation in increasing q3 order')
    return inputs, kernel, anchors


def _grids(study, output, kernel, anchors):
    coords = {d: g.band_coordinates(v, d, kernel=kernel) for d, v in anchors.items()}
    for lower, cuts, directory in ((150, EXTENDED, output), (100, DIRECT, output / 'direct')):
        for d in cuts:
            v = g.band_vertices(d, anchors[lower], anchors[200], lower, 200, kernel=kernel,
                                coordinates=(coords[lower], coords[200]))
            grid = g.grid_solutions(v, d, kernel=kernel)
            if d == lower:
                earlier = _read(study / f'chart-tight/lattice-{d}.json')
                if v != earlier['vertices'] or grid != earlier['lattice']:
                    raise ValueError(f'D{d} differs from the established lower chart')
            yield lower, directory / f'lattice-{d}.json', dict(diameter_mm=d, vertices=v, lattice=grid)


def _admission(study, inputs, diameter, vertices, kernel):
    """Bind each selected endpoint to both the static screen and reset checks."""
    root = study / 'results'
    catalog = root / ('plans/catalog150' if diameter == 150 else 'catalog200')
    report_path = catalog / 'stages/catalog-screen/attempt-001/report.json'
    probe_path = root / f'probe{diameter}/probe.json'
    screen, probe = _read(report_path), _read(probe_path)
    if (screen['diameter_mm'] != diameter or probe['diameter_mm'] != diameter
            or screen['source']['kernel_sha256'] != inputs['kernel_sha256']
            or screen['simulation_context']['model_sha256'] != inputs['preparation']['model_sha256']
            or screen['mu_max'] != inputs['mu_max'] or screen['step_deg'] != inputs['q_step_deg']):
        raise ValueError('Screen is incompatible with the geometry')
    ready = [r for r in screen['results'] if r['static_ready']]
    chosen = [r for r in ready if r['preparation_margin_mm'] >= probe['margin_mm']
              and r['wrap_good_ticks'] >= probe['good_ticks']]
    if chosen != [{k: v for k, v in r.items() if k != 'restored'} for r in probe['rows']]:
        raise ValueError('Reset inputs differ from the screened candidates')
    stable = [r for r in probe['rows'] if len(r['restored']) == 21
              and all(s['admitted'] and not s['fault'] and not s['wrong'] for s in r['restored'])]
    selected = []
    fields = ('q_deg', 'xy_mm', 'feature', 'root', 'preparation_margin_mm', 'mu_min')
    for hits in g.forward_many(vertices, diameter, kernel=kernel):
        matches = [r for r in stable if hits and all(r[k] == hits[0][k] for k in fields)]
        if len(matches) != 1:
            raise ValueError(f'Unverified D{diameter} contact or reset')
        row = matches[0]
        selected.append({k: row[k] for k in (*fields, 'wrap_good_ticks', 'preparation_gap_mm')})
    return dict(diameter_mm=diameter, screen_sha256=audit._hash(report_path),
                probe_sha256=audit._hash(probe_path), criterion=screen['criterion'],
                candidates=len(screen['results']), static_ready=len(ready),
                extra_preference_8mm_85ticks=sum(r['preparation_margin_mm'] >= 8
                                               and r['wrap_good_ticks'] >= 85 for r in ready),
                probe_margin_mm=probe['margin_mm'], probe_good_ticks=probe['good_ticks'],
                probed=len(chosen), passed_reset=len(stable), post_restore_ticks=20, selected=selected)


def _mesh(grid):
    """Orientation of the 64 elementary triangles in the sampled rank-zero XY map."""
    points = {tuple(round(w * 8) for w in p['weights'][:2]): p for p in grid}
    signs = Counter()
    for i in range(8):
        for j in range(8 - i):
            tips = [(i, j)] + ([(i + 1, j + 1)] if i + j < 7 else [])
            for tip in tips:
                cell = [points[t] for t in (tip, (i + 1, j), (i, j + 1))]
                if not all(p['solutions'] for p in cell):
                    signs['missing'] += 1
                    continue
                q = g.signed_area([p['q_deg'] for p in cell])
                xy = g.signed_area([p['solutions'][0]['xy_mm'] for p in cell])
                signs['positive' if xy * q > 0 else 'negative' if xy * q < 0 else 'zero'] += 1
    return dict(signs)


def _describe(grid, vertices, diameter, kernel):
    hits = [r for p in grid for r in p['solutions']]
    return dict(vertices=vertices, signed_area_deg2=g.signed_area(vertices),
                condition_number=float(np.linalg.cond(np.diff(vertices, axis=0))),
                inversion=audit._round_trip(grid, vertices, diameter, kernel),
                branches=dict(Counter(g._branch(r) for r in hits)),
                min_preparation_margin_mm=min((r['preparation_margin_mm'] for r in hits), default=None),
                max_mu_min=max((r['mu_min'] for r in hits), default=None),
                missing_points=[p['point'] for p in grid if not p['solutions']],
                rank0_xy_orientation=_mesh(grid), **g._summary_grid(grid))


def _area(study, output, inputs, kernel, diameter, layers):
    """Use exactly the existing 1 mm raster, generating only the extra cuts."""
    directory = study / 'geometry'
    reference = audit._coverage(directory, output, diameter, layers['study'], kernel, inputs)
    if diameter not in inputs['diameters']:
        directory = output / 'extra'
    with np.load(directory / f'd{diameter}-xy.npz', allow_pickle=False) as raster:
        xy = g.area_metrics(raster, layers)
    xy['raster_sha256'] = reference['raster_sha256']
    # Distinguish an unsupported q cell from a second valid root at the same q.
    data = _read(directory / f'd{diameter}.json')
    valid = np.array(list(g._by_q(data['rows'])))
    axis = np.arange(-179.5, 0., 1.)
    all_cells = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    counts = {}
    for name, v in layers.items():
        supported = int(g.triangle.contains(v, valid).sum())
        inside = int(g.triangle.contains(v, all_cells).sum())
        counts[name] = dict(inside=inside, valid=supported, unsupported=inside - supported)
    return xy, counts


def _summarize(study, directory, lower, records, inputs, kernel, anchors, admissions):
    summary = dict(
        scope='Static, sampled geometry. Endpoint screens and reset probes alone do not certify motion or lift.',
        kernel_sha256=inputs['kernel_sha256'], vertices_sha256=audit._hash(study / 'plans/vertex200.json'),
        anchors=[dict(diameter_mm=d, vertices=anchors[d]) for d in (lower, 200)],
        endpoint_screen=[r for r in admissions if r['diameter_mm'] in (lower, 200)],
        same_q_intersection_deg2=g.overlap_area(anchors[lower], anchors[200]), slices=[])
    paths = []
    for record in records:
        d, v, grid = record['diameter_mm'], record['vertices'], record['lattice']
        paths.append([p['solutions'] for p in grid])
        alpha = (d - lower) / (200 - lower)
        linear = ((1 - alpha) * np.asarray(anchors[lower]) + alpha * np.asarray(anchors[200])).tolist()
        baseline = g.grid_solutions(linear, d, kernel=kernel)
        entry = dict(diameter_mm=d, **_describe(grid, v, d, kernel),
                     linear=_describe(baseline, linear, d, kernel))
        layers = dict(study=v, linear=linear, d100=anchors[100], d150=anchors[150], d200=anchors[200])
        if lower == 100:
            piecewise = study / 'chart-tight' if d <= 150 else directory.parent
            layers['piecewise'] = _read(piecewise / f'lattice-{d}.json')['vertices']
        entry['xy'], entry['q_cells_1deg'] = _area(study, directory, inputs, kernel, d, layers)
        summary['slices'].append(entry)
        print(lower, d, entry['valid'], entry['linear']['valid'],
              entry['xy']['covered_mm2']['study'], flush=True)
    tracks = [g._match_path(groups) if all(groups) else None for groups in zip(*paths)]
    summary['rank0_minimax_adjacent_xy_jump_mm_by_point'] = [
        t['max_jump_mm'] if t else None for t in tracks]
    summary['minimax_root_switches_by_point'] = [t['root_switches'] if t else None for t in tracks]
    g._write(directory / 'summary.json', summary, pretty=True)
    return summary


def generate(study, output, *, audit_existing=False):
    inputs, kernel, anchors = _context(study)
    if not audit_existing:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'direct').mkdir()
    elif any((directory / 'summary.json').exists() for directory in (output, output / 'direct')):
        raise FileExistsError('An extension summary already exists')
    admissions = [_admission(study, inputs, d, anchors[d], kernel) for d in (150, 200)]
    if admissions[0]['criterion'] != admissions[1]['criterion']:
        raise ValueError('Endpoint criteria differ')
    records = {150: [], 100: []}
    for lower, file, record in _grids(study, output, kernel, anchors):
        if audit_existing:
            if _read(file) != record:
                raise ValueError(f'Changed lattice {file}')
        else:
            g._write(file, record)
        records[lower].append(record)
    return [_summarize(study, directory, lower, records[lower], inputs, kernel, anchors, admissions)
            for lower, directory in ((150, output), (100, output / 'direct'))]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--audit-existing', action='store_true',
                        help='Validate previously materialized control lattices before adding summaries')
    results = generate(**vars(parser.parse_args()))
    if any(s['valid'] != 45 or s['inversion']['failures']
           for result in results for s in result['slices']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
