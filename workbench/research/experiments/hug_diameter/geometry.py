"""Offline multi-diameter C-band geometry in the D100 node0 frame.

All XY coordinates are solver millimetres, q3/q4 are total degrees. Static
validity includes the Home→Extend envelope only. Closing, lifting and holding
require physical tests. The XY inverse is a multi-start local numerical solve.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

from workbench.research.experiments.hug_c import triangle

POLICY = Path(__file__).resolve().parents[4] / 'payload/data/policies/hug-d100'
MANIFEST = json.loads((POLICY / 'manifest.json').read_text())
D100_VERTICES = tuple(tuple(row['q_deg']) for row in MANIFEST['anchors'])
DIAMETERS = tuple(range(90, 201, 5))
_ENVELOPE = re.compile(r'^const PREPARATION_COLLISION=(.*);$', re.MULTILINE)


def load_kernel(path=None):
    """Use only the pinned mapper's code, optionally with recomputed envelope data."""
    raw = (POLICY / 'kernel.js').read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST['files']['kernel.js']:
        raise ValueError('D100 solver checksum mismatch')
    pinned = raw.decode()
    if path is None:
        return pinned
    from workbench.research.experiments.hug_c.source import validate_preparation

    updated = Path(path).read_text()
    if _ENVELOPE.sub('', pinned) != _ENVELOPE.sub('', updated) or len(_ENVELOPE.findall(updated)) != 1:
        raise ValueError('Only the preparation envelope may differ from the D100 solver')
    data = json.loads(_ENVELOPE.search(updated).group(1))
    validate_preparation(data)
    if data.get('solver_origin_offset_mm') != MANIFEST['solver_origin_offset_mm'] or not data.get('parts'):
        raise ValueError('Expected the current node0-frame preparation envelope')
    literal = json.dumps(data, separators=(',', ':'), allow_nan=False)
    return _ENVELOPE.sub(lambda _: f'const PREPARATION_COLLISION={literal};', pinned)


def _run(operation, diameter_mm, kernel=None, **params):
    if not math.isfinite(diameter_mm) or diameter_mm <= 0:
        raise ValueError('Require a finite positive diameter in mm')
    payload = dict(operation=operation, diameter=float(diameter_mm), mu=MANIFEST['mu_max'], **params)
    driver = Path(__file__).with_suffix('.js').read_text()
    code = ('const INPUT=' + json.dumps(payload, allow_nan=False) + ';\n'
            + (kernel if kernel is not None else load_kernel()) + '\n' + driver)
    output = subprocess.check_output(['node'], input=code, text=True, timeout=180)
    return json.loads(output)


def _points(points):
    values = np.asarray(points, float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError('Expected finite pairs of coordinates')
    return values.tolist()


def forward_many(q_points, diameter_mm, *, kernel=None):
    """Return all passing roots per q, sorted by mu. Unsupported q returns an empty list."""
    return _run('forward', diameter_mm, kernel, points=_points(q_points))


def forward(q_deg, diameter_mm, *, kernel=None):
    return forward_many([q_deg], diameter_mm, kernel=kernel)[0]


def inverse_many(xy_points, diameter_mm, *, kernel=None):
    """Seed every feature/sign across the negative q4 half-plane and recheck forward."""
    seeds = [dict(kind=kind, branch=branch, q4=q4)
             for kind in ('side', 'tip', 'heel') for branch in (-1, 1)
             for q4 in range(-175, 0, 15)]
    return _run('inverse', diameter_mm, kernel, points=_points(xy_points), seeds=seeds)


def inverse(xy_mm, diameter_mm, *, kernel=None):
    """No result means the local search found no valid solution, not a global proof."""
    return inverse_many([xy_mm], diameter_mm, kernel=kernel)[0]


def lattice(vertices=D100_VERTICES, divisions=8):
    """Same one-based lexicographic point IDs as mobile_manipulation.d100_grid."""
    if not isinstance(divisions, int) or divisions < 1:
        raise ValueError('Require a positive number of triangle subdivisions')
    vertices = np.asarray(vertices, float)
    triangle.weights(vertices, vertices)  # finite, 3×2 and nondegenerate
    rows = []
    for i in range(divisions + 1):
        for j in range(divisions + 1 - i):
            w = np.array([i, j, divisions - i - j]) / divisions
            rows.append(dict(point=len(rows) + 1, weights=w.tolist(), q_deg=(w @ vertices).tolist()))
    return rows


def catalog(diameter_mm, *, step=1., kernel=None):
    """Cumulative q-cell counts and *all* feasible contact centres at the cell midpoints."""
    if not (.1 <= step <= 10 and 180 / step == round(180 / step)):
        raise ValueError('Angle step must divide 180 and be in [0.1, 10] degrees')
    return _run('catalog', diameter_mm, kernel, step=step)


def diagnose_many(q_points, diameter_mm, *, kernel=None):
    """Report the first filter with no surviving root, including invalid input angles."""
    return _run('diagnose', diameter_mm, kernel, points=_points(q_points))


# Geometry-only design candidates. Vertex order follows a checked q deformation,
# independently of the order returned by the per-diameter area optimizer.
D150_VERTICES = ((-70.5, -141.5), (-18.5, -142.5), (-9.5, -137.5))
ALTERNATE_VERTICES = ((-70.5, -141.5), (-18.5, -143.), (-8.5, -136.5))


def transported(diameter_mm, upper=D150_VERTICES):
    if not 100 <= diameter_mm <= 150:
        raise ValueError('No extrapolation outside the D100–D150 deformation')
    alpha = (diameter_mm - 100.) / 50.
    return ((1 - alpha) * np.asarray(D100_VERTICES) + alpha * np.asarray(upper)).tolist()


def _xy_candidates(diameter_mm, step_mm):
    """Uniform XY pixel centres in the entire quadrant, excluding impossible first contacts.

    As in inverseContactPose, squaring |(cx+k, cy+25)| = |k+R+35|
    determines k=25/tan(q3/10). The proximal normal must lie on its
    [q3, q3/5] arc. This broad phase never consults a sampled q catalog.
    """
    if not .25 <= step_mm <= 10 or 500 / step_mm != round(500 / step_mm):
        raise ValueError('XY step must divide 500 and be in [0.25, 10] mm')
    axis = np.arange(step_mm / 2, 500, step_mm)
    cx, y = np.meshgrid(axis, axis)
    dy = y - MANIFEST['solver_origin_offset_mm'] + 25
    offset = diameter_mm / 2 + 35
    with np.errstate(divide='ignore', invalid='ignore'):
        q3 = 10 * np.arctan(50 * (cx - offset) / (offset**2 - cx**2 - dy**2))
        k = 25 / np.tan(q3 / 10)
        theta = np.arctan2(dy / (k + offset), (cx + k) / (k + offset))
    ok = ((cx**2 + y**2 <= 500**2) & (q3 < 0) & (q3 >= -np.pi - 1e-9)
          & (theta >= q3 - 1e-9) & (theta <= q3 / 5 + 1e-9))
    return np.column_stack((-cx[ok], y[ok]))


def xy_raster(diameter_mm, *, step_mm=1., kernel=None):
    """Area quadrature with one vote per XY pixel, even for multi-valued inverses."""
    points = _xy_candidates(diameter_mm, step_mm)
    hits, indices = [], []
    for offset in range(0, len(points), 16384):
        groups = inverse_many(points[offset:offset + 16384], diameter_mm, kernel=kernel)
        for i, group in enumerate(groups, offset):
            hits.extend(group)
            indices.extend([i] * len(group))
    pixels = np.unique(indices)
    if not hits:
        raise ValueError('No valid XY pixels found at this resolution')
    return dict(area_step_mm=step_mm, xy_mm=points[pixels],
                pixel_id=np.searchsorted(pixels, indices),
                **{key: np.array([r[key] for r in hits])
                   for key in ('q_deg', 'feature', 'root', 'mu_min')})


def area_metrics(raster, triangles):
    """Coverage masks are unions over poses having the same centre."""
    q = raster['q_deg']
    size = len(raster['xy_mm'])
    masks = {key: triangle.contains(vertices, q) for key, vertices in triangles.items()}
    if 'd100' in masks:
        for other in ('maximum', 'transported'):
            if other in masks:
                masks['d100_and_' + other] = masks['d100'] & masks[other]
    covered = {key: len(np.unique(raster['pixel_id'][mask])) for key, mask in masks.items()}
    step = float(raster['area_step_mm'])
    return dict(step_mm=step, valid_mm2=size * step**2,
                extra_solutions=len(q) - size,
                covered_mm2={key: n * step**2 for key, n in covered.items()},
                fraction={key: n / size for key, n in covered.items()})


def signed_area(vertices):
    a, b, c = np.asarray(vertices, float)
    return float(triangle.cross(b - a, c - a)) / 2


def overlap_area(first, second):
    """Exact polygonal q intersection. CAD-valid area is tabulated separately."""
    poly = [np.asarray(p, float) for p in first]
    clip = np.asarray(second, float)
    sign = np.sign(signed_area(clip))
    if not sign:
        return 0.
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        result = []
        for i, current in enumerate(poly):
            prev = poly[i - 1]
            u = sign * triangle.cross(b - a, prev - a)
            v = sign * triangle.cross(b - a, current - a)
            if (u >= 0) != (v >= 0):
                result.append(prev + u / (u - v) * (current - prev))
            if v >= 0:
                result.append(current)
        poly = result
    return abs(float(sum(triangle.cross(p, poly[i - 1]) for i, p in enumerate(poly)))) / 2


def _write(path, data, *, pretty=False):
    with Path(path).open('x') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False,
                  indent=2 if pretty else None, separators=None if pretty else (',', ':'))
        stream.write('\n')


def grid_solutions(vertices, diameter_mm, *, kernel=None):
    grid = lattice(vertices)
    groups = diagnose_many([p['q_deg'] for p in grid], diameter_mm, kernel=kernel)
    return [dict(p, **group) for p, group in zip(grid, groups, strict=True)]


def _branch(row):
    return f"{row['feature']}:{row['root']:+d}"


def _by_q(rows):
    # JS solve orders roots by mu, preserving emission order even for equal mu.
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row['q_deg']), []).append(row)
    return groups


def _summary_grid(grid):
    from collections import Counter
    return dict(total=len(grid), valid=sum(bool(p['solutions']) for p in grid),
                roots=sum(len(p['solutions']) for p in grid),
                failures=dict(Counter(p['failed_stage'] for p in grid if p['failed_stage'])))


def _slice(diameter, output, kernel, upper, step, pixel):
    from collections import Counter
    data = catalog(diameter, kernel=kernel, step=step)
    groups = _by_q(data['rows'])
    _, selection = triangle.select([rows[0] for rows in groups.values()], step, seed=42)
    triangles = dict(maximum=selection['vertices_total_deg'], d100=D100_VERTICES)
    if 100 <= diameter <= 150:
        triangles.update(transported=transported(diameter, upper),
                         alternate=transported(diameter, ALTERNATE_VERTICES))
    grids = {name: grid_solutions(vertices, diameter, kernel=kernel)
             for name, vertices in triangles.items()}
    q = np.array(list(groups))
    areas = {name: dict(triangle_deg2=abs(signed_area(vertices)),
                        intersection_d100_deg2=overlap_area(D100_VERTICES, vertices),
                        inside_valid_q_cells=int(triangle.contains(vertices, q).sum()))
             for name, vertices in triangles.items()}
    raster = xy_raster(diameter, step_mm=pixel, kernel=kernel)
    xy = area_metrics(raster, triangles)
    coarse = area_metrics(xy_raster(diameter, step_mm=pixel * 2, kernel=kernel), triangles)
    prefix = output / f'd{diameter}'
    with (output / f'd{diameter}-xy.npz').open('xb') as stream:
        np.savez_compressed(stream, **raster)
    summary = dict(diameter_mm=diameter, stages=data['stages'], triangles=triangles,
                   q_area=areas, q_min=q.min(0).tolist(), q_max=q.max(0).tolist(),
                   roots=dict(Counter(_branch(r) for r in data['rows'])),
                   multi_root_q_cells=sum(len(rows) > 1 for rows in groups.values()),
                   grids={name: _summary_grid(grid) for name, grid in grids.items()},
                   xy=xy, xy_coarse=coarse)
    primary = 'transported' if 'transported' in grids else 'maximum'
    _write(prefix.with_suffix('.json'), dict(summary, rows=data['rows'], selection=selection,
           lattice_basis=primary, lattice=grids.pop(primary), other_lattices=grids))
    return summary, groups


def sample(output, *, kernel, diameters=DIAMETERS, upper=D150_VERTICES, step=1., pixel=1.):
    output.mkdir(parents=True, exist_ok=True)
    _write(output / 'vertices.json', upper)
    _write(output / 'alternate.json', ALTERNATE_VERTICES)
    _write(output / 'inputs.json', dict(
        diameters=list(diameters), q_step_deg=step, xy_step_mm=pixel, seed=42,
        kernel_sha256=hashlib.sha256(kernel.encode()).hexdigest(),
        d100_sha256=MANIFEST['files']['kernel.js'], mu_max=MANIFEST['mu_max'],
        upper=upper, lower=D100_VERTICES, alternate=ALTERNATE_VERTICES,
        preparation={k: v for k, v in json.loads(_ENVELOPE.search(kernel).group(1)).items()
                     if k != 'parts'}), pretty=True)
    for d in diameters:
        result, _ = _slice(d, output, kernel, upper, step, pixel)
        print(d, result['stages']['preparation_clear'], result['xy']['valid_mm2'],
              result['grids'].get('transported', {}).get('valid'), flush=True)


def _bands(q3, diameter, kernel):
    intervals = _run('fibers', diameter, kernel, step=.1, points=q3.tolist())
    if any(len(parts) != 1 for parts in intervals):
        raise ValueError('Missing or disconnected q4 support at a vertex')
    limits = np.array([parts[0] for parts in intervals])
    if np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError('Degenerate q4 support at a vertex')
    return limits[:, 0], limits[:, 1]


def band_coordinates(vertices, diameter_mm, *, kernel=None):
    """Locate each vertex within its connected admissible q4 interval at fixed q3."""
    v = np.asarray(vertices, float)
    lo, hi = _bands(v[:, 0], diameter_mm, kernel)
    if np.any(v[:, 1] < lo - 1e-7) or np.any(v[:, 1] > hi + 1e-7):
        raise ValueError('Vertex outside its contact band')
    return np.clip((v[:, 1] - lo) / (hi - lo), 0, 1)


def band_vertices(diameter_mm, lower, upper, low_mm, high_mm, *, kernel=None,
                  normalized=True, coordinates=None):
    """Map three corresponding vertices, never project individual grid points.

    The normalized map transports the relative q4 location in each local band.
    The comparison mode just clips the linearly transported vertex to that
    band. The resulting affine chart is invertible when its area stays positive.
    All queries still require their own forward contact and triangle checks.
    """
    if not low_mm < high_mm or not low_mm <= diameter_mm <= high_mm:
        raise ValueError('No extrapolation outside the two training diameters')
    a, b = np.asarray(lower, float), np.asarray(upper, float)
    if not (signed_area(a) > 1e-8 and signed_area(b) > 1e-8):
        raise ValueError('Expected consistently oriented, nondegenerate triangles')
    if diameter_mm in (low_mm, high_mm):
        return (a if diameter_mm == low_mm else b).tolist()
    t = (diameter_mm - low_mm) / (high_mm - low_mm)
    vertices = (1 - t) * a + t * b
    lo, hi = _bands(vertices[:, 0], diameter_mm, kernel)
    if normalized:
        if coordinates is None:
            coordinates = (band_coordinates(a, low_mm, kernel=kernel),
                           band_coordinates(b, high_mm, kernel=kernel))
        u, v = coordinates
        vertices[:, 1] = lo + ((1 - t) * u + t * v) * (hi - lo)
    else:
        vertices[:, 1] = np.clip(vertices[:, 1], lo, hi)
    if not signed_area(vertices) > 1e-8:
        raise ValueError('Deformation folds or collapses the interpolation triangle')
    return vertices.tolist()


def _compare_bands(left, right):
    common = sorted(left.keys() & right.keys())
    distances = []
    for q in common:
        pairs = (math.dist(a['xy_mm'], b['xy_mm']) for a in left[q] for b in right[q]
                 if _branch(a) == _branch(b))
        distances.append(min(pairs, default=math.inf))
    matched = [x for x in distances if math.isfinite(x)]
    return dict(common_q_cells=len(common), same_branch_cells=len(matched),
                same_branch_min_shift_mm_p50_p95_max=(
                    np.percentile(matched, [50, 95, 100]).tolist() if matched else None))


def side_discriminant(q_deg):
    """Return D* and b for disc=b(D*−D) on the D100 side-contact chart.

    With k(q)=25 cot(q/10), the five-link displacement is the rotation of
    (k,25) by q minus (k,25). Projecting the two segments onto the terminal
    normal gives d=D/2+35.46+k4+(k3−k4)cos(q4). Thus a²−d² factors linearly.
    """
    q3, q4 = np.deg2rad(np.asarray(q_deg, float)).T
    k3, k4 = 25 / np.tan(q3 / 10), 25 / np.tan(q4 / 10)
    cosine = np.cos(q4)
    return (-70.46 - k3 * (1 + cosine) - k4 * (1 - cosine),
            .46 + (k4 - k3) * (1 - cosine))


def side_limit():
    """Numerical upper bound over all of the shipped q triangle, not just samples."""
    a, b, c = D100_VERTICES
    if not (a[0] < b[0] < c[0] and a[1] > b[1] > c[1] and
            b[0] < np.interp(b[1], [c[1], a[1]], [c[0], a[0]]) and a[1] < a[0]):
        raise ValueError('Recheck D100 boundary monotonicity')
    # D* is increasing in q3, so its maximum is on AC. Traverse C→A in
    # 0.001° q4 intervals. Bound the positive factors independently at the
    # appropriate endpoint of each interval. k4>k3 throughout, hence b>0.
    q4 = np.linspace(c[1], a[1], 12001)
    q3 = np.interp(q4, [c[1], a[1]], [c[0], a[0]])
    k3, k4 = -25 / np.tan(np.deg2rad([q3, q4]) / 10)
    cosine = np.cos(np.deg2rad(q4))
    bound = -70.46 + k3[:-1] * (1 + cosine[1:]) + k4[1:] * (1 - cosine[:-1])
    limits, factors = side_discriminant(D100_VERTICES)
    return dict(upper_bound_mm=float(bound.max()), q4_interval_deg=float(q4[1] - q4[0]),
                anchor_limits_mm=limits.tolist(),
                anchor_xy_speed_mm_per_mm_at_100=(.5 * np.sqrt(1 + factors / (limits - 100))).tolist(),
                scope='Necessary condition for side intersections only. No tip/heel or collision guarantee.')


def _match_path(groups):
    """Minimize the worst consecutive XY jump without ever using a physical outcome."""
    states = [(0., [groups[0][0]])]
    for group in groups[1:]:
        next_states = []
        for row in group:
            choices = [(max(cost, math.dist(path[-1]['xy_mm'], row['xy_mm'])), path + [row])
                       for cost, path in states]
            next_states.append(min(choices, key=lambda pair: pair[0]))
        states = next_states
    cost, path = min(states, key=lambda pair: pair[0])
    return dict(max_jump_mm=cost, root_switches=sum(_branch(a) != _branch(b)
                for a, b in zip(path, path[1:])),
                contacts=[dict(feature=r['feature'], root=r['root'], xy_mm=r['xy_mm'],
                               proximal_arc_index=r['proximal_arc_index'],
                               terminal_s_mm=r['terminal_s_mm']) for r in path])


def _chart_checks(output, kernel, upper, maximum, alternate=ALTERNATE_VERTICES):
    """Compare q-area selection with linear transport and two q4-band charts."""
    normalized = (band_coordinates(D100_VERTICES, 100, kernel=kernel),
                  band_coordinates(maximum, 150, kernel=kernel))
    stats, paths = {}, {}
    for d in range(100, 151):
        charts = dict(linear=transported(d, upper),
                      alternate=transported(d, alternate),
                      maximum_linear=transported(d, maximum))
        for mode in ('normalized', 'clipped'):
            try:
                charts['maximum_' + mode] = band_vertices(
                    d, D100_VERTICES, maximum, 100, 150, kernel=kernel,
                    normalized=mode == 'normalized', coordinates=normalized)
            except ValueError as error:
                stats.setdefault('maximum_' + mode, []).append(dict(diameter_mm=d, error=str(error)))
        points = [point['q_deg'] for v in charts.values() for point in lattice(v)]
        solutions = iter(forward_many(points, d, kernel=kernel))
        file = output / f'd{d}-xy.npz'
        areas = {}
        if file.exists():
            with np.load(file, allow_pickle=False) as raster:
                areas = area_metrics(raster, dict(charts, d100=D100_VERTICES,
                                                 maximum=maximum))['covered_mm2']
        for name, v in charts.items():
            rows = [next(solutions) for _ in range(45)]
            entry = dict(diameter_mm=d, vertices=v, signed_area_deg2=signed_area(v),
                         condition_number=float(np.linalg.cond(np.diff(v, axis=0))),
                         valid=sum(map(bool, rows)), roots=sum(map(len, rows)),
                         missing=[i for i, group in enumerate(rows, 1) if not group],
                         xy_area_mm2=areas.get(name))
            stats.setdefault(name, []).append(entry)
            paths.setdefault(name, []).append(rows)
    result = {}
    for name, rows in stats.items():
        tracks = {}
        if len(paths.get(name, [])) == 51:
            for i, groups in enumerate(zip(*paths[name]), 1):
                if all(groups):
                    tracks[i] = _match_path(groups)
        jumps = [t['max_jump_mm'] for t in tracks.values()]
        result[name] = dict(slices=rows, complete_tracks=len(tracks),
                            jumps_mm_p50_p95_max=np.percentile(jumps, [50, 95, 100]).tolist()
                            if jumps else None,
                            vertex_tracks={key: tracks.get(i)
                                           for key, i in zip('ABC', (45, 9, 1))})
    return result


def summarize(output, kernel):
    """Use the saved rasters without recomputing or replacing their observations."""
    inputs = json.loads((output / 'inputs.json').read_text())
    if hashlib.sha256(kernel.encode()).hexdigest() != inputs['kernel_sha256']:
        raise ValueError('Mismatched geometry input kernel')
    summaries, groups, adjacent = {}, {}, []
    for d in sorted(inputs['diameters']):
        page = json.loads((output / f'd{d}.json').read_text())
        groups[d] = _by_q(page.pop('rows'))
        del page['lattice'], page['other_lattices']
        summaries[d] = page
    for i, d in enumerate(summaries):
        for other in list(summaries)[i + 1:]:
            a, b = [summaries[x]['triangles']['maximum'] for x in (d, other)]
            adjacent.append(dict(lower_mm=d, upper_mm=other,
                                 maximum_intersection_deg2=overlap_area(a, b),
                                 **_compare_bands(groups[d], groups[other])))
    # q3 ordering maps proximal, middle and extended anchors. Do not rely on
    # the seeded selector's arbitrary order or assume branches coincide.
    maximum = sorted(summaries[150]['triangles']['maximum'])
    summary = dict(inputs=inputs, diameters=list(summaries.values()), overlaps=adjacent,
                   charts=_chart_checks(output, kernel, inputs['upper'], maximum),
                   scope='Geometry only. Same-sign root tracking is a sample comparison. '
                         'No continuous contact, path, policy or physical certification.')
    _write(output / 'summary.json', summary, pretty=True)
    return summary


def current_kernel(output):
    """Rebuild only the preparation data from the current URDF and presets."""
    from workbench.research.analysis.rebuild_mapper_collision import preparation_envelope, rebuild
    from workbench.research.experiments.hug_c.source import read_kernel

    envelope = preparation_envelope(node0_frame=True)
    kernel = rebuild(load_kernel(), envelope)
    # hug_c.read_kernel requires the two mapper delimiters. Match the minimal
    # function-only file used by hug_pipeline, without the old saved map.
    cut = kernel.index('const CONTACT_OVERLAP_TOL_MM=')
    with (output / 'mapper.html').open('x') as stream:
        stream.write(kernel[:cut] + 'let current=null;\n' + kernel[cut:] + 'function muLimit(){}\n')
    with (output / 'kernel.js').open('x') as stream:
        stream.write(kernel)
    exported, _ = read_kernel(output / 'mapper.html', require_preparation=True)
    if exported != kernel or kernel != load_kernel(output / 'kernel.js'):
        raise ValueError('Rebuilt mapper disagrees with the pinned contact functions')
    return kernel


def fixed_xy_controls(output, kernel):
    """Pair imposed D100 XY and fixed-q controls, independent of replay outcomes."""
    reference = json.loads((output / 'd100.json').read_text())['other_lattices']['d100']
    xy = [point['solutions'][0]['xy_mm'] for point in reference]
    controls = []
    for d in DIAMETERS:
        grid = json.loads((output / f'd{d}.json').read_text())['other_lattices']['d100']
        inverse_groups = inverse_many(xy, d, kernel=kernel)
        records = []
        for source, same_q, solutions in zip(reference, grid, inverse_groups, strict=True):
            nominal = source['solutions'][0]
            for row in solutions:
                row['in_d100_triangle'] = bool(triangle.contains(D100_VERTICES, [row['q_deg']])[0])
            records.append(dict(point=source['point'], xy_mm=nominal['xy_mm'],
                                q_deg=nominal['q_deg'], nominal_root=nominal['root'],
                                fixed_xy_inverse=solutions,
                                same_q_xy_distance_mm=[math.dist(c['xy_mm'], nominal['xy_mm'])
                                                       for c in same_q['solutions']],
                                same_q_rejection=same_q['failed_stage']))
        controls.append(dict(diameter_mm=d, fixed_xy_solved=sum(map(bool, inverse_groups)),
                             fixed_xy_in_d100=sum(any(c['in_d100_triangle'] for c in group)
                                                  for group in inverse_groups),
                             same_q_solved=sum(bool(p['solutions']) for p in grid), rows=records))
    return controls


def audit(output, kernel):
    _write(output / 'controls.json', fixed_xy_controls(output, kernel), pretty=True)
    _write(output / 'side-limit.json', side_limit(), pretty=True)
    summary = json.loads((output / 'summary.json').read_text())
    checks = []
    for d in (100, 110, 125, 140, 150, 200):
        triangles = next(r['triangles'] for r in summary['diameters'] if r['diameter_mm'] == d)
        if d <= 150:
            chart = summary['charts']['maximum_normalized']['slices'][d - 100]
            if 'vertices' in chart:
                triangles['maximum_normalized'] = chart['vertices']
        metrics = area_metrics(xy_raster(d, step_mm=.5, kernel=kernel), triangles)
        checks.append(dict(diameter_mm=d, **metrics))
    _write(output / 'resolution.json', checks, pretty=True)


def screened_charts(output, kernel, report_path):
    """Repeat the geometric comparison using the D150 catalog admission results."""
    screen = json.loads(Path(report_path).read_text())
    inputs = json.loads((output / 'inputs.json').read_text())
    digest = hashlib.sha256(kernel.encode()).hexdigest()
    if (screen['schema'] != 'elesim-c-hug-catalog-preflight' or screen['diameter_mm'] != 150
            or screen['step_deg'] != inputs['q_step_deg'] or screen['mu_max'] != inputs['mu_max']
            or screen['source']['kernel_sha256'] != digest or digest != inputs['kernel_sha256']
            or screen['simulation_context']['model_sha256'] != inputs['preparation']['model_sha256']):
        raise ValueError('D150 physical screen does not match geometry')
    expected = json.loads((output / 'd150.json').read_text())['rows']
    fields = ('q_deg', 'xy_mm', 'feature', 'root')
    if len(expected) != len(screen['results']) or any(
            row[key] != observed[key] for row, observed in zip(expected, screen['results'])
            for key in fields):
        raise ValueError('D150 admission poses differ from geometric catalog')
    admitted = [r for r in screen['results'] if r['static_ready']]
    # Additional margins rank anchor candidates only. They do not redefine
    # physical success, and an admitted vertex does not certify its interior.
    robust = [r for r in admitted if r['preparation_margin_mm'] >= 8 and r['wrap_good_ticks'] >= 85]
    upper = [*D150_VERTICES[:2], (-12.5, -136.5)]
    alternate = [*D150_VERTICES[:2], (-10.5, -138.5)]
    for label, candidates in [('screened', admitted), ('admitted', robust)]:
        _, selection = triangle.select(candidates, screen['step_deg'], seed=inputs['seed'])
        maximum = sorted(selection['vertices_total_deg'])
        checks = _chart_checks(output, kernel, upper, maximum, alternate)
        _write(output / f'{label}-charts.json', dict(selection=selection, linear=upper,
               alternate=alternate, maximum=maximum, charts=checks), pretty=True)
    _write(output / 'inversion.json', check_inversion(kernel, checks['maximum_normalized']['slices']),
           pretty=True)
    extension_study(output, kernel, maximum)


def check_inversion(kernel, slices):
    """Check every contact root, including all chart boundaries and vertices."""
    results = []
    for d in (100, 110, 125, 140, 150):
        vertices = slices[d - 100]['vertices']
        groups = grid_solutions(vertices, d, kernel=kernel)
        cases = [row for group in groups for row in group['solutions']]
        inverses = inverse_many([row['xy_mm'] for row in cases], d, kernel=kernel)
        errors, recovered = [], []
        for case, candidates in zip(cases, inverses, strict=True):
            targets = [row['q_deg'] for row in candidates if _branch(row) == _branch(case)]
            if not targets:
                raise ValueError(f'D{d} inverse lost contact root {case}')
            nearest = min(targets, key=lambda q: math.dist(q, case['q_deg']))
            errors.append(float(np.linalg.norm(np.subtract(nearest, case['q_deg']))))
            recovered.append(nearest)
        results.append(dict(diameter_mm=d, total=len(cases), max_q_error_deg=max(errors),
                            min_weight=float(triangle.weights(vertices, recovered).min()),
                            extra_solutions=sum(map(len, inverses)) - len(cases)))
    return results


def extension_study(output, kernel, admitted):
    """Probe two future D200 spacing choices without asserting policy coverage."""
    goal = sorted(json.loads((output / 'd200.json').read_text())['triangles']['maximum'])
    results = []
    for d0, start in ((100, D100_VERTICES), (150, admitted)):
        coords = (band_coordinates(start, d0, kernel=kernel),
                  band_coordinates(goal, 200, kernel=kernel))
        records = []
        for d in range(d0, 201):
            entry = dict(diameter_mm=d)
            try:
                v = band_vertices(d, start, goal, d0, 200, kernel=kernel, coordinates=coords)
                grid = grid_solutions(v, d, kernel=kernel)
                entry.update(vertices=v, area_deg2=signed_area(v), **_summary_grid(grid))
                if d % 5 == 0:
                    with np.load(output / f'd{d}-xy.npz', allow_pickle=False) as raster:
                        entry['xy'] = area_metrics(raster, dict(normalized=v))
            except ValueError as error:
                entry['error'] = str(error)
            records.append(entry)
        results.append(dict(lower_mm=d0, upper_mm=200, lower=start, upper=goal, slices=records))
    _write(output / 'extension.json', results, pretty=True)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--upper', type=Path, help='Three ordered q rows at D150 in JSON')
    parser.add_argument('--audit', action='store_true',
                        help='Also compute fixed-XY inverses, side bound and 0.5 mm XY convergence')
    parser.add_argument('--screen', type=Path, help='Add comparisons using a D150 preflight report')
    parser.add_argument('--summarize', action='store_true',
                        help='Use the finished diameter slices after a stopped summary stage')
    args = parser.parse_args(argv)
    if args.summarize:
        if args.upper:
            parser.error('--summarize uses the upper triangle already recorded in inputs.json')
        kernel = load_kernel(args.output / 'kernel.js')
    else:
        upper = json.loads(args.upper.read_text()) if args.upper else D150_VERTICES
        lattice(upper)
        if signed_area(upper) <= 0:
            parser.error('Upper triangle must have positive orientation, like D100')
        args.output.mkdir(parents=True, exist_ok=False)
        kernel = current_kernel(args.output)
        sample(args.output, kernel=kernel, upper=upper)
    summarize(args.output, kernel)
    if args.audit:
        audit(args.output, kernel)
    if args.screen:
        screened_charts(args.output, kernel, args.screen)


if __name__ == '__main__':
    main()
