"""Build the self-contained 50–250 mm geometry and replay explorer."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math

import numpy as np

from . import geometry as g
from .wide_geometry import digest, read
from .wide_geo_map import coverage
from .wide_stats import DOMAINS

FIELDS = ('diameter_mm', 'point', 'xy_mm', 'q_deg', 'method', 'split', 'success', 'reason',
          'free', 'planted', 'would_abort', 'dx', 'dy', 'dD', 'estimated_diameter_mm',
          'measured_xy_mm', 'hold_s', 'slip_mm', 'feature', 'root', 'rank',
          'capture', 'initial_overlap', 'initial_gap_mm')
CONTACT = ('point', 'rank', 'q_deg', 'xy_mm', 'feature', 'root', 'mu_min',
           'preparation_margin_mm', 'protected_gap_bound_mm', 'q4_room_deg')


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def measurement(row):
    """Keep physical outcomes, exclusions and body aborts separate."""
    r = dict(row)
    if (not _finite(r.get('diameter_mm')) or r.get('diameter_mm') <= 0 or
            any(not isinstance(r.get(key), str) or not r[key] for key in ('method', 'split')) or
            type(r.get('free')) is not bool or type(r.get('planted', False)) is not bool or
            'success' not in r or type(r['success']) not in (type(None), bool) or
            type(r.get('would_abort')) not in (type(None), bool)):
        raise ValueError('Expected explicit diameter, split, method, condition and verdict')
    if r['success'] is None and not r.get('reason'):
        raise ValueError('Unmeasured cases require a reason')
    for key in ('xy_mm', 'q_deg', 'measured_xy_mm'):
        pair = r.get(key)
        if pair is not None and (not isinstance(pair, list) or len(pair) != 2 or not all(map(_finite, pair))):
            raise ValueError(f'Expected a finite {key} coordinate pair')
    for key in ('estimated_diameter_mm', 'dx', 'dy', 'dD', 'hold_s', 'slip_mm', 'initial_gap_mm'):
        if r.get(key) is not None and not _finite(r[key]):
            raise ValueError(f'Expected finite {key}')
    if r.get('xy_mm') is None and r['success'] is not None:
        raise ValueError('A measured outcome needs its actual XY')
    if any(type(r.get(k)) not in (type(None), bool) for k in ('initial_overlap', 'capture')):
        raise ValueError('Expected Boolean overlap and capture gates')
    if r['success'] is not None:
        if r['method'] == 'wide' and any(r.get(k) is None for k in ('would_abort', 'initial_overlap', 'capture')):
            raise ValueError('Missing capture gate for main replay')
        if r.get('initial_gap_mm') is not None:
            overlap = r['initial_gap_mm'] < 0.
            if r.get('initial_overlap', overlap) != overlap:
                raise ValueError('Initial gap and overlap disagree')
            r['initial_overlap'] = overlap
        capture = r['success'] and not r.get('would_abort') and not r.get('initial_overlap')
        if r.get('capture', capture) != capture:
            raise ValueError('Capture disagrees with hold, body or overlap gate')
        r['capture'] = capture
    elif r.get('capture'):
        raise ValueError('An unmeasured position cannot be a capture')
    if r['split'] == 'tolerance':
        if (not r.get('measured_xy_mm') or not r.get('xy_mm') or
                any(r.get(k) is None for k in ('dx', 'dy', 'dD', 'estimated_diameter_mm'))):
            raise ValueError('Missing error probe coordinates')
        actual = np.array([*r['xy_mm'], r['diameter_mm']])
        estimated = np.array([*r['measured_xy_mm'], r['estimated_diameter_mm']])
        if not np.allclose(actual - estimated, [r['dx'], r['dy'], r['dD']], atol=1e-6, rtol=0):
            raise ValueError('Expected signed actual minus estimated offsets')
    return [r.get(key) for key in FIELDS]


def control_views(source):
    """Connect fixed-base comparator aliases to existing measured rows.

    A primary method may be identical to a control. Others may share a
    control lane. Retain only the extra display labels, never new trials.
    """
    seen, links = set(), []
    for index, row in enumerate(source):
        if row['split'] not in ('nominal', 'control') or row['free']:
            continue
        names = {row['method'], *row.get('aliases', [])}
        for method, (lo, hi) in DOMAINS.items():
            if method == 'wide' or method not in names:
                continue
            identity = (row['diameter_mm'], row['point'], row.get('rank', 0), method)
            if identity in seen or not lo <= identity[0] <= hi:
                raise ValueError(f'Duplicate or out-of-domain control {identity}')
            seen.add(identity)
            if row['split'] != 'control' or row['method'] != method:
                links.append([index, method])
    return links


def xy_runs(raster, vertices):
    """Exact row spans of detected pixels and the chart subset. Never bridge gaps."""
    xy, ids = raster['xy_mm'], raster['pixel_id']
    step = float(raster['area_step_mm'])
    ij = np.floor(xy / step).astype(int)
    if not np.allclose((ij + .5) * step, xy, atol=1e-9, rtol=0):
        raise ValueError('Unexpected pixel centre')
    inside = np.bincount(ids[g.triangle.contains(vertices, raster['q_deg'])], minlength=len(xy)) > 0
    order = np.lexsort((ij[:, 0], ij[:, 1]))
    i, j = ij[order].T
    flags = inside[order]
    starts = np.flatnonzero(np.r_[True, (np.diff(i) != 1) | (np.diff(j) != 0) | np.diff(flags)])
    counts = np.diff(np.r_[starts, len(i)])
    return np.column_stack((i[starts], j[starts], counts, flags[starts])).tolist()


def layer(directory, row, fine=None):
    d, v = row['diameter_mm'], row['vertices']
    contact_file = directory / f'd{d}-contacts.npz'
    if digest(contact_file) != row['contacts_sha256']:
        raise ValueError(f'Contact file changed for D{d}')
    with np.load(contact_file, allow_pickle=False) as a:
        pick = (a['point'] == 0) & (a['rank'] == 0)
        q = a['q_deg'][pick]
        if len(q) != row['q_valid_deg2'] or not np.all(q % 1 == .5):
            raise ValueError('Unexpected angular raster')
        dots = np.floor(q).astype(int).tolist()
        anchors = [a[key][a['point'] > 0].tolist() for key in CONTACT]
    data = fine or row['xy']
    step = data['step_mm']
    source = directory if not fine else directory / f'xy-{step:g}mm'
    path = source / f'd{d}-xy.npz'
    if digest(path) != data['raster_sha256']:
        raise ValueError(f'Raster changed for D{d}')
    with np.load(path, allow_pickle=False) as z:
        if any(value != data[k] for k, value in coverage(z, v).items()):
            raise ValueError('XY coverage mismatch')
        spans = xy_runs(z, v)
    return dict(d=d, q=dots, v=v, contact=list(zip(*anchors, strict=True)), spans=spans,
                step=step, area=data['valid_mm2'], covered=data['covered_mm2']['study'],
                coarse=[row['xy']['valid_mm2'], row['xy']['covered_mm2']['study']],
                spacing=row['min_nominal_spacing_mm'], qArea=row['q_valid_deg2'],
                chartArea=row['q_chart_deg2'])


def assemble(root, *, geometry_only=False):
    directory = root / 'geometry'
    summary = read(directory / 'summary.json')
    if (summary['schema'] != 'hug-wide-geometry-v1' or summary['q_step_deg'] != 1 or
            [r['diameter_mm'] for r in summary['slices']] != list(range(50, 251))):
        raise ValueError('Need the complete integer diameter sweep')
    finer = {}
    checks = directory / 'checks.json'
    if checks.exists():
        report = read(checks)
        if report['kernel_sha256'] != summary['kernel_sha256']:
            raise ValueError('Mismatched refined geometry')
        for r in report['resolution']:
            d = r['diameter_mm']
            if d not in finer or r['step_mm'] < finer[d]['step_mm']:
                finer[d] = r['fine']
    cuts = [layer(directory, r, finer.get(r['diameter_mm'])) for r in summary['slices']]
    measurements = root / 'measurements.json'
    source = [] if geometry_only else read(measurements)
    if not isinstance(source, list):
        raise ValueError('Expected measurements.json to contain a list')
    return dict(cuts=cuts, fields=FIELDS, contactFields=CONTACT,
                rows=[measurement(r) for r in source], controlViews=control_views(source),
                hashes=dict(geometry=digest(directory / 'summary.json'),
                            measurements=None if geometry_only else digest(measurements),
                            kernel=summary['kernel_sha256'], urdf=summary['physics_urdf_sha256']))


def render(data):
    here = Path(__file__)
    template = here.with_suffix('.html').read_text(encoding='utf-8')
    source = here.with_suffix('.js').read_text(encoding='utf-8')
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(',', ':'))
    # The JSON script is inert, but HTML parsers still recognize literal end tags.
    return template.replace('/*SCRIPT*/', source).replace('/*PAYLOAD*/', payload.replace('<', '\\u003c'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--geometry-only', action='store_true')
    args = parser.parse_args()
    packed = assemble(args.root, geometry_only=args.geometry_only)
    html = render(packed)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(html)
    print(args.output, len(packed['cuts']), len(packed['rows']))
