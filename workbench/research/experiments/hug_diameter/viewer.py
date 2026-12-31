"""Build a standalone HTML explorer from a hug-diameter experiment directory.

python3 -m workbench.research.experiments.hug_diameter.viewer RUN --output NEW.html

Add --assemble RUN/study.json to join chart-tight and chart-extended geometry,
the optional RUN/bank, nominal studies with matching RUN/results replays, and
RUN/tolerance. Frozen batches supersede their blind inputs and the original
test lanes in settle are counted only once. Confirmation uses the additional
lattices in RUN/extra-geometry without assuming XY coverage. Repeat --pair INDEX REPLAY
for additional batches or --tolerance DIR to select tolerance experiments.
Both outputs are exclusive. --study PATH reuses an assembled study.

RUN contains geometry/{inputs.json,d*.json,d*-xy.npz}, reuse/reuse-*.json,
results/reuse-*.json and optionally study.json. The latter supplies anchors
and slices (diameter_mm + vertices in total degrees), and flat rows from
subsequent experiments. A missing replay is distinct from an unsupported case.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from ..hug_c import triangle
from .reuse import digest


LAYERS = ('d100', 'maximum', 'transported', 'study', 'direct')
CHARTS = {'tight': 'chart-tight', 'extended': 'chart-extended', 'direct': 'chart-extended/direct'}
STUDIES = ('closure', 'dev', 'test', 'settle', 'blind', 'frozen', 'extdev', 'upper',
           'extension-transfer', 'corrected', 'confirmation', 'extension', 'deflection')
FIELDS = (
    'diameter_mm', 'xy_mm', 'q_deg', 'method', 'split', 'point', 'rank', 'free',
    'success', 'reason', 'duration_s', 'best_hold_s', 'fault', 'would_abort',
    'feature', 'root', 'mu_min', 'radius_mm', 'angle_deg', 'diameter_error_mm',
    'estimated_diameter_mm', 'measured_xy_mm', 'model_split', 'region', 'cohort',
    'grasp', 'lift', 'geometric_validity', 'failed_stage', 'peak_drift_mm',
)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _reuse(index, result, *, split='A'):
    """Join by lane, never by file order or by nominal q (which can have two roots)."""
    d = index['diameter_mm']
    rows = index['rows']
    lanes = [r['lane'] for r in rows if r.get('lane') is not None]
    if sorted(lanes) != list(range(len(lanes))):
        raise ValueError(f'D{d} invalid lane index')
    matched = {}
    if result is not None:
        if (result['diameter_mm'] != d or result['input_sha256'] != index['input_sha256']
                or result['free'] or result['settings']['hold_duration_s'] != 5):
            raise ValueError(f'D{d} incompatible replay')
        if sorted(r['index'] for r in result['rows']) != sorted(lanes):
            raise ValueError(f'D{d} incompatible replay lanes')
        matched = {r['index']: r for r in result['rows']}
    for r in rows:
        lane = r.get('lane')
        if (lane is None) != bool(r.get('unsupported')):
            raise ValueError(f'D{d} ambiguous replay eligibility')
        row = dict(r, diameter_mm=d, split=split or r.get('split'), free=False, success=None,
                   reason=r.get('unsupported', 'missing_replay'))
        if lane in matched:
            outcome = matched[lane]
            if outcome['diameter_mm'] != d or outcome['xy_mm'] != r['xy_mm']:
                raise ValueError(f'D{d} mismatched replay position at lane {lane}')
            if outcome['success'] is not (outcome['reason'] == 'success'):
                raise ValueError(f'D{d} inconsistent replay verdict at lane {lane}')
            row.update(outcome, fault=outcome.get('fault_links'))
        yield row


def _trial(row):
    if (type(row['success']) not in (bool, type(None)) or type(row['free']) is not bool
            or not row['split'] or not row['method'] or (not row.get('reason') and row['success'] is None)):
        raise ValueError('Expected an explicit method, split, body condition and verdict')
    for key in ('xy_mm', 'q_deg', 'measured_xy_mm'):
        if row.get(key) is not None:
            pair = np.asarray(row[key])
            if pair.shape != (2,) or pair.dtype.kind not in 'ifu' or not np.isfinite(pair).all():
                raise ValueError(f'Expected a finite pair for {key}')
    if row.get('estimated_diameter_mm') is not None:
        delta = np.subtract(row['xy_mm'], row['measured_xy_mm'])
        r = row['radius_mm']
        theta = np.deg2rad(row['angle_deg'] if r else 0)
        if (not np.isclose(row['diameter_mm'] - row['estimated_diameter_mm'],
                           row['diameter_error_mm'], atol=1e-8, rtol=0) or
                not np.allclose(delta, r * np.array([np.cos(theta), np.sin(theta)]), atol=1e-7, rtol=0)):
            raise ValueError('Mismatch between actual and estimated coordinates')
    return {k: row[k] for k in FIELDS if row.get(k) is not None or k == 'success'}


def _charts(run, kernel):
    """Retain the exact audited cuts, including any extra fractional rasters."""
    slices, direct, grids, summaries = {}, {}, {}, {}
    for region, folder in CHARTS.items():
        file = run / folder / 'summary.json'
        if not file.exists():
            continue
        data = _read(file)
        if data['kernel_sha256'] != kernel:
            raise ValueError(f'{folder} uses a different geometry kernel')
        summaries[region] = digest(file)
        target = direct if region == 'direct' else slices
        bracket = tuple(anchor['diameter_mm'] for anchor in data['anchors'])
        for entry in data['slices']:
            d, vertices = entry['diameter_mm'], entry['vertices']
            if d in target and target[d]['vertices'] != vertices:
                raise ValueError(f'D{d} chart discontinuity at a shared endpoint')
            cut = dict(diameter_mm=d, vertices=vertices)
            if 'xy' in entry:
                grid = file.parent / f'lattice-{d:g}.json'
                lattice = _read(grid)
                if lattice['diameter_mm'] != d or lattice['vertices'] != vertices:
                    raise ValueError(f'{grid} inconsistent chart coordinates')
                # Endpoint lattices can be byte-identical in two or three charts.
                grids.setdefault((digest(grid), d), {})[bracket] = region
                xy = entry['xy']
                cut.update(raster_sha256=xy['raster_sha256'], covered_mm2=xy['covered_mm2']['study'])
                if (file.parent / 'extra' / f'd{d:g}.json').is_file():
                    cut['extra'] = region
            target[d] = cut
        if region == 'tight':
            for grid in (run / 'extra-geometry').glob('lattice-*.json'):
                lattice = _read(grid)
                d, vertices = lattice['diameter_mm'], lattice['vertices']
                if (not bracket[0] < d < bracket[1] or grid.name != f'lattice-{d:g}.json'
                        or (d in target and target[d]['vertices'] != vertices)):
                    raise ValueError(f'{grid} inconsistent confirmation chart')
                grids.setdefault((digest(grid), d), {})[bracket] = region
                target.setdefault(d, dict(diameter_mm=d, vertices=vertices))
    return slices, direct, grids, summaries


def _pairs(run, pairs):
    found = {(Path(index).resolve(), Path(report).resolve()) for index, report in pairs}
    missing = []
    for folder in STUDIES:
        for index in (run / folder).glob('*.json'):
            data = _read(index)
            if not isinstance(data, dict) or 'diameter_mm' not in data or not isinstance(data.get('rows'), list):
                continue
            if folder == 'blind':
                full = run / 'frozen' / f"settle-{data['diameter_mm']:g}.json"
                if full.is_file():
                    _prefix(index, _read(full))
                    continue
            name = index.name.replace('corrected-', 'deflection-') if folder == 'deflection' else index.name
            replay = run / 'results' / name
            if replay.is_file():
                found.add((index.resolve(), replay.resolve()))
            elif not any(i == index.resolve() for i, _ in found):
                missing.append(index)
    return sorted(found), sorted(missing)


def _prefix(parent, expanded):
    """Count requested rows, including undefined methods with no replay lane."""
    previous = _read(parent)['rows']
    if (expanded['parent_index_sha256'] != digest(parent)
            or expanded['prefix_lanes'] != sum(r.get('lane') is not None for r in previous)
            or expanded['rows'][:len(previous)] != previous):
        raise ValueError(f'{parent.name} and the expanded trial prefix differ')
    return len(previous)


def _tolerance_rows(directory, plan, results):
    """Read completed reports and partial downloads without pairing missing lanes."""
    from . import outcomes, tolerance as probes

    if all((directory / mode / f'{key}.json').is_file()
           for key, batch in plan['batches'].items() if batch['physical'] for mode in probes.MODES):
        rows, files, _ = probes._collect(directory, plan)
        return rows, files

    rows, files = [], {}
    for key, batch in plan['batches'].items():
        path = directory / f'{key}.json'
        index = _read(path)
        if (digest(path) != batch['index_sha256'] or index['kernel_sha256'] != plan['kernel_sha256']
                or (batch['physical'] and digest(path.with_suffix('.npz')) != index['input_sha256'])):
            raise ValueError('Tolerance index or command batch changed')
        planned = list(_reuse(index, None, split='tolerance'))
        for mode in probes.MODES:
            free = mode == 'free'
            report = directory / mode / path.name
            if not report.is_file():
                report = results / f"tol-{mode}-{index['diameter_mm']:g}.json"
            matches = {}
            if report.is_file():
                matches = probes._verify(index, _read(report), free, plan['profile'])
                files[f'{report.parent.name}/{report.name}'] = digest(report)
            for trial in planned:
                row = dict(trial, free=free)
                result = matches.get(row.get('lane'))
                if result:
                    row.update(result, **outcomes._diagnostics(result))
                rows.append(row)
    return rows, files


def assemble(run, destination, *, pairs=(), tolerance=(), library=None):
    """Join only identified physical batches. Keep each chart's controls separate."""
    from . import outcomes, tolerance as probes
    from .library import read_bank
    info = _read(run / 'geometry/inputs.json')
    kernel = info['kernel_sha256']
    slices, direct, grids, summaries = _charts(run, kernel)
    anchors = {100: info['lower']}
    if library is None and (run / 'bank/banks.json').is_file():
        library = run / 'bank'
    library_sha = None
    if library is not None:
        index = _read(library / 'banks.json')
        library_sha = digest(library / 'banks.json')
        if index['kernel_sha256'] != kernel or digest(library / 'kernel.js') != kernel:
            raise ValueError('Different policy library kernel')
        for item in index['banks']:
            bank = read_bank(library / item['name'], item['sha256'])
            d = bank['diameter_mm']
            if bank['vertices'] != slices[d]['vertices']:
                raise ValueError(f'D{d} trained vertices differ from the chart')
            anchors[d] = bank['vertices']
    batches, missing = _pairs(run, pairs)
    rows, sources, profile = outcomes._collect(batches) if batches else ([], [], None)
    for path in missing:
        # Nominal studies only schedule the fixed body. Unpaired tolerance
        # files are handled separately by the paired tolerance collector.
        index = _read(path)
        source = dict(index=str(path.resolve()), index_sha256=digest(path), replay=None, replay_sha256=None)
        split = 'closure' if index.get('phase') == 'A-control' else index.get('split')
        for trial in _reuse(index, None, split=split):
            rows.append(dict(trial, rank=trial.get('rank', 0), source=len(sources)))
        sources.append(source)
    nominal = {}
    for source in sources:
        file = Path(source['index'])
        index = _read(file)
        d = index['diameter_mm']
        if file.parent.name == 'settle':
            source['split'] = 'followup'
            source['excluded_prefix'] = _prefix(run/'test'/f'compare-{d:g}.json', index)
        elif file.parent.name in ('corrected', 'deflection'):
            source['split'] = file.parent.name
        elif file.parent.name == 'confirmation':
            if index.get('split') != 'blind':
                raise ValueError('Confirmation requires blind trials')
            source['cohort'] = 'confirmation'
        if index.get('kernel_sha256', kernel) != kernel:
            raise ValueError('Different evaluation kernel')
        if library_sha is not None and index.get('library_sha256', library_sha) != library_sha:
            raise ValueError('Different evaluation library')
        if 'chart_sha256' in index:
            choices = grids.get((index['chart_sha256'], d), {})
            bracket = index.get('bracket_mm')
            # D100-only controls have no bank bracket. Prefer the piecewise
            # chart, then the lower interval at the shared D150 endpoint.
            region = choices.get(tuple(bracket)) if bracket else next(iter(choices.values()), None)
            if not region:
                raise ValueError(f'D{d} unrecognized comparison chart')
            source['region'] = region
        nominal[source['index_sha256'], source['replay_sha256']] = source.get('region')
    filtered = []
    offsets = [0] * len(sources)
    for row in rows:
        i = row['source']
        source = sources[i]
        offsets[i] += 1
        if offsets[i] <= source.get('excluded_prefix', 0):
            continue
        row['split'] = source.get('split', row['split'])
        row['region'] = source.get('region')
        if 'cohort' in source:
            row['cohort'] = source['cohort']
        if row['region'] and 'weights' in row:
            chart = direct if row['region'] == 'direct' else slices
            vertices = chart[row['diameter_mm']]['vertices']
            weights = np.asarray(row['weights'])
            if (weights.shape != (3,) or weights.min() < -1e-9 or abs(weights.sum()-1) > 1e-9
                    or not np.allclose(weights @ vertices, row['q_deg'], rtol=0, atol=1e-8)):
                raise ValueError('Evaluation weights and chart coordinates disagree')
        filtered.append(row)
    rows = filtered

    records = []
    if not tolerance and (run / 'tolerance/plan.json').is_file():
        tolerance = [run / 'tolerance']
    for directory in tolerance:
        plan = _read(directory / 'plan.json')
        if (plan['kernel_sha256'] != kernel or plan['error_sign'] != 'actual - estimated' or
                (profile is not None and plan['profile'] != profile)):
            raise ValueError('Incompatible tolerance plan')
        by_estimate = {}
        for source in plan['sources']:
            key = source['index_sha256'], source['replay_sha256']
            if key not in nominal:
                raise ValueError('Include the original tolerance sources via --pair')
            by_estimate[source['estimated_diameter_mm']] = nominal[key]
        data, files = _tolerance_rows(directory, plan, run / 'results')
        for row in data:
            row['region'] = by_estimate[row['estimated_diameter_mm']]
        rows.extend(data)
        records.append(dict(plan_sha256=digest(directory / 'plan.json'), files=files))

    # The integer sweep includes coordinates without area measurements.
    # Keep those diameters only when a physical trial requests that cut.
    measured = {r['diameter_mm'] for r in rows}
    identity = (*outcomes.CONDITION, 'method', 'region', 'point', 'radius_mm', 'angle_deg')
    if len({tuple(r.get(k) for k in identity) for r in rows}) != len(rows):
        raise ValueError('Duplicate trial on the same chart')
    for source in sources:
        for key in ('index', 'replay'):
            if source[key] and Path(source[key]).is_relative_to(run.resolve()):
                source[key] = str(Path(source[key]).relative_to(run.resolve()))
    study = dict(schema='hug-diameter-viewer-v1', kernel_sha256=kernel, library_sha256=library_sha, charts=summaries,
                 anchors=[dict(diameter_mm=d, vertices=v) for d, v in anchors.items()],
                 slices=[r for d, r in slices.items() if d in measured or 'raster_sha256' in r],
                 direct=list(direct.values()), sources=sources, tolerance=records,
                 rows=[_trial(row) for row in rows])
    destination.parent.mkdir(exist_ok=True, parents=True)
    probes.write(destination, study)
    return study


def _raster(path, layers, area):
    """Encode contiguous horizontal runs on the solver's XY pixel grid.

    Set a layer bit if ANY inverse at this pixel belongs to the triangle.
    A second solution at the same XY must never add to its physical area.
    """
    with np.load(path, allow_pickle=False) as src:
        step = float(src['area_step_mm'])
        xy, q, pixels = src['xy_mm'], src['q_deg'], src['pixel_id']
    if (step <= 0 or step != area['step_mm'] or len(xy) * step**2 != area['valid_mm2']
            or q.shape != (len(pixels), 2) or not np.isfinite(q).all()
            or not np.array_equal(np.unique(pixels), np.arange(len(xy)))):
        raise ValueError(f'{path.name} incompatible XY raster')
    mask = np.zeros(len(xy), dtype=np.uint8)
    for i, name in enumerate(LAYERS):
        if name in layers:
            hits = np.unique(pixels[triangle.contains(layers[name], q)])
            if name in area['covered_mm2'] and len(hits) * step**2 != area['covered_mm2'][name]:
                raise ValueError(f'{path.name} inconsistent {name} area')
            mask[hits] |= 1 << i
    cells = np.rint(xy / step - .5).astype(int)
    if not np.allclose(xy, (cells + .5) * step, atol=1e-8, rtol=0):
        raise ValueError(f'{path.name} invalid pixel centres')
    order = np.lexsort(cells.T)
    x, y = cells[order].T
    mask = mask[order]
    if ((np.diff(x) == 0) & (np.diff(y) == 0)).any():
        raise ValueError(f'{path.name} duplicate pixel')
    start = np.flatnonzero(np.r_[True, (np.diff(x) != 1) | (np.diff(y) != 0) | (np.diff(mask) != 0)])
    end = np.r_[start[1:], len(x)] - 1
    return np.column_stack((x[start], x[end] + 1, y[start], mask[start])).tolist()


def _vertices(entries):
    mapped = {}
    for entry in entries:
        d, v = entry['diameter_mm'], entry['vertices']
        if d in mapped:
            raise ValueError(f'Duplicate triangle for D{d}')
        triangle.weights(v, v)
        # JSON object keys must match JavaScript's string form of a numeric D.
        mapped[int(d) if d == int(d) else d] = v
    return mapped


def collect(run, study=None, *, phase_a=False):
    directory = run / 'geometry'
    inputs = _read(directory / 'inputs.json')
    if study is None and not phase_a and (run / 'study.json').is_file():
        study = run / 'study.json'
    extra = _read(study) if study is not None else {}
    if extra.get('kernel_sha256', inputs['kernel_sha256']) != inputs['kernel_sha256']:
        raise ValueError('Study and geometry kernels differ')
    anchors = _vertices(extra.get('anchors', []))
    anchors.setdefault(100, inputs['lower'])
    slices = {**anchors, **_vertices(extra.get('slices', []))}
    direct = _vertices(extra.get('direct', []))
    rows = [_trial(row) for row in extra.get('rows', [])]
    for path in sorted((run / 'reuse').glob('reuse-*.json')):
        index = _read(path)
        if index['kernel_sha256'] != inputs['kernel_sha256']:
            raise ValueError(f'{path.name} incompatible geometry kernel')
        result = run / 'results' / path.name
        rows.extend(_trial(r) for r in _reuse(index, _read(result) if result.is_file() else None))

    # Include physical samples at intermediate D even when no area scan exists.
    cuts, checks = {}, {}
    files = list(directory.glob('d[0-9]*.json'))
    for layer, key in [('study', 'slices'), ('direct', 'direct')]:
        for entry in extra.get(key, []):
            d = entry['diameter_mm']
            if 'extra' in entry:
                files.append(run / CHARTS[entry['extra']] / 'extra' / f'd{d:g}.json')
            if 'raster_sha256' in entry:
                checks.setdefault(d, {})[layer] = entry
    for path in sorted(files):
        data = _read(path)
        d = data['diameter_mm']
        if d in cuts or d != float(path.stem[1:]):
            raise ValueError(f'{path.name} inconsistent diameter')
        layers = {k: v for k, v in data['triangles'].items() if k in LAYERS}
        if d in slices:
            layers['study'] = slices[d]
        if d in direct:
            layers['direct'] = direct[d]
        raster = path.with_name(f'{path.stem}-xy.npz')
        for layer, entry in checks.get(d, {}).items():
            if digest(raster) != entry['raster_sha256']:
                raise ValueError(f'{path.name} changed XY raster')
            data['xy']['covered_mm2'][layer] = entry['covered_mm2']
        cuts[d] = dict(layers=layers, q=sorted(set(tuple(r['q_deg']) for r in data['rows'])),
                       step=data['xy']['step_mm'], runs=_raster(raster, layers, data['xy']))
    if not cuts:
        raise ValueError('Expected at least one measured geometry slice')
    if checks.keys() - cuts.keys():
        raise ValueError('Missing audited chart raster')
    for d in set(slices) | set(direct) | {r['diameter_mm'] for r in rows}:
        if d not in cuts:
            layers = {k: v[d] for k, v in [('study', slices), ('direct', direct)] if d in v}
            cuts[d] = dict(layers=layers, q=[], runs=[])
    return dict(layers=LAYERS, anchors=anchors, cuts=[dict(d=d, **cuts[d]) for d in sorted(cuts)],
                rows=rows, qStep=inputs['q_step_deg'], mu=inputs['mu_max'])


def build(run, output, study=None, *, phase_a=False):
    data = json.dumps(collect(run, study, phase_a=phase_a), ensure_ascii=False,
                      allow_nan=False, separators=(',', ':'))
    # Even a diagnostic containing </script> must remain inert in the HTML parser.
    source = Path(__file__)
    html = source.with_suffix('.html').read_text(encoding='utf-8')
    js = source.with_suffix('.js').read_text(encoding='utf-8')
    html = html.replace('/* VIEWER_JS */', js).replace('<!-- DATA -->', data.replace('<', r'\u003c'))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open('x', encoding='utf-8') as stream:
        stream.write(html)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--study', type=Path, help='override the optional RUN/study.json')
    sources.add_argument('--phase-a', action='store_true', help='show only the original reuse experiment')
    sources.add_argument('--assemble', type=Path, help='create a new study.json from audited batches')
    parser.add_argument('--pair', nargs=2, type=Path, action='append', default=[], metavar=('INDEX', 'REPLAY'))
    parser.add_argument('--tolerance', type=Path, action='append', default=[])
    parser.add_argument('--library', type=Path)
    args = parser.parse_args()
    if args.assemble:
        assemble(args.run, args.assemble, pairs=args.pair, tolerance=args.tolerance, library=args.library)
    elif args.pair or args.tolerance or args.library:
        parser.error('--pair, --library and --tolerance require --assemble')
    build(args.run, args.output, args.assemble or args.study, phase_a=args.phase_a)
