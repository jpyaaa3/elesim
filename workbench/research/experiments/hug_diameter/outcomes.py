"""Compare measured hug-diameter replays, retaining every requested target.

    python3 -m workbench.research.experiments.hug_diameter.outcomes \
        --pair dev/dev-150.json results/dev-150.json --output NEW_DIRECTORY

Repeat --pair for additional batches. summary.json keeps each split, actual
diameter, body mode, contact rank and diameter error separate. rows.json is
a list of viewer records. The viewer itself already reads the Phase A rows.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .reuse import digest
from .tolerance import _counts, _profile, _verify, read, write


CONDITION = ('split', 'diameter_mm', 'free', 'rank', 'diameter_error_mm', 'model_split')
EVENTS = ('first_contact_tick', 'first_proximal_tick', 'first_distal_tick', 'first_both_tick',
          'grasp_tick', 'clearance_tick', 'lift_tick', 'hold_start_tick')
METRICS = (
    'duration_s', 'command_time_s', 'best_hold_s', 'hold_s', 'hold_interruptions',
    'contact_fraction', 'wrong_face_ticks', 'max_clearance_mm', 'placement_error_mm',
    'initial_gap_mm', 'max_penetration_mm', 'max_object_penetration_mm',
    'first_step_object_penetration_mm', 'displacement_mm', 'max_xy_motion_mm',
    'final_xyz_m', 'final_tilt_deg', 'motor_travel_deg', 'motor_speed_deg_s',
    'motor_accel_deg_s2', 'max_spread_rad', 'max_tracking_error',
    'peak_translation_mm', 'peak_rotation_deg', 'peak_drift_mm',
    'distal_minus_proximal_ticks', 'clearance_minus_grasp_ticks', *EVENTS,
)


def _order(first, second):
    if first is None:
        return 'neither' if second is None else 'second_only'
    if second is None:
        return 'first_only'
    return 'first_before_second' if first < second else 'second_before_first' if second < first else 'tie'


def _diagnostics(result):
    flags = [k for k, failed in result.get('joint_fault_flags', {}).items() if failed]
    fault = flags + (result.get('fault_links') or [])
    fields = dict(fault=fault or None,
                  proximal_vs_distal=_order(result.get('first_proximal_tick'), result.get('first_distal_tick')),
                  grasp_vs_clearance=_order(result.get('grasp_tick'), result.get('clearance_tick')))
    for name, a, b in [('distal_minus_proximal_ticks', 'first_distal_tick', 'first_proximal_tick'),
                       ('clearance_minus_grasp_ticks', 'clearance_tick', 'grasp_tick')]:
        if result.get(a) is not None and result.get(b) is not None:
            fields[name] = result[a] - result[b]
    if 'final_quat_wxyz' in result:
        # The cylinder starts upright. Its axis tilt is invariant under q -> -q.
        quat = np.asarray(result['final_quat_wxyz'], dtype=float)
        if quat.shape != (4,) or not np.isfinite(quat).all() or not quat.any():
            raise ValueError('Invalid final quaternion')
        cosine = 1 - 2 * (quat[1]**2 + quat[2]**2) / (quat @ quat)
        fields['final_tilt_deg'] = float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))
    return fields


def _geometry(row):
    # Fixed-XY controls passed a preparation screen only. A nominal root is
    # also insufficient to certify the actual centre of a tolerance probe.
    if row.get('unsupported') in ('no_contact_solution', 'preparation'):
        return False
    if 'geometric_validity' in row:
        return row['geometric_validity']
    if row.get('preparation_passed') is True and row.get('xy_mm') is not None:
        return True
    return None


def _check_batch(npz, index, results):
    """Validate the actual and measured centres when the source batch is local."""
    if digest(npz) != index['input_sha256']:
        raise ValueError('Command batch hash mismatch')
    with np.load(npz, allow_pickle=False) as data:
        xy = data['xy_mm']
        measured = data['measured_xy_mm'] if 'measured_xy_mm' in data else xy
        if (data['diameter_mm'].item() != index['diameter_mm']
                or not np.array_equal(xy, [results[i]['xy_mm'] for i in range(len(results))])
                or not np.array_equal(measured, [results[i]['measured_xy_mm'] for i in range(len(results))])):
            raise ValueError('Solver centres do not match command batch')


def _collect(pairs):
    rows, sources, profile = [], [], None
    for index_file, replay_file in pairs:
        index_file, replay_file = Path(index_file), Path(replay_file)
        index, replay = read(index_file), read(replay_file)
        free = replay['free']
        if type(free) is not bool or replay.get('legacy_mass'):
            raise ValueError('Expected the controlled-mass fixed or free replay')
        if profile is None:
            profile = _profile(replay)
        elif replay.get('seed') != sources[0]['seed']:
            raise ValueError('Mismatched replay seeds')
        results = _verify(index, replay, free, profile)
        npz = index_file.with_suffix('.npz')
        if npz.exists():
            _check_batch(npz, index, results)
        source = dict(index=str(index_file), replay=str(replay_file), free=free,
                      index_sha256=digest(index_file), replay_sha256=digest(replay_file),
                      input_sha256=index['input_sha256'], commands_checked=npz.exists(),
                      seed=replay.get('seed'), diameter_mm=index['diameter_mm'])
        sources.append(source)
        default = index.get('split') or index.get('phase')
        if default == 'A-control':
            default = 'closure'
        for original in index['rows']:
            lane = original.get('lane')
            if ((lane is None) != bool(original.get('unsupported'))
                    or original.get('diameter_mm', index['diameter_mm']) != index['diameter_mm']):
                raise ValueError('Inconsistent replay eligibility or diameter')
            split = original.get('split') or default
            if not split or not original.get('method') or original.get('point') is None:
                raise ValueError('Every row needs a split, method and point')
            row = dict(original, diameter_mm=index['diameter_mm'], split=split, free=free,
                       rank=original.get('rank', 0), source=len(sources)-1,
                       geometric_validity=_geometry(original))
            if lane is None:
                row.update(success=None, reason=original['unsupported'])
            else:
                result = results[lane]
                if ((result['lift'] and not result['grasp']) or (result['success'] and not result['lift'])):
                    raise ValueError('Contradictory grasp, lift or hold stages')
                row.update(result, **_diagnostics(result))
            rows.append(row)
    if not rows:
        raise ValueError('No evaluation rows')
    return rows, sources, profile


def _distribution(values):
    """Componentwise percentiles on complete measurements. Missing events stay missing."""
    data = [v for v in values if v is not None and not (isinstance(v, list) and None in v)]
    if not data:
        return dict(n=0)
    x = np.asarray(data, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite measured outcome')
    q = np.percentile(x, [0, 50, 95, 100], axis=0).tolist()
    return dict(n=len(x), min=q[0], median=q[1], p95=q[2], max=q[3])


def _estimate(points, values, seed, draws):
    """Resample nominal point IDs, preserving all offsets and paired contrasts."""
    if not points:
        return dict(n=0, points=0, mean=None, bootstrap95=None)
    _, labels = np.unique(points, return_inverse=True)
    totals = np.bincount(labels, weights=values)
    sizes = np.bincount(labels)
    k = len(sizes)
    result = dict(n=len(points), points=k, mean=float(np.mean(values)), bootstrap95=None)
    if k > 1:
        rng = np.random.default_rng(seed)
        indices = rng.integers(k, size=(draws, k))
        samples = totals[indices].sum(axis=1) / sizes[indices].sum(axis=1)
        result['bootstrap95'] = np.percentile(samples, [2.5, 97.5]).tolist()
    return result


def _group(rows, seed, draws):
    actual = [r for r in rows if r['success'] is not None]
    failed = [r for r in actual if not r['success']]
    unsupported = Counter(r['reason'] for r in rows if r['success'] is None)
    counts = _counts(rows)
    counts['unsupported'] = counts.pop('blocked')
    geometry = Counter(r['geometric_validity'] for r in rows)
    stats = {name: _distribution(r.get(name) for r in actual) for name in METRICS}
    # A zero recorded before the first hold is not evidence of low slip.
    stats['max_hold_slip_mm'] = _distribution(
        r.get('max_hold_slip_mm') for r in actual if r.get('best_hold_s', 0) > 0)
    stats['successful_duration_s'] = _distribution(r.get('duration_s') for r in actual if r['success'])
    counts.update(physical_failures=len(failed), unsupported_reasons=dict(unsupported),
                  geometry_valid=geometry[True], geometry_rejected=geometry[False],
                  geometry_unknown=geometry[None],
                  grasp_rate=counts['grasp'] / len(actual) if actual else None,
                  lift_rate=counts['lift'] / len(actual) if actual else None,
                  success_over_requested=counts['success'] / len(rows),
                  physical_success=_estimate([r['point'] for r in actual], [r['success'] for r in actual],
                                             seed, draws),
                  distributions=stats)
    for field in ('first_contact_link', 'proximal_vs_distal', 'grasp_vs_clearance'):
        counts[field] = dict(Counter(r.get(field) or 'none' for r in actual))
    counts['faults'] = dict(Counter(' + '.join(r['fault']) for r in failed if r['fault']))
    counts['contact_roots'] = dict(Counter(f"{r['feature']}:{r['root']}" for r in actual
                                           if 'feature' in r and 'root' in r))
    return counts


def _paired(a, b, seed, draws):
    # Position must agree even for matching lattice IDs. Phase A deliberately
    # changes centres between controls, so counting by ID alone biases a contrast.
    common = a.keys() & b.keys()
    paired, coverage = [], Counter()
    for key in sorted(common, key=str):
        x, y = a[key], b[key]
        if x.get('xy_mm') is None or y.get('xy_mm') is None:
            coverage['undefined_xy'] += 1
        elif (x['xy_mm'] != y['xy_mm'] or
              x.get('measured_xy_mm', x['xy_mm']) != y.get('measured_xy_mm', y['xy_mm'])):
            coverage['different_xy'] += 1
        elif x['success'] is None or y['success'] is None:
            status = ('a_only_supported' if x['success'] is not None else
                      'b_only_supported' if y['success'] is not None else 'neither_supported')
            coverage[status] += 1
        else:
            paired.append((x['point'], x['success'], y['success']))
    cells = Counter((x, y) for _, x, y in paired)
    return dict(common_targets=len(common), only_a=len(a)-len(common), only_b=len(b)-len(common),
                excluded=dict(coverage), paired=len(paired), both_success=cells[True, True],
                both_failure=cells[False, False], a_only_success=cells[True, False],
                b_only_success=cells[False, True],
                difference_a_minus_b=_estimate([p for p, _, _ in paired], [int(x)-int(y) for _, x, y in paired],
                                               seed, draws))


def report(pairs, output, *, seed=71, draws=5000):
    if draws <= 0:
        raise ValueError('Need positive bootstrap draw count')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows, sources, profile = _collect(pairs)
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        bucket = groups[tuple(row.get(k) for k in CONDITION)][row['method']]
        key = (row['point'], row.get('radius_mm'), row.get('angle_deg'))
        if key in bucket:
            raise ValueError('Duplicate method and condition at the same point')
        bucket[key] = row
    summary = dict(schema='hug-diameter-outcomes-v1', profile=profile, sources=sources,
                   bootstrap=dict(seed=seed, draws=draws, unit='nominal point, retaining all its offsets',
                                  scope='Observed grid sensitivity only. No XY-area or population inference. '
                                        'Constant samples yield a degenerate interval.'),
                   groups=[], paired=[])
    for condition, methods in groups.items():
        context = dict(zip(CONDITION, condition, strict=True))
        for method, cases in methods.items():
            summary['groups'].append(dict(context, method=method, **_group(list(cases.values()), seed, draws)))
        for a, b in combinations(sorted(methods), 2):
            summary['paired'].append(dict(context, a=a, b=b, **_paired(methods[a], methods[b], seed, draws)))
    output.mkdir(parents=True)
    write(output/'summary.json', summary)
    write(output/'rows.json', rows)
    return summary


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--pair', type=Path, nargs=2, action='append', required=True, metavar=('INDEX', 'REPLAY'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--draws', type=int, default=5000)
    args = parser.parse_args(argv)
    summary = report(args.pair, args.output, seed=args.seed, draws=args.draws)
    for group in summary['groups']:
        print(group['split'], group['diameter_mm'], 'free' if group['free'] else 'fixed',
              'rank', group['rank'], group['method'], group['success'], '/', group['replayed'],
              'unsupported', group['unsupported'])


if __name__ == '__main__':
    main()
