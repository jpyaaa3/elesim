"""Compare the original D50–165 fixed and planted lanes at identical inputs.

Use `python3 -m workbench.research.experiments.hug_diameter.wide_small_pairs ROOT`.
Signed errors are actual minus planner input. The strata consist of designed
test cases. Do not interpret their proportions as deployment probabilities.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .library import command_hash
from .wide_design import PROBES, DIRECTIONS, RADII, DIAMETER_OFFSETS
from .wide_geometry import digest, read
from .wide_lift_audit import _local, _rot
from .wide_measurements import bindings, strict_reason


def expected(d):
    """Actual-diameter batches can contain several estimated diameters."""
    for point in range(1, 46):
        yield (point, d, 0, 0, 'nominal')
    for delta in (0, *DIAMETER_OFFSETS):
        estimate = d - delta
        if not 50 <= estimate <= 250:
            continue
        radii = RADII if not delta else ((2,) if abs(delta) == 2 else ())
        for point in PROBES:
            if delta:
                yield point, estimate, 0, 0, 'tolerance'
            for radius in radii:
                for angle in DIRECTIONS:
                    yield point, estimate, radius, angle, 'tolerance'


def _index(root, key, d):
    rows = {}
    for p, r in bindings(root, key):
        if p['method'] != 'wide':
            continue
        marker = tuple(p[k] for k in ['point', 'estimated_diameter_mm', 'radius', 'direction', 'split'])
        if marker in rows or r is None or p['rank'] or p['diameter_mm'] != d:
            raise ValueError(f'Unexpected lane {marker} in {key}')
        angle = np.deg2rad(p['direction'])
        delta = np.subtract(p['xy_mm'], p['measured_xy_mm'])
        expected_delta = p['radius']*np.array([np.cos(angle), np.sin(angle)])
        if not np.allclose(delta, expected_delta, atol=1e-10, rtol=0):
            raise ValueError(f'Signed placement mismatch {marker}')
        # BodyMonitor starts from the settled body pose. Compare sampled
        # maxima through the terminal tick, separately from physical success.
        stop = (r['peak_translation_mm'] > 3. or r['peak_rotation_deg'] > .5 or
                r['peak_drift_mm'] > 4.)
        if stop != r['would_abort'] or stop != (0 <= r['body_stop_tick'] <= r['tick']):
            raise ValueError(f'Inconsistent body monitor {marker}')
        reason = strict_reason(r)
        r = dict(r, reason=reason, held=reason == 'success', accepted=reason == 'success' and not stop)
        rows[marker] = (p, r)
    if set(rows) != set(expected(d)):
        raise ValueError(f'Missing or extra trial in {key}')
    return rows


def matched(root, d):
    fixed = _index(root, f'pair-{d}', d)
    free = _index(root, f'free-live-{d}', d)
    for marker, (p, a) in fixed.items():
        q, b = free[marker]
        for field in ('commands_sha256', 'xy_mm', 'measured_xy_mm', 'q_deg', 'weights',
                      'feature', 'root', 'family'):
            if p[field] != q[field]:
                raise ValueError(f'Unmatched {field} in D{d} at {marker}')
        yield p, a, b


def _kind(p):
    if p['split'] == 'nominal':
        return 'nominal'
    if not p['radius']:
        return 'diameter'
    return 'xy' if p['diameter_mm'] == p['estimated_diameter_mm'] else 'joint'


def summary(rows):
    def mode(index):
        data = [r[index] for r in rows]
        return dict(grasp=sum(r['grasp'] for r in data),
                    lift=sum(r['lift'] for r in data), held=sum(r['held'] for r in data),
                    accepted=sum(r['accepted'] for r in data), abort=sum(r['would_abort'] for r in data),
                    negative_start_gap=sum(r['initial_gap_mm'] < 0 for r in data),
                    first_tick_penetration=sum(r['first_step_object_penetration_mm'] > 0 for r in data),
                    accepted_negative_gap=sum(r['accepted'] and r['initial_gap_mm'] < 0 for r in data),
                    reasons=dict(Counter(r['reason'] for r in data)))

    return dict(n=len(rows), fixed=mode(1), planted=mode(2),
                lost=sum(a['accepted'] and not b['accepted'] for _, a, b in rows),
                gained=sum(b['accepted'] and not a['accepted'] for _, a, b in rows),
                both=sum(a['accepted'] and b['accepted'] for _, a, b in rows))


def sampled_ranges(nominal, offsets, mode):
    """All shorter, tested radii in all eight directions must pass as well."""
    def capture(row):
        return row[mode]['accepted'] and row[mode]['initial_gap_mm'] >= 0.

    centres = {(p['diameter_mm'], p['point']): capture((p, a, b))
               for p, a, b in nominal if p['point'] in PROBES}
    rays = defaultdict(dict)
    for row in offsets:
        p = row[0]
        key = (p['diameter_mm'], p['point'], p['direction'])
        rays[key][p['radius']] = capture(row)

    shortest = dict.fromkeys(centres, max(RADII))
    recovered = 0
    for (d, point, _), passes in rays.items():
        key = (d, point)
        tests = [centres[key], *(passes[r] for r in RADII)]
        if all(tests):
            continue
        first = tests.index(False)
        recovered += int(any(tests[first+1:]))
        # -1 marks a failed centre, 0 a passed centre only.
        shortest[key] = min(shortest[key], (-1, 0, *RADII)[first])
    return dict(directions_tested=len(rays), failed_then_passed=recovered,
                max_contiguous_sample_mm=dict(Counter(shortest.values())),
                by_probe={f'{d:g}/{p}': v for (d, p), v in shortest.items()})


def floating(root, d, group):
    """Estimate axial offset from planted traces at the actual sample ticks."""
    base = root/'in'/f'float-{d}'
    out = root/'out'/base.name
    meta, replay = read(base.with_suffix('.json')), read(out.with_suffix('.json'))
    source = read(root/'out'/f'free-live-{d}.json')
    for key in ('free', 'stance', 'settings', 'seed', 'height_m', 'mass_kg', 'inertia_kg_m2',
                'dt_s', 'substeps', 'policy_sha256', 'urdf_sha256', 'diameter_mm', 'genesis_version'):
        if replay[key] != source[key]:
            raise ValueError(f'Planted profile mismatch in {key}')
    if digest(base.with_suffix('.npz')) != meta['input_sha256'] or replay['input_sha256'] != meta['input_sha256']:
        raise ValueError('Unexpected trace commands')
    nominal = {p['point']: (p, b) for p, _, b in group}
    with np.load(out.with_suffix('.npz'), allow_pickle=False) as z:
        t, links = z['ticks'], z['links'].tolist()
        poses, obj, valid, cmd = z['poses'], z['object_pose'], z['valid'], z['commands']
    with np.load(base.with_suffix('.npz'), allow_pickle=False) as batch:
        commands = batch['commands']
        if not np.allclose(cmd, commands[:, t], atol=1e-7, rtol=0):
            raise ValueError('Trace commands do not match input')
    result = []
    for p in meta['rows']:
        point, i = p['point'], p['lane']
        plan, original = nominal[point]
        r = replay['rows'][i]
        if (command_hash(commands[i]) != p['commands_sha256']
                or p['commands_sha256'] != plan['commands_sha256'] or r['index'] != i
                or r['xy_mm'] != plan['xy_mm'] or not np.array_equal(valid[i], t <= r['tick'])):
            raise ValueError('Trace and original lane do not correspond')
        times = t[valid[i]]
        pose, cylinder = poses[i, valid[i]], obj[i, valid[i]]
        jaw = pose[:, links.index('node9')]
        centre = 1000*_local(jaw, cylinder[:, :3])
        centre[:, 0] -= 50.
        tilt = np.rad2deg(np.arccos(np.clip(_rot(cylinder)[:, 2, 2], -1., 1.)))
        weight = np.einsum('nji,j->ni', _rot(jaw), np.array([0., 0., -9.81*replay['mass_kg']]))
        # External moment of the object's weight about the end of node9.
        # It is not a measurement of the net contact forces.
        moment = np.cross(centre, weight)[:, 2]
        events = {}
        for event, tick in [('contact', r['first_distal_tick']), ('lift', r['lift_tick']),
                            ('last', int(times[-1]))]:
            if tick is None:
                continue
            j = int(np.argmin(abs(times-tick)))
            events[event] = dict(tick=int(times[j]), transverse_mm=float(centre[j, 1]),
                                 tilt_deg=float(tilt[j]), moment_n_mm=float(moment[j]))
        result.append(dict(point=point, events=events, verdict=strict_reason(r),
                           original=original['reason'], base_z_mm=float(pose[0, links.index('base'), 2]*1000),
                           wedge_z_mm=float(pose[0, links.index('wedge'), 2]*1000)))
    return result


def development(root, tag, d):
    """Keep each candidate separate, including failures even if another worked."""
    by_method = {}
    probes = defaultdict(list)
    chart = root/'geometry'/f'lattice-{d}.json'
    key = f'{tag}-{d}'
    if read(root/'in'/f'{key}.json')['chart_sha256'] != digest(chart):
        raise ValueError(f'Changed input chart {key}')
    points = {p['point']: p for p in read(chart)['lattice']}
    for mode, replay in [('fixed', key), ('planted', f'free-{key}')]:
        if not (root/'out'/f'{replay}.json').exists():
            continue
        plan_hashes = {}
        for p, r in bindings(root, replay):
            plan = points[p['point']]
            if 'commands_sha256' in p:
                pair = (p['method'], p['point'])
                if plan_hashes.setdefault(pair, p['commands_sha256']) != p['commands_sha256']:
                    raise ValueError(f'Changed commands after perturbation in {replay}')
            if p['split'] == 'tolerance':
                probes[p['method'], mode].append(r)
                continue
            rows = by_method.setdefault(p['method'], {}).setdefault(mode, {})
            if (p['point'] in rows or r is None or p['split'] != 'development' or p['rank']
                    or p['xy_mm'] != plan['solutions'][0]['xy_mm'] or p['q_deg'] != plan['q_deg']
                    or p['weights'] != plan['weights']):
                raise ValueError(f'Unexpected development lane {replay}:{p["point"]}')
            rows[p['point']] = r
    result = {}
    for method, modes in by_method.items():
        info = {}
        common = set(points)
        for mode, rows in modes.items():
            if rows.keys() != points.keys():
                raise ValueError(f'Incomplete method {key}/{method}')
            ok = {i: r for i, r in rows.items() if strict_reason(r) == 'success'
                  and not r['would_abort'] and r['initial_gap_mm'] >= 0}
            slip = [r['slip_mm'] for r in ok.values()]
            common.intersection_update(ok)
            info[mode] = dict(n=len(rows), accepted=len(ok), failed=sorted(points.keys()-ok.keys()),
                              verdicts=dict(Counter(map(strict_reason, rows.values()))),
                              interrupted=sum(r['hold_interruptions'] > 0 for r in ok.values()),
                              slip_median_mm=float(np.median(slip)) if ok else None,
                              slip_max_mm=max(slip, default=None),
                              last_s=max((r['duration_s'] for r in ok.values()), default=None))
            tests = probes[method, mode]
            if tests:
                info[mode]['xy'] = dict(n=len(tests), accepted=sum(
                    strict_reason(r) == 'success' and not r['would_abort'] and r['initial_gap_mm'] >= 0
                    for r in tests))
        info['both'] = len(common) if len(modes) == 2 else None
        result[method] = info
    return result


def check_charts(prior):
    """Independent solver round trip for all roots, including non-primary ones."""
    from .blend import validate
    from .wide_core import Planner
    from .wide_small import STEP, STOP_DIAMETER
    from .wide_small_refined import rule

    planner = Planner(prior)
    empty, ambiguous = [], []
    count = tested = 0
    peak = np.zeros(4)
    for d in [*np.arange(50., 100.001, .5), STOP_DIAMETER]:
        points = planner.lattice(d)
        count += len(points)
        empty.extend((d, p['point'], p['failed_stage']) for p in points if not p['solutions'])
        roots = [(p['point'], c) for p in points for c in p['solutions']]
        inverse = planner.invert(d, [c['xy_mm'] for _, c in roots])
        for (point, root), (_, hits) in zip(roots, inverse, strict=True):
            if len(hits) != 1:
                ambiguous.append((d, point, root['root'], len(hits)))
                continue
            c, w = hits[0]
            if not np.allclose(c['q_deg'], root['q_deg'], atol=1e-7, rtol=0):
                raise ValueError(f'Wrong inverse solution D{d}/{point}')
            a, _ = planner.src.commands(w)
            _, path = rule(d, a, planner.kernel, w, c['q_deg'], c)
            rates = np.abs(np.diff(validate(path), axis=0)) / STEP
            peak = np.maximum(peak, rates.max(axis=0))
            tested += 1

    def commands(d):
        rows = []
        for p in planner.lattice(d):
            w = p['weights']
            a, _ = planner.src.commands(w)
            c = p['solutions'][0]
            rows.append(rule(d, a, planner.kernel, w, c['q_deg'], c)[1])
        return np.asarray(rows)

    change = {}
    for d in (55, 60, 62.5, 65, 70, 75, 80, STOP_DIAMETER, 85, 90, 95):
        delta = abs(commands(d+.0001)-commands(d-.0001)).max(axis=(0, 1))
        change[d] = (delta * [1000., 180/np.pi, 900/np.pi, 900/np.pi]).tolist()
    return dict(lattice_points=count, empty=empty, ambiguous=ambiguous, valid_commands=tested,
                peak_slew_fraction=peak.tolist(), seam_delta_mm_deg_total=change)


def report(root):
    by_d, by_error, by_condition = defaultdict(list), defaultdict(list), defaultdict(list)
    anchors = {}
    for d in range(50, 166, 5):
        for row in matched(root, d):
            p, _, _ = row
            group = _kind(p)
            estimate = p['estimated_diameter_mm']
            # Only the true scene may vary for a fixed planner input.
            value = (p['commands_sha256'], p['measured_xy_mm'], p['weights'], p['q_deg'])
            if anchors.setdefault((estimate, p['point']), value) != value:
                raise ValueError('Controller output changed with ground truth')
            by_error[group].append(row)
            by_d[d, group].append(row)
            by_condition[group, d-estimate, p['radius']].append(row)

    def group(rows):
        return {'/'.join(map(str, key)): summary(items) for key, items in rows.items()}
    traces = {d: floating(root, d, by_d[d, 'nominal']) for d in (50, 55, 60)
              if (root/'out'/f'float-{d}.npz').exists()}
    candidates = {f'{tag}-{d}': development(root, tag, d)
                  for tag, ds in [('level', (50, 55, 60)), ('edge', (60, 65)), ('improve', (60,)),
                                  ('pivot', (50, 55, 60, 65, 80, 90, 100, 110))]
                  for d in ds if (root/'in'/f'{tag}-{d}.json').exists()}
    return dict(scope='Frozen D50–165. Signed error is actual minus estimate.', traces=traces,
                development=candidates,
                total={k: summary(v) for k, v in by_error.items()},
                sampled_ranges={name: sampled_ranges(by_error['nominal'], by_error['xy'], mode)
                                for mode, name in [(1, 'fixed'), (2, 'planted')]},
                small_direction={angle: summary([r for r in by_error['xy']
                                                 if r[0]['direction'] == angle and r[0]['diameter_mm'] <= 60])
                                 for angle in DIRECTIONS},
                diameter_kind=group(by_d), kind_signed_d_radius=group(by_condition))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--check-charts', type=Path, metavar='PRIOR')
    args = parser.parse_args()
    result = report(args.root)
    if args.check_charts:
        result['command_checks'] = check_charts(args.check_charts)
    print(json.dumps(result, indent=2, allow_nan=False))
