r"""Paired offline tolerance study for an already evaluated open-loop method.

From the checkout, set T to a fresh directory, K to geometry/kernel.js,
I to the nominal input directory, R to its fixed replay results directory and
M to the method name. Each nominal JSON has its matching NPZ beside it.

    export PYTHONPATH=payload/runtime/common/protocol:payload/runtime/docker/sim/app:payload/runtime/docker/pilot/app:model:.
    pkg=workbench.research.experiments.hug_diameter
    python3 -m "$pkg.tolerance" plan "$T" --kernel "$K" --method "$M" \
        --nominal "$I/d110.json" "$R/d110.json" \
        --nominal "$I/d125.json" "$R/d125.json" \
        --nominal "$I/d140.json" "$R/d140.json"

On the assigned Sim machine with the same model and policy profile, use the
identical NPZ in both body modes. See physics.py for --urdf and --policy.

    for f in "$T"/tol-*.npz; do
        name=$(basename "$f" .npz)
        python3 -m "$pkg.physics" "$f" "$T/fixed/$name.json"
        python3 -m "$pkg.physics" "$f" "$T/free/$name.json" --free
    done

After collecting those reports, run locally

    python3 -m "$pkg.tolerance" report "$T"

The default actual diameters are 110, 115, 123, 125, 127, 135 and 140 mm.
Cases at 115 and 135 mm use the two eligible estimated diameters each. All
admitted rank-zero policies, including failed controls, enter the design.
The budget limits physical lanes per actual diameter and body condition.
Full candidate counts and the numbers screened out before selection are in
plan.json. The preparation/housing screen is conservative and does not
establish global inaccessibility or dynamic collision freedom.

X, Y, D are the nominal solver coordinates and estimated diameter of a
particular policy query. All errors are true minus estimated, in mm. No
command is re-solved after perturbation. A body stop is a shadow check only.
summary.json counts geometry exclusions, actual physical outcomes and stops
separately. rows.json contains the individual viewer records. capture.json
records only consecutive verified radii at each angle, never bridging missing
trials. These are sampled boundaries, not guarantees between samples.

The empirical model estimates local frequencies conditional on the selected
method, body mode and admission screen. Use Model.load(path).predict(x, y, D,
dx, dy, dD, free=False). It abstains off the nominal catalogue, off measured
diameter pairs and in sparse neighbourhoods. It cannot authorize deployment.
Validation holds out entire point IDs across diameters, including their zero
controls. Adaptive samples are targeted, so their pooled success rate does
not estimate the success rate of uniformly distributed perturbations.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from ..mobile_manipulation.d100_offsets import ANGLES, RADII
from . import geometry
from .reuse import clearances, digest, write_batch


DEFAULT_ACTUAL = (110, 115, 123, 125, 127, 135, 140)
ERRORS = (-10, -5, -2, 0, 2, 5, 10)
MODES = ('fixed', 'free')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')


def _profile(replay):
    return {key: replay[key] for key in ('urdf_sha256', 'policy_sha256', 'settings', 'dt_s',
                                        'substeps', 'genesis_version', 'height_m', 'mass_kg')}


def _verify(index, replay, free, profile):
    d = index['diameter_mm']
    if (replay['schema'] != 'hug-diameter-replay-v1' or replay['free'] is not free
            or d != replay['diameter_mm'] or replay['input_sha256'] != index['input_sha256']
            or _profile(replay) != profile or replay['settings']['hold_duration_s'] != 5
            or replay['height_m'] != 1.1 or not np.isclose(replay['mass_kg'], .3)
            or replay['dt_s'] != .01 or replay['substeps'] != 4):
        raise ValueError('Inconsistent replay profile or identity')
    expected = [r for r in index['rows'] if r.get('lane') is not None]
    actual = {r['index']: r for r in replay['rows']}
    if (sorted(r['lane'] for r in expected) != list(range(len(expected)))
            or sorted(actual) != list(range(len(expected))) or len(actual) != len(replay['rows'])):
        raise ValueError('Missing or duplicate replay lane')
    for r in expected:
        result = actual[r['lane']]
        if (result['xy_mm'] != r['xy_mm'] or result['diameter_mm'] != d
                or result['measured_xy_mm'] != r.get('measured_xy_mm', r['xy_mm'])
                or result['would_abort'] is not (result['body_stop_tick'] >= 0)
                or (not free and result['would_abort'])
                or result['success'] is not (result['reason'] == 'success')
                or (result['success'] and (result['hold_s'] < 5 or not result['grasp']))):
            raise ValueError('Mismatched solver point, stop or verdict')
    return actual


@dataclass
class Nominal:
    d: float
    row: dict
    command: np.ndarray
    success: bool

    @property
    def point(self):
        return self.row['point']


def _sources(nominal, method, kernel_sha):
    sources, provenance, profile = [], [], None
    seen = set()
    identity = None
    for index_path, result_path in nominal:
        npz = index_path.with_suffix('.npz')
        index, replay = read(index_path), read(result_path)
        d = index['diameter_mm']
        run = {key:index.get(key) for key in ('library_sha256','banks','source_sha256','kernel_sha256')}
        run['replay_seed'] = replay.get('seed')
        if identity is not None and run != identity:
            raise ValueError('Nominal batches do not share a policy bank, code and seed')
        identity = run
        if (digest(npz) != index['input_sha256']
                or index.get('kernel_sha256', kernel_sha) != kernel_sha):
            raise ValueError('Nominal input hash or preparation kernel changed')
        profile = profile or _profile(replay)
        results = _verify(index, replay, False, profile)
        with np.load(npz, allow_pickle=False) as data:
            commands, xy = data['commands'], data['xy_mm']
            if (data['diameter_mm'].item() != d or commands.shape != (len(results), 2001, 4)
                    or xy.shape != (len(results), 2) or not np.isfinite(commands).all()):
                raise ValueError('Invalid nominal command batch')
        excluded, count = [], 0
        for row in index['rows']:
            if row['method'] != method or row.get('rank', 0) != 0:
                continue
            if row.get('lane') is None:
                excluded.append(dict(point=row['point'], reason=row.get('unsupported', 'no_command')))
                continue
            key = (d, row['point'])
            lane = row['lane']
            if (key in seen or not np.array_equal(xy[lane], row['xy_mm'])
                    or row.get('measured_xy_mm', row['xy_mm']) != row['xy_mm']):
                raise ValueError('Require unique, unperturbed nominal points')
            seen.add(key)
            sources.append(Nominal(d, row, commands[lane], results[lane]['success']))
            count += 1
        if not count:
            raise ValueError(f'No nominal commands for {method} at D{d}')
        provenance.append(dict(estimated_diameter_mm=d, supported=count, excluded=excluded, identity=identity,
                               index=index_path.name, index_sha256=digest(index_path),
                               input_sha256=index['input_sha256'], replay_sha256=digest(result_path)))
    return sorted(sources, key=lambda s: (s.d, s.point)), provenance, profile


def _offsets():
    yield 0, None, np.zeros(2)
    for radius in RADII:
        for angle in ANGLES:
            a = np.deg2rad(angle)
            yield radius, angle, radius*np.array([np.cos(a), np.sin(a)])


def _acquisition(sources, heldout, actual, points, margins):
    """Rank test candidates only. Never treat this proxy as a physical verdict.

    A positive x error moves the cylinder towards the housing. An increase
    in radius reduces this lateral clearance by the same amount. Compare that
    displaced location to nearby training controls, then prefer both outcome
    transitions and small positive approach margins. The 20/40 mm bandwidths
    approximate the transverse and longitudinal scales of the D100 workspace.
    """
    score = 1/(1+np.maximum(margins, 0)/5)
    for i, source in enumerate(sources):
        if source.point in heldout:
            continue
        train = [s for s in sources if s.d == source.d and s.point not in heldout]
        xy = np.array([s.row['xy_mm'] for s in train])
        y = np.array([s.success for s in train], float)
        near = points[i]+[(actual-source.d)/2, 0.]
        distance = ((near[:, None]-xy)/[20., 40.])**2
        weight = np.exp(-.5*distance.sum(2))
        p = (weight*y).sum(1)/weight.sum(1)
        score[i] += 4*p*(1-p)
    return score


def _select(sources, heldout, actual, budget, kernel, seed):
    n = len(sources)
    if budget < n:
        raise ValueError('Budget must include all nominal controls')
    rng = np.random.default_rng(seed)
    offsets = list(_offsets())
    delta = np.stack([v for _, _, v in offsets])
    points = np.array([s.row['xy_mm'] for s in sources])[:, None, :]+delta
    gates = clearances(points.reshape(-1, 2).tolist(), actual, kernel)
    margin = np.array([min(g['minimum_gap_mm']-g['required_clearance_mm'], g['housing_gap_mm']-1.)
                       for g in gates]).reshape(n, -1)
    eligible = np.array([not g['blocked'] for g in gates]).reshape(n, -1)
    priority = _acquisition(sources, heldout, actual, points, margin)
    chosen = {}
    used = 0

    def take(i, j, purpose):
        nonlocal used
        if used < budget and (i, j) not in chosen:
            chosen[i, j] = purpose
            used += int(eligible[i, j])

    for i in range(n):
        take(i, 0, 'centre')
    # Audit offsets are fixed independently of every physical verdict.
    audit = [i for i, s in enumerate(sources) if s.point in heldout]
    train = [i for i in range(n) if i not in audit]
    for r in rng.permutation(len(RADII)):
        for i in rng.permutation(audit):
            take(int(i), int(1+r*len(ANGLES)+rng.integers(len(ANGLES))), 'heldout')
    # One complete radial stencil gives a measured table row including any
    # disjoint failures. Large/mixed batches retain room for targeted probes.
    if train and used+len(offsets)-1 <= budget*.75:
        ref = min(train, key=lambda i: np.linalg.norm(np.array(sources[i].row['weights'])-1/3))
        for j in range(1, len(offsets)):
            take(ref, j, 'full_stencil')
    for i in rng.permutation(train):
        take(int(i), int(rng.integers(1, len(offsets))), 'exploration')

    # Downweight redundant neighbours of a chosen offset at this same point.
    distances = np.linalg.norm(delta[:, None]-delta, axis=2)
    separation = np.full_like(priority, np.inf)
    for i, j in chosen:
        separation[i] = np.minimum(separation[i], distances[j])
    candidate = eligible.copy()
    candidate[audit] = False
    while used < budget:
        score = np.where(candidate, (.1+priority)*np.minimum(separation/12, 1), 0.)
        i, j = map(int, np.unravel_index(np.argmax(score), score.shape))
        if score[i, j] == 0:
            break
        take(i, j, 'boundary')
        separation[i] = np.minimum(separation[i], distances[j])

    rows, commands = [], []
    for (i, j), purpose in chosen.items():
        s = sources[i]
        radius, angle, shift = offsets[j]
        row = {k: s.row[k] for k in ('method', 'point', 'q_deg', 'weights', 'root', 'feature', 'mu_min')
               if k in s.row}
        row.update(rank=0, diameter_mm=actual, estimated_diameter_mm=s.d, diameter_error_mm=actual-s.d,
                   xy_mm=points[i, j].tolist(), measured_xy_mm=s.row['xy_mm'], delta_xy_mm=shift.tolist(),
                   radius_mm=radius, angle_deg=angle, source_lane=s.row['lane'],
                   source_split=s.row.get('split'), split='tolerance', probe=purpose,
                   model_split='holdout' if s.point in heldout else 'train',
                   approach_margin_mm=float(margin[i, j]))
        row['error_type'] = ('both' if radius else 'diameter') if actual != s.d else ('xy' if radius else 'control')
        if eligible[i, j]:
            row['lane'] = len(commands)
            commands.append(s.command)
        else:
            row['unsupported'] = 'preparation'
        rows.append(row)
    totals = dict(candidates=int(eligible.size), candidates_blocked=int((~eligible).sum()),
                  selected=len(rows), physical=len(commands), probes=dict(Counter(r['probe'] for r in rows)))
    return rows, commands, totals


def plan(output, *, nominal, method, kernel=None, actual=DEFAULT_ACTUAL, budget=480, seed=71):
    code = geometry.load_kernel(kernel)
    kernel_sha = hashlib.sha256(code.encode()).hexdigest()
    sources, provenance, profile = _sources(nominal, method, kernel_sha)
    ids = sorted({s.point for s in sources})
    if len(ids) < 2 or len(set(actual)) != len(actual) or not actual:
        raise ValueError('Need distinct actual diameter batches and at least two nominal points')
    heldout = sorted(map(int, np.random.default_rng(seed).choice(ids, max(1, len(ids)//5), replace=False)))
    eligible = {d: [s for s in sources if d-s.d in ERRORS] for d in actual}
    if any(not src or len(src) > budget for src in eligible.values()):
        raise ValueError('Each requested diameter needs a source within the specified error grid and controls budget')
    manifest = dict(schema='hug-diameter-tolerance-plan-v1', method=method, kernel_sha256=kernel_sha,
                    sources=provenance, profile=profile, seed=seed, budget=budget, heldout_points=heldout,
                    error_sign='actual - estimated', angles_deg=ANGLES, radii_mm=RADII, batches={})
    if (output/'plan.json').exists():
        raise FileExistsError('Use a fresh tolerance output directory')
    for d, src in eligible.items():
        name = f'tol-{d:g}'
        rows, commands, totals = _select(src, heldout, d, budget, code, seed+int(d))
        write_batch(output, name, d, rows, commands, phase='tolerance', kernel_sha256=kernel_sha)
        manifest['batches'][name] = dict(totals, actual_mm=d, errors_mm=sorted({d-s.d for s in src}),
                                         index_sha256=digest(output/f'{name}.json'))
        print(name, totals, flush=True)
    write(output/'plan.json', manifest)
    return manifest


def _group(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


PAIR = ('free', 'estimated_diameter_mm', 'diameter_error_mm')


class Model:
    """Local sample frequencies with at most one vote per nominal policy.

    Compare only identical diameter pairs and body modes. The fixed bandwidths
    in mm are design scales, not fitted cutoffs. Eight nearest distinct
    policies vote with Gaussian weights. At least three must lie within 2.5
    bandwidths. No holdout outcome is saved in the model.
    """
    schema = 'hug-diameter-local-frequency-v1'
    scales = np.array([20., 40., 12., 12.])

    def __init__(self, data):
        from scipy.spatial import ConvexHull
        if data['schema'] != self.schema:
            raise ValueError('Unknown tolerance model')
        self.data = data
        self.groups = {}
        for group in data['groups']:
            train = np.asarray(group['train'], float).reshape(-1, 7)
            coords = train[:, :4]
            if len(coords) < 3 or np.linalg.matrix_rank(coords[:, 2:]-coords[0, 2:]) < 2:
                continue
            key = tuple(group[k] for k in PAIR)
            self.groups[key] = (coords, train[:, 4:], np.array(group['centres']),
                                np.array(group['margins']), ConvexHull(coords[:, 2:]).equations)

    @classmethod
    def fit(cls, rows, method):
        groups = []
        for key, samples in _group(rows, PAIR).items():
            train, centres = [], []
            for r in samples:
                if r['radius_mm'] == 0:
                    centres.append(r['measured_xy_mm'])
                if r['success'] is None or r['model_split'] != 'train':
                    continue
                train.append([*r['measured_xy_mm'], *r['delta_xy_mm'], r['point'],
                              int(r['success']), int(r['would_abort'])])
            # The screen is purely geometric and can be applied to unseen queries.
            # Include all screened margins, including those without physical labels.
            margins = [[*r['xy_mm'], r['approach_margin_mm']] for r in samples]
            groups.append(dict(zip(PAIR, key), train=train, centres=centres, margins=margins))
        return cls(dict(schema=cls.schema, method=method, groups=groups))

    @classmethod
    def load(cls, path):
        return cls(read(path))

    def predict(self, x_mm, y_mm, diameter_mm, dx_mm, dy_mm, diameter_error_mm, *, free=False):
        """Estimate p(hold), p(stop), and p(hold and no stop), given admission."""
        def abstain(reason):
            return dict(supported=False, reason=reason, p_success=None)

        if type(free) is not bool or not np.isfinite([x_mm, y_mm, diameter_mm, dx_mm, dy_mm, diameter_error_mm]).all():
            raise ValueError('Require a Boolean body condition and finite solver coordinates')
        key = free, diameter_mm, diameter_error_mm
        if key not in self.groups:
            return abstain('unmeasured_diameter_pair_or_body')
        coords, labels, centres, margins, hull = self.groups[key]
        query = np.array([x_mm, y_mm, dx_mm, dy_mm])
        if not np.any(np.linalg.norm(centres-query[:2], axis=1) <= 1e-6):
            return abstain('not_a_nominal_policy')
        if np.any(hull[:, :2]@query[2:]+hull[:, 2] > 1e-8):
            return abstain('outside_sampled_offsets')
        # Distance to a fixed envelope is 1-Lipschitz. A positive lower bound
        # certifies only preparation clearance at this actual diameter.
        distance = np.linalg.norm(margins[:, :2]-(query[:2]+query[2:]), axis=1)
        if np.max(margins[:, 2]-distance) <= 0.:
            return abstain('approach_clearance_unverified')
        d2 = np.square((coords-query)/self.scales).sum(1)
        order = np.argsort(d2, kind='stable')
        _, first = np.unique(labels[order, 0], return_index=True)
        use = order[np.sort(first)[:8]]
        use = use[d2[use] <= 2.5**2]
        if len(use) < 3:
            return abstain('sparse_neighbourhood')
        weight = np.exp(-.5*d2[use])
        hold, stop = labels[use, 1:].T
        probabilities = np.average([hold, stop, hold*(1-stop)], axis=1, weights=weight)
        return dict(supported=True, p_success=float(probabilities[0]), p_would_abort=float(probabilities[1]),
                    p_success_without_abort=float(probabilities[2]), policies=len(use),
                    nearest_distance=float(np.sqrt(d2[use[0]])))


def validation(model, rows):
    """Score held-out policies only. A constant train prevalence is the baseline."""
    test = [r for r in rows if r['model_split'] == 'holdout' and r['success'] is not None]
    labels, predictions, baseline = [], [], []
    skipped = Counter()
    for r in test:
        pred = model.predict(*r['measured_xy_mm'], r['estimated_diameter_mm'], *r['delta_xy_mm'],
                             r['diameter_error_mm'], free=r['free'])
        r['prediction'] = pred
        if not pred['supported']:
            skipped[pred['reason']] += 1
            continue
        train = model.groups[tuple(r[k] for k in PAIR)][1]
        hold, stop = train[:, 1:].T
        baseline.append([hold.mean(), stop.mean(), (hold*(1-stop)).mean()])
        labels.append([r['success'], r['would_abort'], r['success'] and not r['would_abort']])
        predictions.append([pred['p_success'], pred['p_would_abort'], pred['p_success_without_abort']])
    out = dict(eligible=len(test), predicted=len(labels), abstentions=dict(skipped))
    if labels:
        for j, key in enumerate(('hold', 'would_abort', 'hold_without_abort')):
            truth, pred, constant = (np.array(v)[:, j] for v in (labels, predictions, baseline))
            decision = pred >= .5
            out[key] = dict(positives=int(truth.sum()), brier=float(np.mean((pred-truth)**2)),
                            constant_brier=float(np.mean((constant-truth)**2)),
                            accuracy=float((decision == truth).mean()),
                            false_positive=int((decision & ~truth).sum()),
                            false_negative=int((~decision & truth).sum()))
    return out


def _capture(rows):
    """Return only a measured radial prefix, preserving missing and blocked bins."""
    table = []
    for _, cases in _group(rows, (*PAIR, 'point')).items():
        lookup = {(r['radius_mm'], r['angle_deg']): r for r in cases}
        centre = lookup[0, None]
        if len(lookup) != len(cases):
            raise ValueError('Duplicate offset cell')
        item = {k: centre[k] for k in (*PAIR, 'point', 'diameter_mm', 'method', 'measured_xy_mm',
                                       'weights', 'source_lane', 'q_deg') if k in centre}
        for include_stop, field in [(False, 'physical_mm'), (True, 'without_abort_mm')]:
            rays = []
            for a in ANGLES:
                last = None
                reason = 'right_censored'
                for radius in (0, *RADII):
                    r = lookup.get((radius, a if radius else None))
                    if r is None:
                        reason = 'unmeasured'
                        break
                    if r['success'] is not True:
                        reason = r['reason']
                        break
                    if include_stop and r['would_abort']:
                        reason = 'would_abort'
                        break
                    last = radius
                rays.append([last, reason])
            item[field] = rays
        table.append(item)
    return dict(schema='offline-hug-diameter-capture-v1', angles_deg=ANGLES, radii_mm=RADII,
                columns=['verified_prefix_mm', 'first_limit'], rows=table)


def _counts(rows):
    actual = [r for r in rows if r['success'] is not None]
    failed = [r for r in actual if not r['success']]
    return dict(selected=len(rows), blocked=len(rows)-len(actual), replayed=len(actual),
                grasp=sum(r['grasp'] for r in actual), lift=sum(r['lift'] for r in actual),
                success=sum(r['success'] for r in actual), would_abort=sum(r['would_abort'] for r in actual),
                success_without_abort=sum(r['success'] and not r['would_abort'] for r in actual),
                no_grasp=sum(not r['grasp'] for r in failed),
                grasp_without_lift=sum(r['grasp'] and not r['lift'] for r in failed),
                lift_without_hold=sum(r['lift'] for r in failed),
                failures=dict(Counter(r['reason'] for r in failed)))


def _collect(output, manifest):
    rows, files = [], {}
    paired = Counter()
    for key, batch in manifest['batches'].items():
        index_path = output/f'{key}.json'
        index = read(index_path)
        if digest(index_path) != batch['index_sha256'] or index['kernel_sha256'] != manifest['kernel_sha256']:
            raise ValueError('Tolerance batch index changed')
        if batch['physical'] and digest(output/f'{key}.npz') != index['input_sha256']:
            raise ValueError('Tolerance commands changed')
        match = {}
        for mode in MODES:
            free = mode == 'free'
            if not batch['physical']:
                match[mode] = {}
                continue
            path = output/mode/index_path.name
            match[mode] = _verify(index, read(path), free, manifest['profile'])
            files[str(path.relative_to(output))] = digest(path)
        for source in index['rows']:
            lane = source.get('lane')
            if lane is not None:
                paired[tuple(match[m][lane]['success'] for m in MODES)] += 1
            for mode in MODES:
                row = dict(source, free=mode == 'free', batch=key)
                if lane is None:
                    row.update(success=None, reason=source['unsupported'])
                else:
                    result = match[mode][lane]
                    fault = [k for k, v in result.get('joint_fault_flags', {}).items() if v]
                    row.update(result, fault=fault or result.get('fault_links'))
                rows.append(row)
    comparisons = [dict(fixed_success=a, free_success=b, count=n) for (a, b), n in sorted(paired.items())]
    return rows, files, comparisons


def report(output):
    manifest = read(output/'plan.json')
    rows, files, paired = _collect(output, manifest)
    model = Model.fit(rows, manifest['method'])
    def counts(keys):
        return [dict(zip(keys, key), **_counts(group)) for key, group in _group(rows, keys).items()]

    summary = dict(schema='hug-diameter-tolerance-report-v1', method=manifest['method'],
                   plan_sha256=digest(output/'plan.json'), files=files, paired=paired,
                   by_body=counts(('free',)), by_pair=counts(PAIR), by_radius=counts(('free', 'radius_mm')),
                   by_error_type=counts(('free', 'error_type')),
                   by_pair_radius=counts((*PAIR, 'radius_mm')),
                   by_error=counts(('free', 'diameter_error_mm')),
                   by_probe=counts(('free', 'probe')), heldout_points=manifest['heldout_points'],
                   validation={mode: validation(model, [r for r in rows if r['free'] == (mode == 'free')])
                               for mode in MODES})
    artifacts = dict(summary=summary, rows=rows, model=model.data, capture=_capture(rows))
    if any((output/f'{name}.json').exists() for name in artifacts):
        raise FileExistsError('Existing report files must be preserved')
    for name, data in artifacts.items():
        write(output/f'{name}.json', data)
    print(json.dumps(dict(by_body=summary['by_body'], validation=summary['validation']), indent=2))
    return summary


def main():
    parser = ArgumentParser(description='Fixed-command XY and diameter error study')
    sub = parser.add_subparsers(required=True)
    prepare = sub.add_parser('plan')
    prepare.add_argument('output', type=Path)
    prepare.add_argument('--method', required=True)
    prepare.add_argument('--nominal', type=Path, nargs=2, action='append', metavar=('INDEX', 'RESULT'), required=True)
    prepare.add_argument('--kernel', type=Path)
    prepare.add_argument('--actual', type=float, nargs='+', default=DEFAULT_ACTUAL)
    prepare.add_argument('--budget', type=int, default=480)
    prepare.add_argument('--seed', type=int, default=71)
    prepare.set_defaults(call=plan)
    collect = sub.add_parser('report')
    collect.add_argument('output', type=Path)
    collect.set_defaults(call=report)
    args = vars(parser.parse_args())
    args.pop('call')(**args)


if __name__ == '__main__':
    main()
