"""Check unloaded stop geometry and summarize independently recorded replays.

Run with PRIOR_STUDY WIDE_STUDY NEW.json. Repeat --batch a-50 etc. as
reports arrive. Stop calculations are for a smooth side, not force readings.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import numpy as np

from . import geometry as g, outcomes, reuse
from .wide_measurements import strict_reason
from .wide_small import STOP_DIAMETER


def _radius(d, q3):
    return -25 / np.tan(q3 / 10) - 35 - d / 2


def side_gap(d, q3, q4, s):
    """Smooth proximal clearance in mm for a fixed distal contact, angles in rad."""
    # Coordinates relative to the proximal arc centre, rotated by -q3.
    angles = np.arange(1, 6) * q4 / 5
    x = 25 / np.tan(q3 / 10) - 50 * np.sin(angles).sum()
    y = 25 + 50 * np.cos(angles).sum()
    x += (35.46 + d/2) * np.cos(q4) - s * np.sin(q4)
    y += (35.46 + d/2) * np.sin(q4) + s * np.cos(q4)
    return float(_radius(d, q3) - np.hypot(x, y))


def stop_side(d, q3_deg=-58., loaded_deg=-76.):
    """Positive root for q4=-pi, with the terminal slide coordinate held fixed."""
    q = np.deg2rad(q3_deg)
    a, delta = _radius(d, q), STOP_DIAMETER - d
    if delta < 0 or delta >= 2*a:
        return None
    s = -25 + np.sqrt(delta * (2*a - delta))
    mu = np.sqrt(delta / (2*a - delta))
    # Derivative at the contact. d/da of the gap is delta/a here.
    j3 = 2.5 / np.sin(q/10)**2 * delta / a
    eps = 1e-6
    j4 = (side_gap(d, q, -np.pi + eps, s) - side_gap(d, q, -np.pi, s)) / eps
    squeeze = -side_gap(d, np.deg2rad(loaded_deg), -np.pi, s)
    # For five equal commanded joints per segment the elastic energy for
    # total-angle displacement u is 0.5 * (kp / 5) * u^2. Project this onto
    # the normal, neglecting dynamic, frictional and differential joint loads.
    stiffness = g.MANIFEST['required_physics']['gains']['kp'] / 5
    compliance = (j3*j3 + j4*j4) / (1000 * stiffness)
    return dict(diameter_mm=d, q3_deg=q3_deg, loaded_deg=loaded_deg, terminal_s_mm=float(s),
                mu_min=float(mu), jacobian_mm_per_deg=np.deg2rad([j3, j4]).tolist(),
                commanded_squeeze_mm=squeeze, linear_compliance_mm_per_n=float(compliance),
                linear_force_proxy_n=float(squeeze/compliance))


def relative_centre(joints, xyz_m):
    """Cylinder centre in the frame at the end of node9, fixed body only."""
    q = np.asarray(joints)
    # Pinned model's wedge axis is at (315, 0, 510) mm. Its first hinge
    # advances 41 mm along X. The arm's ten measured angles need not agree.
    base = np.array([356. + 1000.*q[0], 0., 510.])
    theta = np.cumsum(q[2:12])
    roll = q[1]
    f = np.array([1., 0., 0.])
    n = np.array([0., -np.sin(roll), np.cos(roll)])
    across = np.array([0., np.cos(roll), np.sin(roll)])
    end = base + 50.*(f*np.cos(theta).sum() - n*np.sin(theta).sum())
    t = theta[-1]
    frame = np.stack([f*np.cos(t) - n*np.sin(t), across, n*np.cos(t) + f*np.sin(t)])
    return frame @ (1000.*np.asarray(xyz_m) - end)


def _summary(rows):
    actual = [r for r in rows if r['success'] is not None]
    failed = [r for r in actual if not r['success']]
    held = [r for r in actual if r['success']]
    return dict(requested=len(rows), replayed=len(actual), grasp=sum(r['grasp'] for r in actual),
                lift=sum(r['lift'] for r in actual), success=len(held),
                reasons=dict(Counter(r['reason'] for r in rows)),
                max_hold_slip_mm=outcomes._distribution(r['max_hold_slip_mm'] for r in actual
                                                       if r['best_hold_s'] > 0),
                held={k: outcomes._distribution(r.get(k) for r in held)
                      for k in ['duration_s', 'slip_mm', 'hold_interruptions', 'max_penetration_mm',
                                'final_tilt_deg', 'proximal_minus_distal_ticks']},
                held_centre_node9_end_mm=outcomes._distribution(
                    relative_centre(r['terminal_q'], r['final_xyz_m']) for r in held
                    if not r['free'] and 'terminal_q' in r),
                failed_points=[r['point'] for r in failed],
                failed_links=dict(Counter('/'.join(r.get('fault') or []) for r in failed if r.get('fault'))),
                failed_measurements={k: outcomes._distribution(r.get(k) for r in failed if r['lift'])
                                     for k in ['best_hold_s', 'max_hold_slip_mm', 'hold_interruptions']})


def _replay(index, report, *, strict):
    rows, sources, _ = outcomes._collect([(index, report)])
    for row in rows:
        if strict and row['success'] is not None:
            row['reason'] = strict_reason(row)
            row['success'] = row['reason'] == 'success'
        if 'distal_minus_proximal_ticks' in row:
            row['proximal_minus_distal_ticks'] = -row['distal_minus_proximal_ticks']
    by_method = {}
    for method in sorted({r['method'] for r in rows}):
        primary = [r for r in rows if r['method'] == method and r['rank'] == 0]
        if len(primary) != len({r['point'] for r in primary}):
            raise ValueError(f'{index.name} repeated point for {method}')
        by_method[method] = _summary(primary)
    return dict(source=sources[0], strict=strict, primary=by_method)


def _trace(root, name):
    index = root / 'in' / f'{name}.json'
    report = root / 'out' / index.name
    trace = report.with_suffix('.npz')
    spec = json.loads(index.read_bytes())
    result = json.loads(report.read_bytes())
    if (reuse.digest(index.with_suffix('.npz')) != spec['input_sha256']
            or spec['input_sha256'] != result['input_sha256'] or result['free']
            or spec['diameter_mm'] != result['diameter_mm']
            or result['urdf_sha256'] != g.MANIFEST['required_physics']['model_sha256']):
        raise ValueError('Trace profile changed')
    with np.load(trace, allow_pickle=False) as recording, np.load(index.with_suffix('.npz')) as batch:
        samples, commands = recording['samples'], recording['commands']
        if (not np.allclose(commands, batch['commands'][:, :commands.shape[1]], atol=1e-7, rtol=0)
                or len(samples) != len(result['rows'])
                or not np.array_equal(recording['last_ticks'], [r['tick'] for r in result['rows']])):
            raise ValueError('Trace time or commands changed')
    rows = []
    for r in spec['rows']:
        i = r['lane']
        actual = result['rows'][i]
        if actual['index'] != i or actual['xy_mm'] != r['xy_mm']:
            raise ValueError('Mismatched trace lane')
        v = samples[i, :actual['tick'] + 1]
        distal = actual['first_distal_tick']
        both = (v[:, 8] > 0) & (v[:, 9] > 0)
        changes = np.flatnonzero(np.diff(np.r_[0, both, 0]))
        longest = int(np.diff(changes)[::2].max(initial=0))
        shift = None if distal is None else ((v[distal, :2] - v[0, :2])*1000).tolist()
        rows.append(dict(method=r['method'], point=r['point'], lane=i, success=actual['success'],
                         first_proximal=actual['first_proximal_tick'], first_distal=distal,
                         world_xy_shift_at_distal_mm=shift, longest_both_ticks=longest,
                         total_both_ticks=int(both.sum())))
    return dict(diameter_mm=spec['diameter_mm'], input_sha256=spec['input_sha256'],
                report_sha256=reuse.digest(report), trace_sha256=reuse.digest(trace), rows=rows)


def audit(prior, root, batches, traces=()):
    kernel = g.load_kernel(prior / 'geometry/kernel.js')
    paths = reuse.d100()
    checks = {}
    for line in (prior/'checksums.sha256').read_text().splitlines():
        sha, name = line.split(None, 1)
        checks[name] = sha
    reference = {}
    for d in (90, 95, 100):
        index, report = (prior / folder / f'reuse-{d}.json' for folder in ('reuse', 'results'))
        for file in (index, report, index.with_suffix('.npz')):
            entry = 'workbench/evidence/generated/hug-diameter-20261215/' + str(file.relative_to(prior))
            if reuse.digest(file) != checks[entry]:
                raise ValueError(f'{file} changed since the previous experiment')
        reference[d] = _replay(index, report, strict=False)
    closure = []
    for d in (50, 55, 60, 65, 70, 75, 80, 82, 83, 83.42):
        side = stop_side(d)
        contact, = [r for r in g.forward([-58., -180.], d, kernel=kernel)
                    if r['feature'] == 'side' and r['root'] == 1]
        for key in ('terminal_s_mm', 'mu_min'):
            if not np.isclose(side[key], contact[key], atol=1e-8, rtol=0):
                raise ValueError(f'D{d} stop geometry does not match the solver')
        closure.append(side)
    return dict(scope='Unloaded side geometry and rank-zero replay outcomes. Force proxy only.',
                anchors_sha256=g.MANIFEST['files']['anchors.npz'],
                source_terminal_deg=(np.rad2deg(paths[:, -1, 2:])*5).tolist(),
                stop_diameter_mm=STOP_DIAMETER, positive_side=closure, reference=reference,
                traces={name: _trace(root, name) for name in traces},
                development={b: _replay(root/'in'/f'{b}.json', root/'out'/f'{b}.json', strict=True)
                             for b in batches})


def command_checks(prior):
    """Exercise XY inverse planning and quantify command changes at mode switches."""
    from .wide_core import Planner
    from .wide_small_rule import rule
    planner = Planner(prior)
    diameters = sorted([float(d) for d in range(50, 100)]
                       + [d+.5 for d in range(52, 100, 5)] + [STOP_DIAMETER])
    counts = Counter()
    for d in diameters:
        xy = [p['solutions'][0]['xy_mm'] for p in planner.lattice(d)]
        for _, valid in planner.invert(d, xy):
            counts['nominal'] += 1
            counts['supported'] += bool(valid)
            counts['multiple'] += len(valid) > 1
            for c, w in valid:
                planner.methods(d, c, w, 'tip_side')
                counts['commands_validated'] += 1

    eps = .0001
    jumps = []
    for d in (57.5, 62.5, STOP_DIAMETER):
        grids = [planner.lattice(t) for t in [d-eps, d+eps]]
        offsets, changes = [], []
        for lo, hi in zip(*grids, strict=True):
            p, q = lo['solutions'][0], hi['solutions'][0]
            offsets.append(np.linalg.norm(np.subtract(p['xy_mm'], q['xy_mm'])))
            w = lo['weights']
            a, _ = planner.src.commands(w)
            left = rule(d-eps, a, planner.kernel, w, lo['q_deg'], p)[1]
            right = rule(d+eps, a, planner.kernel, w, hi['q_deg'], q)[1]
            changes.append(np.max(np.abs(left-right), axis=0)
                           * [1000., 180./np.pi, 900./np.pi, 900./np.pi])
        jumps.append(dict(diameter_mm=d, epsilon_mm=eps,
                          centre_delta_mm=outcomes._distribution(offsets),
                          max_command_delta_mm_deg=outcomes._distribution(changes)))
    return dict(scope='Command admissibility, no physics verdict', diameters=diameters,
                counts=dict(counts), matched_weights=jumps)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('prior', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', action='append', default=[])
    parser.add_argument('--trace', action='append', default=[])
    parser.add_argument('--check-rule', action='store_true')
    args = parser.parse_args()
    data = audit(args.prior, args.root, args.batch, args.trace)
    if args.check_rule:
        data['command_checks'] = command_checks(args.prior)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
