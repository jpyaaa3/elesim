"""Isolated braking interventions on six previously exposed forward starts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .go2_robust_straight_predictive_trials import PARENT, immutable, predictive
from .go2_robust_straight_trials import PROBES
from .go2_robust_straight import JOINT


def rebound(old):
    # Retain both lost-support cases and both forward witnesses from jg10.
    # Add the early slip regression and the original transfer witness.
    rows = [c for c in predictive(old) if c['key'] == 'W']
    for index in (9, 0):
        source, = [c for c in old if c['name'] == f'full-R-RFixed-W-{index:03}']
        if (source['r_research_arm'] or source['r_research_samples'] or not source['boot']
                or not source['repair_home'] or not source['r_home'] or source['n'] % 2
                or source['r_receive_mm'] != 40.):
            raise ValueError('mismatched forward witness')
        for role, gain in PROBES:
            rows.append(dict(source, name='predictive-'+role+'-'+source['name'],
                             r_robust_predictive=gain))
    for row in rows:
        row['name'] = row['name'].replace('predictive-', 'rebound-', 1)
        gain = row['r_robust_predictive']
        if gain:
            row['r_robust_predictive'] = dict(mode='rebound', gain=gain)
    return rows


def _variant(old, mode):
    rows = rebound(old)
    for c in rows:
        c['name'] = c['name'].replace('rebound-', mode+'-', 1)
        if c['r_robust_predictive']:
            c['r_robust_predictive']['mode'] = mode
    return rows


def shear(old):
    return _variant(old, 'shear')


def preload(old):
    return _variant(old, 'preload')


MODES = {'rebound': rebound, 'shear': shear, 'preload': preload}


def _registered(source, mode='rebound'):
    lock = json.loads((source/'sealed/freeze.json').read_bytes())
    raw = (source/'sealed/oldR.json').read_bytes()
    if lock['id'] != PARENT or sha256(raw).hexdigest() != lock['files']['sealed/oldR.json']:
        raise ValueError('original RFixed registration changed')
    return MODES[mode](json.loads(raw))


def register(source, dest, mode='rebound'):
    cases = _registered(source, mode)
    dest.mkdir(exist_ok=True, parents=True)
    path = dest/(mode+'Dev.json')
    return path, immutable(path, cases, create=True)


def check_authority(z, n, bounds, mode='rebound'):
    """Recompute absolute motor limits, independent of logged directional margins."""
    axes = z['r_pred_axis']
    delta = axes[:, 8]
    active = delta != 0.
    if not active.any():
        return
    rows = z['rows'][n:-1]
    position = {'rebound': 1., 'shear': 0., 'preload': 0.}[mode]
    sent = z['write'][n:, 7:][:, JOINT]
    loads = rows[:, 10:14]
    invalid = loads <= 5.
    if mode == 'preload':
        invalid &= loads > 1.
        support = loads > 1.
        used = active.any(axis=1)
        if (np.any(active[:, 8:]) or np.any(active[:, :4] & ~support) or invalid[used].any()
                or np.any((support[used].sum(axis=1) != 2)
                          | (support[used, 0] != support[used, 3]))):
            raise ValueError('unsupported preload assignment')
        if abs(delta).max() > .00995+1.e-12 or np.any(abs(np.diff(delta, axis=0)) > .010):
            raise ValueError('preload cannot withdraw at the next write')
        gain = json.loads(str(z['case']))['r_robust_predictive']['gain']
        swing = sent[:, 4:8] - axes[:, 0, 4:8]
        if np.any((gain*swing*rows[:, 36:40] > 0.) & ~support):
            raise ValueError('positive swing damping work')
    if (not np.all(z['write'][n:, 1][active.any(1)] == position)
            or np.any(active & np.tile(invalid, 3))):
        raise ValueError('unexpected mode or unloaded motor')
    q, dq = rows[:, 20:32], rows[:, 32:44]
    kp, kd = axes[:, 1], axes[:, 2]
    targets = sent if position else q + (sent + kd*dq)/kp
    effort = kp*(targets-q)-kd*dq if position else sent
    low, high = np.clip(23.5*(-1.-dq/30.), -23.5, 0.), np.clip(23.5*(1.-dq/30.), 0., 23.5)
    lower, upper = bounds[:, JOINT]
    if np.any(active & ((targets < lower) | (targets > upper)
                        | (effort < low-2.e-5) | (effort > high+2.e-5))):
        raise ValueError('signed correction outside joint or torque limits')


def transfer(z):
    """Exact 100 Hz contact impulses along the release heading.

    Tick labels are solved samples, so +12 includes the +11 motor write.
    The fixed windows are descriptive only and never drive the controller.
    """
    from ..analysis.go2_robust_straight_pressure import measure
    rows, pressure, feet, slip, ratio = measure(z)
    h = float(z['r_heading'])
    axis = np.array([np.cos(h), np.sin(h)])
    fx = pressure[:, :, :2] @ axis
    out = dict(name=json.loads(str(z['case']))['name'])
    for lo, hi in ((1, 11), (12, 13), (14, 29), (30, 41)):
        if len(pressure) < hi:
            continue
        for i, leg in enumerate(('FL', 'FR', 'RL', 'RR')):
            out[f'{leg}_{lo}_{hi}_Ns'] = .01 * fx[lo-1:hi, i].sum()
    for t in (8, 9, 10, 11, 12, 13, 19, 24, 29, 38, 41):
        if t >= len(rows):
            break
        for i, leg in ((2, 'RL'), (3, 'RR')):
            out[f'{leg}_{t}_mm'] = slip[t, i]
            out[f'{leg}_{t}_step_mm'] = 1000.*np.linalg.norm(feet[t, i, :2]-feet[t-1, i, :2])
            out[f'{leg}_{t}_ratio'] = ratio[t-1, i] if rows[t, 10+i] > 5. else None
            for component, value in zip('xyz', pressure[t-1, i]):
                out[f'{leg}_{t}_{component}_N'] = value
    return out


def early_contact(z):
    """Keep fixed windows and event-aligned impact measurements separate."""
    from ..analysis.go2_robust_straight_pressure import measure
    rows, pressure, feet, slip, _ = measure(z)
    c = json.loads(str(z['case']))
    axis = np.array([np.cos(float(z['r_heading'])), np.sin(float(z['r_heading']))])
    fx = pressure[:, :, :2] @ axis
    load = rows[:, 10:14]
    ticks = min(20, len(pressure))
    airborne = load[:ticks] <= 1.
    # Actual signed effort times measured joint velocity. These angles and
    # velocities are the sample at the write, before the next physics tick.
    added = z['r_pred_axis'][:ticks, 9, 4:8]
    power = added*rows[:ticks, 36:40]*airborne
    out = dict(name=c['name'], observed_ticks=ticks,
               swing_work_J=.01*power.sum(),
               swing_positive_J=.01*np.maximum(0., power).sum(),
               peak_early_mm=slip[:ticks+1].max())
    if ticks >= 11:
        out['FR_RL_5_11_Ns'] = .01*fx[4:11, 1:3].sum()
    for i, leg in ((0, 'FL'), (3, 'RR')):
        clear = np.flatnonzero(airborne[:, i] &
                               (feet[:ticks, i, 2] > feet[:ticks, :, 2].min(axis=1)+.010))
        if not clear.size:
            continue
        hit = np.flatnonzero(load[clear[0]+1:ticks+1, i] > 5.)
        if not hit.size:
            continue
        k = int(clear[0]+1+hit[0])
        out[leg+'_landing'] = k
        out[leg+'_landing_x_N'] = fx[k-1, i]
        out[leg+'_landing_z_N'] = pressure[k-1, i, 2]
        if k >= 2:
            previous = 100.*(feet[k-1, i] - feet[k-2, i])
            out[leg+'_approach_mps'] = previous[:2] @ axis
            out[leg+'_vertical_mps'] = previous[2]
    return out


def audit(root, out, evidence, mode='rebound'):
    from ..analysis import go2_robust_straight_probes as probes
    from ..analysis.go2_robust_straight_pressure import impulse_pair

    reader = probes.Records(evidence)
    plan = reader.mark(root/'plans'/(root.name+'.json'))
    cases = _registered(reader.r, mode)
    checksum = immutable(plan, cases, create=False)
    bounds = reader.data(root/'src/home_gait/forward_80_regulated_params.npz')['final_joint_limits']
    runs, responses, transfers, early = [], [], [], []
    for c in cases:
        n, name = c['n'], c['name']
        gain = c['r_robust_predictive']
        source = name.split('-', 2)[2]
        path = root/'results'/(name+'.npz')
        z = reader.data(path)
        probes.require(json.loads(str(z['case'])) == c and str(z['plan_hash']) == checksum,
                       'input identity')
        control = (reader.data(root/'results'/(mode+'-zero-'+source+'.npz'))
                   if gain else reader.results(source))
        pair = probes.check_pair(z, control, n, gain)
        log, _ = probes.tangent_motor(z, c, reader.ref, bounds)
        check_authority(z, n, bounds, mode)
        if mode in ('shear', 'preload'):
            transfers.append(transfer(z))
        if mode == 'preload':
            early.append(early_contact(z))
        probes.require(pair['first_write'] == log['first_effective'], 'write mismatch')
        if gain:
            responses.append(impulse_pair(control, z))
        record, _ = probes.analyze(z, reader.bank['W'], reader.ref)
        score, faults = probes.home_score(path, c, n)
        ready = probes.measured_stop(z['rows'], reader.ref)
        np.testing.assert_array_equal(ready, z['rows'][:, 9])
        if score['completed']:
            hold, extra = probes.stand_window(ready[n+1:], n)
            record.update(hold)
            faults.extend(extra)
        for key in ('completed', 'primary_pass', 'walk_mirror_pass', 'first_breach_tick',
                    'first_breach', 'distance_pass', 'stop_error_m', 'stand_s', 'cycle_net_deg',
                    'cycle_mean_deg', 'brake_knee_m', 'hold_yaw_deg', 'path_m'):
            record[key] = score.get(key)
        record.update(gain=gain and gain['gain'], **pair, **log, passed=bool(not faults
                      and score['completed'] and log['contact_vector_valid']),
                      faults=' '.join(f'{k}:{reason}' for k, reason in sorted(faults)))
        runs.append(record)
    out.mkdir(exist_ok=True, parents=True)
    probes.save(out, 'runs.csv', runs)
    probes.save(out, 'first_response.csv', responses)
    if transfers:
        probes.save(out, 'transfer.csv', transfers)
    if early:
        probes.save(out, 'early.csv', early)
    probes.save(out, 'inputs.csv', [dict(path=str(p), sha256=sha256(p.read_bytes()).hexdigest())
                                    for p in sorted(reader.used)])
    return runs


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--source', type=Path)
    group.add_argument('--audit', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=tuple(MODES), default='rebound')
    parser.add_argument('--evidence', type=Path, default=Path('workbench/evidence'))
    args = parser.parse_args()
    if args.source:
        print(*register(args.source, args.out, args.mode))
    else:
        results = audit(args.audit, args.out, args.evidence, args.mode)
        print('passed', sum(r['passed'] for r in results), '/', len(results))
        raise SystemExit(0 if all(r['passed'] for r in results if r['gain'] == 1) else 1)
