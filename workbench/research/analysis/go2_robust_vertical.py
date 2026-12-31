"""Replay W floor transfers using archived measurements, never a simulator."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_home_phase import feet_of
from ..experiments.go2_repair_home_receive import ReceiptTrajectory
from ..experiments.go2_robust_vertical import FloorTrajectory, JOINT
from ..experiments.go2_robust_vertical_trials import registered
from .go2_compound_audit import measured_stop
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_acceptance_trials import home_score, stand_window
from .go2_robust_straight import analyze, compare_signature, first
from .go2_robust_straight_probes import check_pair


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def _reconstruct(z, n, bank, ref, bounds, floor):
    from elesim_sim.robot.go2.home_gait.straight_stand import BrakeLead, StandTrajectory

    rows = z['rows'][n:]
    t = round(100*float(bank['lead_begin']))
    signature = np.r_[rows[t, 20:32], .08*rows[t, 32:44]]
    chosen = compare_signature(bank['signatures'], signature, z['r_distances'])['selected']
    coeff = bank['coeff'][chosen:chosen+1]
    lead = BrakeLead(bank['lead_records'][chosen:chosen+1], coeff[:, :3],
                     float(bank['lead_begin']))
    native = StandTrajectory(coeff[:, 3:-2], ref, float(bank['start']), float(bank['direction']),
                             bank['feedback'][chosen:chosen+1], float(bank['blend']),
                             float(bank['hold_age']), coeff[:, -2:])
    require(native.blend_s == .11 and native.start == .20 and bank['settle'],
            'unregistered Stand layout')
    h = np.array([float(z['r_heading'])])
    axis = np.column_stack((np.cos(h), np.sin(h)))
    native.endpoint = rows[0, 1:3]+.48*(rows[0, 14:16]@axis[0])*axis
    owner = FloorTrajectory(native, bounds) if floor else ReceiptTrajectory(native, 40.)
    return owner, lead, h


def support_clock(rows):
    """Count incoming support, even if it arrives after a premature release."""
    load = rows[:, 10:14]
    front = int(np.argmax(load[0, :2] <= 1.))
    rear = 3-front
    old = [1-front, 2+front]
    require(np.all(load[0, [front, rear]] <= 1.) and np.all(load[0, old] >= 10.),
            'unobserved incoming diagonal')
    supported = np.all(load[:, [front, rear]] >= 10., axis=1)
    approved = np.maximum.accumulate(supported & np.r_[False, supported[:-1]]
                                     & (np.arange(len(rows)) >= 21))
    return front, rear, old, approved


def contact_report(rows):
    """Rows start at +20 and include the final observed physical state."""
    front, rear, old, approved = support_clock(rows)
    hit = first(approved)
    loss = first(np.any(rows[:, 10:14][:, old] <= 1., axis=1))
    landed = first(rows[:, 10+rear] > 1.)
    return dict(front=front, rear=rear,
                simultaneous_tick=None if hit is None else hit+20,
                actual_first_loss=None if loss is None else loss+20,
                measured_overlap=bool(hit is not None and (loss is None or loss > hit)),
                rear_contact_tick=None if landed is None else landed+20,
                rear_contact_N=None if landed is None else float(rows[landed, 10+rear]),
                rear_peak_z_mm=float(rows[:43, 46+3*rear].max()*1000),
                max_body_vz_m_s=float(rows[:43, 16].max()))


def relative_score(info, trace, n):
    """Directional acceptance reports absolute ticks. Probe clocks start at release."""
    tick = trace['first_slip_tick']
    if 'first_slip_tick' in info:
        require(info['first_slip_tick'] == (None if tick is None else n+tick),
                'different first slip observation')
    return dict(info, first_slip_tick=tick)


def inspect_gate(records, rows, bounds):
    """Independent load clock and body-to-world projection of the chosen change."""
    ticks, legs, axes = (records['r_vertical_'+s] for s in ('tick', 'leg', 'axis'))
    require(len(ticks) == len(rows) and all(np.isfinite(x).all() for x in (ticks, legs, axes)),
            'incomplete floor trace')
    front, rear, old, approved = support_clock(rows)
    np.testing.assert_array_equal(ticks[:, 1:3], np.tile([front, rear], (len(rows), 1)))
    load = rows[:, 10:14]
    feet = rows[:, 44:56].reshape(-1, 4, 3)
    np.testing.assert_array_equal(legs[:, :, 0], load)
    np.testing.assert_array_equal(legs[:, :, 1], feet[:, :, 2])
    floor = feet[0, old, 2].mean()
    np.testing.assert_allclose(ticks[:, 3], floor)
    np.testing.assert_array_equal(ticks[:, 8], approved)
    require(not ticks[~approved, 9:].any(), 'released on missing or single-tick support')
    waiting = ~approved & (np.arange(len(rows)) > 0)
    require(np.all(legs[waiting][:, old, 3] <= floor+1.e-9), 'issued early lift')
    np.testing.assert_array_equal(axes[0, 0], axes[0, 2])
    peak = np.argmax(ticks[:, 4])
    require(np.all(np.diff(ticks[peak:, 4]) <= 1.e-9) and
            np.all(np.diff(ticks[:peak+1, 4]) >= -1.e-9), 'second commanded apex')
    rotations = Rotation.from_euler('xyz', rows[:, 4:7], degrees=True).as_matrix()
    lo, hi = bounds[:, JOINT]
    zero_reach = 0
    retained_outside = 0
    for rec, rot, axis in zip(legs, rotations, axes, strict=True):
        nominal, base, goal = axis
        # A failed vertical projection returns all three PD-limited targets.
        # They may differ from the pre-limit nominal even for zero motion.
        require(np.all((rec[:, 5] >= 0.) & (rec[:, 5] <= 1.)), 'invalid reach fraction')
        blocked = rec[:, 5] == 0.
        preserved = np.tile(blocked, 3)
        np.testing.assert_array_equal(goal[preserved], base[preserved])
        zero_reach += int(blocked.sum())
        retained_outside += int(np.sum(preserved & ((base < lo) | (base > hi))))
        changed = (goal != nominal).reshape(3, 4).any(0) & ~blocked
        mask = np.tile(changed, 3)
        require(np.all(goal[mask] >= lo[mask]) and np.all(goal[mask] <= hi[mask]),
                'issued extra motion beyond joint authority')
        move = (feet_of(goal)-feet_of(base)) @ rot.T
        np.testing.assert_allclose(move[changed, :2], 0., atol=1.e-9)
        np.testing.assert_allclose(move[changed, 2], ((rec[:, 3]-rec[:, 2])*rec[:, 5])[changed],
                                   atol=1.e-9)
    hit = first(approved)
    return dict(floor_mm=1000*floor, peak_z_ref_mm=1000*ticks[peak, 4],
                first_release=None if hit is None else hit+20,
                zero_reach_legs=zero_reach, zero_reach_inherited_outside=retained_outside,
                ik_limited_ticks=int(np.sum((legs[:, :, 5] < 1.).any(1))))


def servo_geometry(records, rows, targets, rear):
    """A PD-equivalent joint goal is not a post-step measurement."""
    base = records['r_vertical_axis'][:, 1]
    legs = records['r_vertical_leg']
    result = dict(peak_goal_change_rad=float(abs(targets-base).max()))
    for k in (38, 41, 46, 50):
        i = k-20
        if i < len(targets):
            up = Rotation.from_euler('xyz', rows[i, 4:7], degrees=True).as_matrix()[2]
            motor = rows[i, 3]+feet_of(targets[i])[rear]@up
            result[f'rear_height_{k}_mm'] = dict(zip(
                ('measured', 'base', 'requested', 'reachable', 'motor'),
                (np.r_[legs[i, rear, 1:5], motor]*1000).tolist(), strict=True))
    return result


def outside_limits(records, rows, sent, bounds):
    """Count inherited targets separately. Never excuse a new out-of-range write."""
    lo, hi = bounds[:, JOINT]
    base = records['r_vertical_axis'][:, 1]
    outside = (sent < lo) | (sent > hi)
    old = (base < lo) | (base > hi)
    inherited = outside & (sent == base)
    require(np.array_equal(outside, inherited), 'new out-of-range motor write')
    q = rows[:, 20:32]
    return dict(base_outside_axes=int(old.sum()), sent_outside_axes=int(outside.sum()),
                inherited_outside_axes=int(inherited.sum()),
                measured_outside_axes=int(np.sum((q < lo) | (q > hi))))


def replay(z, n, bank, ref, bounds, *, floor, dry):
    owner, lead, heading = _reconstruct(z, n, bank, ref, bounds, floor)
    obs = z['rows'][n:]
    require(np.all(z['source'][:, 0] == 3) and np.all(z['write'][:, 0] == 1),
            'missing sole Home writer')
    sent = z['write'][n+20:, 7:][:, JOINT]
    require(len(sent) == len(obs)-21 and len(sent) > 0, 'missing position commands')
    np.testing.assert_array_equal(z['write'][n:, 1], np.arange(len(obs)-1) >= 20)
    simulated = []
    for k, r in enumerate(obs[20:-1], start=20):
        age = np.array([k*.01])
        q, dq = r[None, 20:32].astype(np.float32), r[None, 32:44].astype(np.float32)
        demand = lead.effort(age, q, dq, np.zeros((1, 12)))
        quat = Rotation.from_euler('xyz', r[4:7], degrees=True).as_quat()
        body = np.r_[r[1:4], quat[[3, 0, 1, 2]], r[14:17]][None]
        goal, _, _ = owner.goals(age, q, dq, demand, r[44:56].reshape(1, 4, 3),
                                 r[None, 10:14], body, heading, obs[None, k-1, 10:14])
        effort = ref['kp']*(goal-q)-ref['kd']*dq
        tau = np.clip(effort, np.clip(23.5*(-1-dq/30), -23.5, 0),
                      np.clip(23.5*(1-dq/30), 0, 23.5))
        simulated.append((q+(tau+ref['kd']*dq)/ref['kp'])[0])
    difference = np.max(abs(np.asarray(simulated)-sent), axis=1)
    result = contact_report(obs[20:])
    if floor:
        records = owner.control.export()
        result.update(inspect_gate(records, obs[20:-1], bounds))
        result.update(servo_geometry(records, obs[20:-1], np.array(simulated), result['rear']))
        if not dry:
            require(z['r_landing'].size == 0, 'two rear descents')
            result.update(outside_limits(z, obs[20:], sent, bounds))
            for field, value in records.items():
                if value.dtype.kind in 'US':
                    np.testing.assert_array_equal(z[field], value)
                else:
                    np.testing.assert_allclose(z[field], value, atol=3.e-6, rtol=0.)
        else:
            changed = first(difference > 1.e-5)
            result['first_would_change'] = None if changed is None else changed+20
            return result
    else:
        np.testing.assert_allclose(z['r_landing'], owner.history, atol=3.e-6, rtol=0.)
        require(not any(s.startswith('r_vertical_') for s in z), 'enabled floor in baseline')
    require(difference.max() < 3.e-6, 'motor replay mismatch '+str(difference.max()))
    return dict(result, max_motor_error_rad=float(difference.max()))


def audit(folder, prior, *, dry):
    plan = folder/'plans'/(folder.name+'.json')
    cases = registered(prior)
    require(read(plan) == cases, 'changed W registration')
    src = Path(__file__).resolve().parents[3]/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait'
    ref = _load(src/'loaded_stand.npz')
    bank = _load(src/'forward_80_stand_return.npz')
    bounds = _load(src/'forward_80_regulated_params.npz')['final_joint_limits']
    hashed = {path: sig for sig, path in map(str.split, (prior/'logs/oldBoth.outputs').read_text().splitlines())}
    output = []
    for c in cases:
        n = c['n']
        name = c['name']
        _, role, base = name.split('-', 2)
        original = prior/'results'/(base+'.npz')
        require(fingerprint(original) == hashed['results/'+original.name], 'changed RFixed recording')
        path = original if dry else folder/'results'/(name+'.npz')
        z = _load(path)
        source = json.loads(str(z['case']))
        if dry:
            require(dict(source, name=name, r_robust_vertical=role) == c, 'wrong W reference')
        else:
            require(source == c and str(z['plan_hash']) == fingerprint(plan), 'unregistered result')
        result = dict(name=name, sha256=fingerprint(path), dry=dry)
        result.update(replay(z, n, bank, ref, bounds, floor=role == 'floor', dry=dry))
        if not dry:
            result.update(check_pair(z, _load(original), n, role == 'floor'))
            if role == 'floor':
                require(result['first_write'] == 21, 'unexpected first changed motor target')
            info, failures = home_score(path, c, n)
            trace, _ = analyze(z, bank, ref)
            result.update(trace)
            result.update(relative_score(info, trace, n))
            if info['completed']:
                ready = measured_stop(z['rows'], ref)
                np.testing.assert_array_equal(ready, z['rows'][:, 9])
                hold, extra = stand_window(ready[n+1:], n)
                result.update(hold)
                failures.extend(extra)
            result.update(passed=bool(info['completed'] and not failures), violations=sorted(failures))
        output.append(result)
    return output


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('--dry', action='store_true')
    args = parser.parse_args()
    result = audit(args.folder, args.prior, dry=args.dry)
    path = args.folder/'checks'/('static.json' if args.dry else 'assessment.json')
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, indent=2, default=lambda x: x.item(), allow_nan=False)+'\n')
    for row in result:
        print(row['name'], row.get('max_motor_error_rad'), row.get('first_would_change'),
              row.get('simultaneous_tick'), row.get('ik_limited_ticks'), row.get('passed'))
