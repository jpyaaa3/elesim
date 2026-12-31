"""Replay incoming W front placement and compare commanded vs attained reach."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_robust_front_lead import FrontTrajectory, LEAD
from ..experiments.go2_robust_front_lead_trials import trials
from ..experiments.go2_robust_vertical import JOINT
from . import go2_robust_foothold as f
from . import go2_robust_vertical as v
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_straight import first


def feet_world(obs, targets, i):
    r = Rotation.from_euler('xyz', obs[:, 4:7], degrees=True).as_matrix()
    local = np.stack([f.feet_of(q)[i] for q in targets])
    return obs[:, 1:4]+np.einsum('tij,tj->ti', r, local)


def reach_report(obs, trace, base, sent, native, bounds, h, role):
    t = trace['r_front']
    i, _, _, approved = v.support_clock(obs)
    axis = np.array([np.cos(h), np.sin(h)])
    require(t.shape == (len(obs), 21) and np.isfinite(t).all(), 'incomplete frontal trace')
    np.testing.assert_array_equal(t[:, 1], i)
    np.testing.assert_allclose(t[:, 0], .01*np.arange(20, 20+len(t)))
    feet = obs[:, 44+3*i:47+3*i]
    planted = np.maximum.accumulate(obs[:, 10+i] > 1.)
    np.testing.assert_array_equal(t[:, 2], planted)
    rot = Rotation.from_euler('xyz', obs[:, 4:7], degrees=True).as_matrix()
    hip = obs[:, 1:4]+rot@np.array([.1934, .0465*(-1)**i, 0.])
    np.testing.assert_allclose(t[:, 12:15], hip, atol=1.e-9)
    lo, hi = bounds[:, JOINT]
    calf = hi[8+i]+np.arctan2(.002, .213)
    radius = np.sqrt(.0955**2+.213**2+(.213**2+.002**2)
                     +2*.213*np.hypot(.213, .002)*np.cos(calf))
    np.testing.assert_allclose(t[:, 15], radius-1.e-6)
    anchor = feet[0, :2]+axis*((hip[0, :2]-feet[0, :2])@axis+LEAD[role]*(obs[0, 14:16]@axis))
    np.testing.assert_allclose(t[~planted, 3:5], np.tile(anchor, ((~planted).sum(), 1)))
    contact = first(planted)
    if contact is not None:
        np.testing.assert_allclose(t[planted, 3:5], np.tile(feet[contact, :2], (planted.sum(), 1)))
        np.testing.assert_allclose(t[planted, 5:7], t[planted, 3:5])
    u = np.clip((np.cumsum(approved)-1)/12., 0., 1.)
    np.testing.assert_allclose(t[:, 19], u*u*(3.-2.*u), atol=1.e-10)
    live = (np.arange(len(t)) > 0) & (u < 1.)
    locked = live & planted
    np.testing.assert_allclose(t[locked, 16:18], t[locked, 5:7]+t[locked, 7:9])
    require(np.all(np.linalg.norm(t[live, 16:19]-hip[live], axis=1) <= radius),
            'front target beyond extension')
    raw = trace['r_front_goal']
    unchanged = np.ones_like(raw, bool)
    unchanged[live, i::4] = False
    np.testing.assert_array_equal(raw[unchanged], base[unchanged])
    require(np.all(((raw >= lo) & (raw <= hi))[~unchanged]), 'front target outside limits')
    np.testing.assert_allclose(sent[unchanged], native[unchanged], atol=3.e-6, rtol=0.)
    original, actual = feet_world(obs, native, i), feet_world(obs, sent, i)
    np.testing.assert_allclose(t[:, 9:12], original, atol=1.e-7)
    dx = (actual[:, :2]-original[:, :2])@axis
    before = None if contact is None or contact == 0 else contact-1
    return dict(first_contact=None if contact is None else contact+20,
                requested_lead_mm=None if before is None else 1000*(anchor-feet[contact, :2])@axis,
                before_contact_motor_dx_mm=None if before is None else 1000*dx[before],
                first_goal_change=20+first((abs(sent-native) > 1.e-7).any(1)),
                height_limited_ticks=int((live & (t[:, 18] > t[:, 11]+1.e-8)).sum()),
                projected_air_ticks=int((live & ~planted & (np.linalg.norm(
                    t[:, 16:18]-(t[:, 9:11]+t[:, 20:21]*(t[:, 5:7]+t[:, 7:9]-t[:, 9:11])),
                    axis=1) > 1.e-7)).sum()),
                max_motor_dx_mm=1000*float(abs(dx).max()),
                max_motor_delta_rad=float(abs(sent-native).max()),
                peak_delta_step_rad=float(abs(np.diff(sent-native, axis=0)).max()),
                peak_sent_step_rad=float(abs(np.diff(sent, axis=0)).max()))


def replay(z, n, bank, ref, bounds, role, dry):
    owner, lead, heading = v._reconstruct(z, n, bank, ref, bounds, True)
    owner.control.recheck_support = True
    guard = f.FootTrajectory(owner)
    trajectory = FrontTrajectory(guard, role)
    rows = z['rows'][n:]
    obs = rows[20:-1]
    for k, r in enumerate(obs, start=20):
        age = np.array([k*.01])
        q, dq = r[None, 20:32].astype(np.float32), r[None, 32:44].astype(np.float32)
        demand = lead.effort(age, q, dq, np.zeros((1, 12)))
        quat = Rotation.from_euler('xyz', r[4:7], degrees=True).as_quat()
        body = np.r_[r[1:4], quat[[3, 0, 1, 2]], r[14:17]][None]
        trajectory.goals(age, q, dq, demand, r[44:56].reshape(1, 4, 3),
                         r[None, 10:14], body, heading, rows[None, k-1, 10:14])
    floor, base, trace = owner.control.export(), guard.control.export(), trajectory.lead.export()
    data = v.contact_report(rows[20:])
    data.update(v.inspect_gate(floor, obs, bounds))
    data.update(f.geometry(base, floor, obs, bounds))
    data.update(f.check_return(obs, floor))
    sent = z['write'][n+20:, 7:][:, JOINT]
    require(len(sent) == len(obs) and np.all(z['write'][:, 0] == 1) and not z['r_landing'].size
            and np.all(z['source'][:, 0] == 3), 'missing single Home writer')
    q, dq = obs[:, 20:32].astype(np.float32), obs[:, 32:44].astype(np.float32)
    lo = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
    hi = np.clip(23.5*(1.-dq/30.), 0., 23.5)

    def motor(goals):
        demand = ref['kp']*(goals-q)-ref['kd']*dq
        return q+(np.clip(demand, lo, hi)+ref['kd']*dq)/ref['kp']

    raw, goal = motor(base['r_foothold_goal']), motor(trace['r_front_goal'])
    if dry:
        np.testing.assert_allclose(raw, sent, atol=3.e-6, rtol=0.)
        resulting = goal
    else:
        for key, value in {**floor, **base, **trace}.items():
            if value.dtype.kind in 'US':
                np.testing.assert_array_equal(z[key], value)
            else:
                np.testing.assert_allclose(z[key], value, atol=3.e-6, rtol=0.)
        np.testing.assert_allclose(goal, sent, atol=3.e-6, rtol=0.)
        data['max_motor_error_rad'] = float(abs(sent-goal).max())
        resulting = sent
    data.update(v.outside_limits(floor if dry else z, obs if dry else rows[20:], resulting, bounds))
    # Compute the first intended change on identical replay arithmetic. The
    # measured first write is checked separately against the paired control.
    if not dry:
        data['rear_height_limited_ticks'] = data['height_limited_ticks']
    data.update(reach_report(obs, trace, base['r_foothold_goal'], resulting, raw, bounds,
                             heading[0], role))
    if not dry:
        data['first_goal_change'] = 20+first((goal != raw).any(1))
        data['front_height_limited_ticks'] = data['height_limited_ticks']
    require(data['first_goal_change'] == 21, 'unexpected first lead command')
    return data


def physical(z, n):
    """Use actual loads and measured positions only on closed-loop runs."""
    rows = z['rows'][n:]
    front = v.support_clock(rows[20:])[0]
    h = float(z['r_heading'])
    axis = np.array([np.cos(h), np.sin(h)])
    foot = rows[:, 44+3*front:46+3*front]
    load = rows[:, 10+front]
    hit = first(load[20:] > 1.)
    lever = (foot-rows[:, 1:3])@axis
    late = rows[65:69, 10:12]
    both = rows[65:69, 44:50].reshape(-1, 2, 3)[:, :, :2]
    lever_late = (both-rows[65:69, None, 1:3])@axis
    return dict(contact_position_mm=None if hit is None else 1000*(foot[20+hit]-rows[0, 1:3])@axis,
                contact_lever_mm=None if hit is None else 1000*lever[20+hit],
                front_pitch_vertical_Nms=None if len(rows) <= 53 else
                -.01*float(load[41:54]@lever[41:54]),
                late_lever_mm=None if len(rows) <= 68 or not late.sum() else
                1000*float((lever_late*late).sum()/late.sum()),
                pitch_rate_53=None if len(rows) <= 53 else rows[53, 18],
                pitch_deg_62=None if len(rows) <= 62 else rows[62, 5],
                pitch_deg_68=None if len(rows) <= 68 else rows[68, 5],
                roll_deg_68=None if len(rows) <= 68 else rows[68, 4])


def audit(folder, prior, previous, *, dry):
    inputs = f.registered(prior, compact=True)
    controls = previous/'plans'/(previous.name+'.json')
    require(read(controls) == f.recheck_pairs(inputs), 'changed guard inputs')
    cases = trials(inputs)
    if folder is not None:
        plan = folder/'plans'/(folder.name+'.json')
        require(read(plan) == cases, 'changed front lead registration')
    else:
        require(dry, 'missing registered physical trial')
    src = Path(__file__).resolve().parents[3]/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait'
    ref = v._load(src/'loaded_stand.npz')
    bank = v._load(src/'forward_80_stand_return.npz')
    bounds = v._load(src/'forward_80_regulated_params.npz')['final_joint_limits']
    matched = f.outputs(previous, previous.name)
    measured = None if dry else f.outputs(folder, folder.name)
    output = []
    for c in cases:
        name, n = c['name'], c['n']
        _, role, base = name.split('-', 2)
        control = 'foothold-guard-'+base
        baseline = f.recording(previous, matched, control)
        require(json.loads(str(baseline['case'])) == dict(c, name=control, r_robust_foothold='guard')
                and str(baseline['plan_hash']) == fingerprint(controls), 'different reference')
        data = dict(name=name, dry=dry, guard_sha256=matched['results/'+control+'.npz'])
        z = baseline
        if not dry:
            path = folder/'results'/(name+'.npz')
            z = f.recording(folder, measured, name)
            require(json.loads(str(z['case'])) == c and str(z['plan_hash']) == fingerprint(plan),
                    'changed front lead trial')
            data['sha256'] = fingerprint(path)
            data.update(f.prefix(z, baseline, n, role != 'guard'))
            data.update(physical(z, n))
            if role != 'guard':
                front = v.support_clock(z['rows'][n+20:])[0]
                offset = (z['write'][n+21, 7:]-baseline['write'][n+21, 7:])[JOINT]
                require(not np.delete(offset.reshape(3, 4), front, axis=1).any(),
                        'unrelated leg changed at first command')
                foot = slice(44+3*front, 47+3*front)
                data.update(first_delta_rad=offset.tolist(),
                            first_response_mm=(1000*(z['rows'][n+22, foot]
                                                     -baseline['rows'][n+22, foot])).tolist())
                if data['contact_position_mm'] is not None:
                    data['measured_advance_mm'] = (data['contact_position_mm']
                                                   -physical(baseline, n)['contact_position_mm'])
        if role == 'guard':
            data.update(f.replay(z, n, bank, ref, bounds, guard=True, dry=False))
        else:
            data.update(replay(z, n, bank, ref, bounds, role, dry))
        if not dry:
            info, failures = f.home_score(path, c, n)
            data.update(f.analyze(z, bank, ref)[0])
            data.update(v.relative_score(info, data, n))
            if info['completed']:
                ready = v.measured_stop(z['rows'], ref)
                np.testing.assert_array_equal(ready, z['rows'][:, 9])
                hold, extra = f.stand_window(ready[n+1:], n)
                data.update(hold)
                failures.extend(extra)
            data.update(passed=bool(info['completed'] and not failures), violations=sorted(failures))
        output.append(data)
    return output


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('--dry', action='store_true')
    args = parser.parse_args()
    result = audit(args.folder, args.prior, args.previous, dry=args.dry)
    path = args.folder/'checks'/('static.json' if args.dry else 'assessment.json')
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, indent=2, default=lambda x: x.item(), allow_nan=False)+'\n')
    for row in result:
        print(row['name'], row.get('first_goal_change'), row.get('before_contact_motor_dx_mm'),
              row.get('measured_advance_mm'), row.get('passed'))
