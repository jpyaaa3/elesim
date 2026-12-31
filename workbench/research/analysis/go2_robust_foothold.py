"""Offline motor replay and matched-prefix audit for the W footprint probe."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_home_phase import feet_of
from ..experiments.go2_robust_foothold import FootTrajectory, configure_guard
from ..experiments.go2_robust_foothold_trials import pressure_cases, registered, recheck_pairs
from ..experiments.go2_robust_vertical import JOINT
from . import go2_robust_vertical as v
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_acceptance_trials import home_score, stand_window
from .go2_robust_straight import analyze, first
from .go2_robust_straight_probes import check_pair


def prefix(z, baseline, n, enabled, action=21):
    """Same observed clock through the first action, including release and mode."""
    pair = check_pair(z, baseline, n, enabled)
    if enabled:
        require(pair['first_write'] == action, 'incorrect first W intervention tick')
        # Links are recorded every fourth physics tick, including k=0.
        for key in ('pos', 'quat'):
            if key in baseline:
                size = (n+action)//4+1
                np.testing.assert_array_equal(z[key][:size], baseline[key][:size])
        for key in ('history0', 'r_cts_action', 'r_anchor_before', 'r_anchor', 'prep', 'arm_dq0'):
            if key in baseline:
                np.testing.assert_array_equal(z[key], baseline[key])
    else:
        # Worker timings and registration metadata belong to the new run.
        # Every physical sample and every controller trace must be identical.
        excluded = {'ms', 'case', 'wall', 'setup_seconds', 'elapsed_ms', 'cycle_ms',
                    'plan_hash', 'freeze', 'timing'}
        require(set(z)-excluded == set(baseline)-excluded, 'different zero trace fields')
        for key in set(baseline)-excluded:
            np.testing.assert_array_equal(z[key], baseline[key])
    for key in ('r_brake_signature', 'r_distances'):
        np.testing.assert_array_equal(z[key], baseline[key])
    for key in ('rows', 'r_target', 'r_knee', 'r_sole', 'r_owned', 'r_points',
                'r_peak', 'stages', 'source', 'write'):
        length = n+action+int(key != 'write') if enabled else None
        np.testing.assert_array_equal(z[key][:length], baseline[key][:length])
    np.testing.assert_array_equal(z['rows'][:, 0], np.arange(len(z['rows'])))
    np.testing.assert_array_equal(z['write'][:, 1], np.arange(len(z['write'])) >= n+20)
    return pair


def geometry(trace, floor, obs, bounds):
    """Check true hip-to-toe distances in world space, including blocked swings."""
    tick, goal = trace['r_foothold_tick'], trace['r_foothold_goal']
    axes = floor['r_vertical_axis']
    rear = int(floor['r_vertical_tick'][0, 2])
    require(tick.shape == (len(obs), 18) and goal.shape == (len(obs), 12)
            and np.isfinite(tick).all() and np.isfinite(goal).all(), 'missing foothold trace')
    np.testing.assert_allclose(tick[:, 0], np.arange(20, 20+len(obs))*.01)
    np.testing.assert_array_equal(tick[:, 1], rear)
    np.testing.assert_array_equal(tick[:, 17], floor['r_vertical_tick'][:, 10])
    np.testing.assert_array_equal(tick[:, 9], floor['r_vertical_tick'][:, 6])
    active = (tick[:, 17] < 1.) & (np.arange(len(obs)) > 0)
    unmodified = np.ones_like(goal, dtype=bool)
    unmodified[active, rear::4] = False
    np.testing.assert_array_equal(goal[unmodified], axes[:, 2][unmodified])
    lo, hi = bounds[:, JOINT]
    require(np.all((goal >= lo)[~unmodified]) and np.all((goal <= hi)[~unmodified]),
            'foothold exceeds available joint range')
    planted = np.maximum.accumulate(obs[:, 10+rear] > 1.)
    np.testing.assert_array_equal(tick[:, 2], planted)
    if planted.any():
        anchor = obs[first(planted), 44+3*rear:46+3*rear]
        np.testing.assert_allclose(tick[planted, 3:5], np.tile(anchor, (planted.sum(), 1)))
        np.testing.assert_allclose(tick[planted, 5:7], tick[planted, 3:5])
        locked = planted & active
        np.testing.assert_allclose(tick[locked, 14:16], (tick[:, 5:7]+tick[:, 7:9])[locked])
    if (~planted).any():
        np.testing.assert_array_equal(tick[~planted, 3:5], np.tile(tick[0, 3:5], ((~planted).sum(), 1)))
    rot = Rotation.from_euler('xyz', obs[:, 4:7], degrees=True).as_matrix()
    hip = obs[:, 1:4]+rot@np.array([-.1934, .0465 if rear == 2 else -.0465, 0.])
    np.testing.assert_allclose(tick[:, 10:13], hip, atol=1.e-9)
    length = np.hypot(.213, .002)
    extension = .213**2+length**2+2*.213*length*np.cos(hi[8+rear]+np.arctan2(.002, .213))
    limit = np.sqrt(extension+.0955**2)
    require(np.all(np.linalg.norm(tick[active, 14:17]-hip[active], axis=1) <= limit),
            'target outside leg extension')
    world = obs[:, 1:4]+np.einsum('tij,tj->ti', rot, np.stack([feet_of(x)[rear] for x in goal]))
    full = active & (tick[:, 17] == 0.)
    np.testing.assert_allclose(world[full], tick[full, 14:17], atol=1.e-9)
    return dict(air_projected_ticks=int(np.sum(active & ~planted & (
                    np.linalg.norm(tick[:, 14:16]-tick[:, 5:7]-tick[:, 7:9], axis=1) > 1.e-8))),
                height_limited_ticks=int(np.sum(active & (tick[:, 16] > tick[:, 9]+1.e-8))),
                rear_ik38_mm=float(tick[18, 16]*1000) if len(obs) > 18 else None)


def return_evidence(z, baseline, n):
    """Pair an issued command with the next measured reaction, never the same row."""
    _, rear, _, _ = v.support_clock(z['rows'][n+20:])
    sent = z['write'][n:, 7:][:, JOINT]
    delta = sent[63]-baseline['write'][n+63, 7:][JOINT]
    require(not np.delete(delta.reshape(3, 4), rear, axis=1).any(),
            'other legs changed at rear intervention')
    samples = []
    for k in range(62, min(75, len(sent))):
        row, after = z['rows'][n+k:n+k+2]
        up = Rotation.from_euler('xyz', row[4:7], degrees=True).as_matrix()[2]
        height = row[3]+up@feet_of(sent[k])[rear]
        samples.append(dict(tick=k, rear_sent_rad=sent[k, rear::4].tolist(),
                            rear_goal_mm=1000*height, rear_mm=1000*row[46+3*rear],
                            next_rear_mm=1000*after[46+3*rear],
                            load_n=row[10:14].tolist(), next_load_n=after[10:14].tolist(),
                            pitch_deg=row[5], next_pitch_deg=after[5]))
    return dict(rear_delta_63_rad=delta[rear::4].tolist(), return_trace=samples)


def check_return(rows, floor):
    """Independently count fresh replacement support at each 100 Hz write."""
    _, rear, old, approved = v.support_clock(rows)
    bearing = (rows[:, 10:14][:, old] >= 10.).all(1)
    eligible = approved & bearing & np.r_[False, bearing[:-1]] & (np.arange(len(rows)) >= 43)
    u = np.minimum(12, np.cumsum(eligible))/12.
    np.testing.assert_allclose(floor['r_vertical_tick'][:, 10], u*u*(3.-2.*u), atol=1.e-12)
    lost = first(rows[42:, 10+rear] <= 1.)
    start = first(eligible)
    return dict(return_start=None if start is None else start+20,
                rear_loss_after_62=None if lost is None else lost+62,
                return_complete=bool(u[-1] == 1.))


def inspect_pressure(obs, floor, role):
    p = floor['r_pressure']
    require(p.shape == (len(obs), 10) and np.isfinite(p).all(), 'pressure record')
    delta = p[:, 6:]
    incoming = int(floor['r_vertical_tick'][0, 2])
    require(np.all(delta >= 0.) and np.all(delta <= .008)
            and not delta[:, incoming].any(), 'wrong pressure leg or amplitude')
    np.testing.assert_allclose(p[1:, 0], np.deg2rad(np.diff(obs[:, 5]))*100, atol=1.e-9)
    np.testing.assert_allclose(p[1:, 1], np.diff(obs[:, 3])*100, atol=1.e-9)
    if role == 'rear':
        require(not delta[:, :2].any(), 'unexpected front relief')
    active = delta > 0.
    loads = obs[:, 10:14]
    require(not active[0].any() and not active[floor['r_vertical_tick'][:, 8] > 0.].any()
            and np.all(np.minimum(loads[1:], loads[:-1])[active[1:]] > 55.),
            'pressure on unsupported foot')
    sustained = np.minimum(loads[1:], loads[:-1])
    require(np.all(sustained[:, :2][active[1:, :2]] > 110.)
            and np.all(p[active[:, :2].any(1), 1] > -.05)
            and np.all(p[active[:, 2:].any(1), 0] > 0.),
            'pressure applied in wrong body phase')
    leg = floor['r_vertical_leg']
    require(np.all(leg[:, :, 3][active] <= floor['r_vertical_tick'][0, 3]),
            'pressure commanded lift above floor')
    np.testing.assert_allclose(leg[:, :, 3][active]-leg[:, :, 2][active], delta[active])
    return dict(relief_ticks=active.sum(0).tolist(), max_relief_mm=(1000*delta.max(0)).tolist())


def pressure_evidence(z, baseline, n, treatment, front=False):
    rows = z['rows'][n:]
    loads = rows[:, 10:14]
    result = dict(peak_up_m_s=float(rows[35:56, 16].max()),
                  peak_pitch_deg=float(rows[20:56, 5].max()),
                  reaction_Ns=(loads[24:56].sum(0)*.01).tolist(),
                  peak_N=loads[24:56].max(0).tolist())
    if not treatment:
        result.update(prefix(z, baseline, n, False))
        return result
    relief = z['r_pressure'][:, 6:]
    i = first((relief[:, :2] if front else relief[:, 2:]).any(1))
    require(i is not None, 'missing pressure adjustment')
    k = 20+i
    result.update(prefix(z, baseline, n, True, action=k))
    delta = (z['write'][n+k, 7:]-baseline['write'][n+k, 7:])[JOINT].reshape(3, 4)
    permitted = relief[i] > 0.
    if front:
        permitted[2:] = False
    require(not delta[:, ~permitted].any(), 'unrelated motor changed')
    result.update(first_delta_rad=delta.tolist(), before_N=loads[k].tolist(),
                  next_N=loads[k+1].tolist(), control_next_N=baseline['rows'][n+k+1, 10:14].tolist())
    return result


def replay(z, n, bank, ref, bounds, *, dry, guard=False, pressure=None):
    owner, lead, heading = v._reconstruct(z, n, bank, ref, bounds, True)
    if guard:
        configure_guard(owner.control, pressure or 'guard')
    trajectory = FootTrajectory(owner)
    rows = z['rows'][n:]
    obs = rows[20:-1]
    sent = z['write'][n+20:, 7:][:, JOINT]
    require(len(sent) == len(obs) > 0 and np.all(z['write'][:, 0] == 1)
            and np.all(z['source'][:, 0] == 3), 'missing single Home writer')
    for k, r in enumerate(obs, start=20):
        age = np.array([k*.01])
        q, dq = r[None, 20:32].astype(np.float32), r[None, 32:44].astype(np.float32)
        demand = lead.effort(age, q, dq, np.zeros((1, 12)))
        quat = Rotation.from_euler('xyz', r[4:7], degrees=True).as_quat()
        body = np.r_[r[1:4], quat[[3, 0, 1, 2]], r[14:17]][None]
        trajectory.goals(age, q, dq, demand, r[44:56].reshape(1, 4, 3),
                         r[None, 10:14], body, heading, rows[None, k-1, 10:14])
    floor, trace = owner.control.export(), trajectory.control.export()
    data = v.contact_report(rows[20:])
    data.update(v.inspect_gate(floor, obs, bounds))
    data.update(geometry(trace, floor, obs, bounds))
    if guard:
        data.update(check_return(obs, floor))
    if pressure:
        data.update(inspect_pressure(obs, floor, pressure))
    q, dq = obs[:, 20:32].astype(np.float32), obs[:, 32:44].astype(np.float32)
    lo = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
    hi = np.clip(23.5*(1.-dq/30.), 0., 23.5)
    demand = ref['kp']*(trace['r_foothold_goal']-q)-ref['kd']*dq
    goal = q+(np.clip(demand, lo, hi)+ref['kd']*dq)/ref['kp']
    errors = abs(goal-sent).max(1)
    if dry:
        changed = first(errors > 1.e-5)
        if pressure:
            require(changed is not None and changed > 0, 'missing pressure intervention')
        else:
            require(changed == (43 if guard else 1), 'unexpected first action on the existing input')
        data['first_would_change'] = 20+changed
        data.update(v.outside_limits(floor, obs, goal, bounds))
    else:
        require(z['r_landing'].size == 0, 'duplicate rear descent')
        for key, value in {**floor, **trace}.items():
            if value.dtype.kind in 'US':
                np.testing.assert_array_equal(z[key], value)
            else:
                np.testing.assert_allclose(z[key], value, atol=3.e-6, rtol=0.)
        data.update(v.outside_limits(z, rows[20:], sent, bounds))
        require(errors.max() < 3.e-6, 'foothold motor replay mismatch')
        data['max_motor_error_rad'] = float(errors.max())
    return data


def outputs(root, name):
    path = root/'logs'/(name+'.outputs')
    return {key: sig for sig, key in map(str.split, path.read_text().splitlines())}


def recording(root, hashes, name):
    file = 'results/'+name+'.npz'
    path = root/file
    require(fingerprint(path) == hashes[file], 'changed W measurement '+name)
    return v._load(path)


def audit(folder, prior, previous, *, compact, dry, recheck=False, pressure=False):
    plan = folder/'plans'/(folder.name+'.json')
    cases = registered(prior, compact=compact)
    if pressure:
        require(read(previous/'plans'/(previous.name+'.json')) == recheck_pairs(cases),
                'changed guard control registration')
        cases = pressure_cases(cases)
    elif recheck:
        cases = recheck_pairs(cases)
        require(read(previous/'plans'/(previous.name+'.json')) == registered(prior, compact=True),
                'changed jg17 control registration')
    require(read(plan) == cases, 'changed W foothold plan')
    src = Path(__file__).resolve().parents[3]/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait'
    ref = v._load(src/'loaded_stand.npz')
    bank = v._load(src/'forward_80_stand_return.npz')
    bounds = v._load(src/'forward_80_regulated_params.npz')['final_joint_limits']
    archived, matched = outputs(prior, 'oldBoth'), outputs(previous, previous.name)
    measured = None if dry else outputs(folder, folder.name)
    result = []
    for c in cases:
        name, n = c['name'], c['n']
        _, role, base = name.split('-', 2)
        old = recording(prior, archived, base)
        require(dict(json.loads(str(old['case'])), name=name, r_robust_foothold=role) == c,
                'different fixed-arm reference')
        data = dict(name=name, dry=dry, baseline_sha256=archived['results/'+base+'.npz'])
        if recheck or pressure:
            reference = 'guard' if pressure else 'reach'
            control = 'foothold-'+reference+'-'+base
            baseline = recording(previous, matched, control)
            require(json.loads(str(baseline['case'])) == dict(c, name=control, r_robust_foothold=reference)
                    and str(baseline['plan_hash']) == fingerprint(previous/'plans'/(previous.name+'.json')),
                    'different registered control')
            prefix(baseline, old, n, True)
            data[reference+'_sha256'] = matched['results/'+control+'.npz']
        else:
            baseline = recording(previous, matched, 'vertical-zero-'+base)
            prefix(baseline, old, n, False)
        treatment = role if pressure and role != 'guard' else None
        if dry:
            if pressure:
                data.update(replay(baseline, n, bank, ref, bounds, dry=bool(treatment),
                                   guard=True, pressure=treatment))
            elif recheck:
                guard = role == 'guard'
                data.update(replay(baseline, n, bank, ref, bounds, dry=guard, guard=guard))
            elif role == 'reach':
                data.update(replay(baseline, n, bank, ref, bounds, dry=True))
                former = recording(previous, matched, 'vertical-floor-'+base)
                prefix(former, old, n, True)
                data['former_input'] = replay(former, n, bank, ref, bounds, dry=True)
            else:
                data.update(v.replay(baseline, n, bank, ref, bounds, floor=False, dry=True))
        else:
            path = folder/'results'/(name+'.npz')
            z = recording(folder, measured, name)
            require(json.loads(str(z['case'])) == c and str(z['plan_hash']) == fingerprint(plan),
                    'unregistered W input')
            if pressure:
                data.update(pressure_evidence(z, baseline, n, treatment))
                if role == 'damp':
                    rear = recording(folder, measured, 'foothold-rear-'+base)
                    data['front_pair'] = pressure_evidence(z, rear, n, treatment, front=True)
            elif recheck:
                data.update(prefix(z, baseline, n, role == 'guard', action=63))
                data.update(return_evidence(z, baseline, n))
            else:
                data.update(prefix(z, old, n, role == 'reach'))
            data['sha256'] = fingerprint(path)
            if role != 'zero':
                data.update(replay(z, n, bank, ref, bounds, dry=False,
                                   guard=role == 'guard' or pressure, pressure=treatment))
            else:
                data.update(v.replay(z, n, bank, ref, bounds, floor=False, dry=False))
            info, failures = home_score(path, c, n)
            data.update(analyze(z, bank, ref)[0])
            data.update(v.relative_score(info, data, n))
            if info['completed']:
                ready = v.measured_stop(z['rows'], ref)
                np.testing.assert_array_equal(ready, z['rows'][:, 9])
                hold, extra = stand_window(ready[n+1:], n)
                data.update(hold)
                failures.extend(extra)
            data.update(passed=bool(info['completed'] and not failures), violations=sorted(failures))
        result.append(data)
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('--dry', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compact', action='store_true')
    mode.add_argument('--recheck', action='store_true')
    mode.add_argument('--pressure', action='store_true')
    args = parser.parse_args()
    result = audit(args.folder, args.prior, args.previous, compact=args.compact, dry=args.dry,
                   recheck=args.recheck, pressure=args.pressure)
    path = args.folder/'checks'/('static.json' if args.dry else 'assessment.json')
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, indent=2, default=lambda x: x.item(), allow_nan=False)+'\n')
    for row in result:
        print(row['name'], row.get('max_motor_error_rad'), row.get('first_would_change'),
              row.get('rear_ik38_mm'), row.get('measured_overlap'), row.get('passed'))
