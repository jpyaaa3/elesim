"""Reconstruct the guarded W trajectory and check projected actuator authority."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_robust_load_projection import Projection, support_sample
from ..experiments.go2_robust_load_projection_trials import trials
from ..experiments.go2_robust_vertical import JOINT
from . import go2_robust_foothold as f
from . import go2_robust_vertical as v
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_straight import first


def check_projection(obs, floor, trace, raw, output, kp, heading):
    p = trace['r_projection']
    _, _, pair, approved = v.support_clock(obs)
    require(p.shape == (len(obs), 15) and np.isfinite(p).all(), 'invalid projection telemetry')
    np.testing.assert_array_equal(p[:, 1:3], np.tile(pair, (len(obs), 1)))
    d = p[:, 7:9]
    load = obs[:, 10:14][:, pair]
    require(not d[0].any() and not d[approved].any(), 'projection outside transfer')
    available = np.minimum(load[1:], load[:-1])
    require(not d[1:][(available < 10.).any(1)].any(), 'no simultaneous support')
    require(np.all((d >= p[:, 11:13]-1.e-9) & (d <= p[:, 13:15]+1.e-9)), 'force envelope')
    require(np.all(np.abs(p[:, 10]) <= 6.+1.e-9)
            and np.all(np.where(p[:, 6] >= 0, 1., -1.)*p[:, 10] <= 2.+1.e-9), 'roll envelope')
    xy = obs[:, 44:56].reshape(-1, 4, 3)[:, pair, :2]-obs[:, None, 1:3]
    c, s = np.cos(heading), np.sin(heading)
    lever = xy@np.array([[c, -s], [s, c]])-trace['r_projection_ref'][1:]
    np.testing.assert_allclose(p[:, 9], -(lever[:, :, 0]*d).sum(1), atol=1.e-8)
    np.testing.assert_allclose(p[:, 10], (lever[:, :, 1]*d).sum(1), atol=1.e-8)
    require(np.all(d.sum(1) <= 1.e-8) and np.all(d.sum(1) >= p[:, 4]-1.e-8),
            'unexpected additional vertical reaction')
    # Differentiate forward kinematics independently of the controller's analytic Jacobian.
    rotated = Rotation.from_euler('xyz', obs[:, 4:7], degrees=True).as_matrix()
    change = output-raw
    expected = np.zeros_like(change)
    for i in np.flatnonzero(d.any(1)):
        q = obs[i, 20:32]
        for j, foot in enumerate(pair):
            for k in range(foot, 12, 4):
                step = np.zeros(12)
                step[k] = 1.e-6
                dz = rotated[i, 2]@(f.feet_of(q+step)[foot]-f.feet_of(q-step)[foot])/2.e-6
                expected[i, k] = -dz*d[i, j]/kp[k]
    np.testing.assert_allclose(change, expected, atol=3.e-6, rtol=0.)
    require(abs(change).max() <= .010003
            and abs(change[2:]-change[:-2]).max() <= .010006, 'joint amplitude or rate')
    active = d.any(1)
    require(active.any(), 'no projected support response')
    t = np.arange(len(obs))+20
    window = (t >= 35) & (t <= 44)
    return dict(peak_delta_20ms_rad=float(abs(change[2:]-change[:-2]).max()),
                mean_weight_N=float(trace['r_projection_ref'][0]),
                first_projected=20+first(active), active_ticks=int(active.sum()),
                authority_ticks=int(p[:, 3].sum()),
                requested_peak_rad=float(abs(expected).max()),
                output_peak_rad=float(abs(change).max()),
                peak_delta_step_rad=float(abs(np.diff(change, axis=0)).max()),
                first_motor_delta_rad=change[first(active)].tolist(),
                force_impulse_35_44_Ns=float(.01*d[window].sum()),
                pitch_impulse_25_34_Nms=float(.01*p[(t >= 25) & (t <= 34), 9].sum()),
                roll_peak_Nm=float(abs(p[:, 10]).max()),
                force_limited_ticks=int(np.sum(abs(d.sum(1)-p[:, 4]) > 1.e-6)),
                moment_limited_ticks=int(np.sum(abs(p[:, 9]-p[:, 5]) > 1.e-6)))


def sensor_loads(rows):
    """Restore HomeGait.capture_loads arithmetic before either four-foot sum.

    The archive's mixed telemetry row promotes the float32 tensor to float64.
    Check each recorded value is exactly representable before converting back.
    """
    values = rows[:, 10:14]
    loads = values.astype(np.float32)
    require(np.isfinite(values).all() and np.array_equal(values, loads), 'non-native foot load')
    return loads


def sensor_quat(degrees):
    """Invert the float32 sensor -> normalized quaternion -> logged Euler angles.

    Euler inversion alone loses the last bits of the height gradient. At the
    0.01 rad cap these bits decide the sign of older - 0.01 two ticks later.
    Search nearby sensor scales using only the recorded orientation. Accept
    exactly one normalized quaternion that reproduces all three angles exactly.
    """
    q = Rotation.from_euler('xyz', degrees, degrees=True).as_quat()
    axis = abs(q).argmax()
    lo = hi = np.float32(q[axis])
    candidates = [lo]
    for _ in range(8):
        lo = np.nextafter(lo, np.float32(-np.inf))
        hi = np.nextafter(hi, np.float32(np.inf))
        candidates.extend((lo, hi))
    scale = np.array(candidates, dtype=float)/q[axis]
    rotations = Rotation.from_quat((scale[:, None]*q).astype(np.float32))
    exact = (rotations.as_euler('xyz', degrees=True) == degrees).all(axis=1)
    recovered = np.unique(rotations.as_quat()[exact], axis=0)
    require(len(recovered) == 1, 'missing or ambiguous sensor quaternion')
    return recovered[0]


class _RecordedGain(np.ndarray):
    """Keep float32 vector arithmetic but restore legacy NumPy scalar promotion.

    In capacity(), a float32 gain times a Python float bound was evaluated
    in double precision on the worker. NumPy 2 rounds that product to float32.
    """
    def __getitem__(self, key):
        value = super().__getitem__(key)
        return float(value) if isinstance(value, np.float32) else value


def replay(z, n, bank, ref, bounds, role, dry):
    owner, lead, heading = v._reconstruct(z, n, bank, ref, bounds, True)
    owner.control.recheck_support = True
    owner.control.kp = owner.control.kp.view(_RecordedGain)
    loads = sensor_loads(z['rows'])
    history = [support_sample(load, r[44:56].reshape(4, 3), r[1:4], heading[0])
               for load, r in zip(loads[n-96:n], z['rows'][n-96:n], strict=True)]
    trajectory = Projection(f.FootTrajectory(owner), history, role)
    rows = z['rows'][n:]
    obs = rows[20:-1]
    for k, r in enumerate(obs, start=20):
        age = np.array([k*.01])
        q, dq = r[None, 20:32].astype(np.float32), r[None, 32:44].astype(np.float32)
        demand = lead.effort(age, q, dq, np.zeros((1, 12)))
        quat = sensor_quat(r[4:7])
        body = np.r_[r[1:4], quat[[3, 0, 1, 2]], r[14:17]][None]
        trajectory.goals(age, q, dq, demand, r[44:56].reshape(1, 4, 3),
                         loads[None, n+k], body, heading, loads[None, n+k-1])
    floor, base, trace = owner.control.export(), trajectory.trajectory.control.export(), trajectory.export()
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

    raw, goal = motor(base['r_foothold_goal']), motor(trace['r_projection_goal'])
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
    data.update(check_projection(obs, floor, trace, raw, resulting, ref['kp'], heading[0]))
    return data, resulting


def evidence(z, baseline, n, enabled):
    changed = first((z['write'][n:n+45, 7:] != baseline['write'][n:n+45, 7:]).any(1))
    if enabled:
        require(changed is not None and 20 < changed < 45, 'no timely projection')
    pair = f.prefix(z, baseline, n, enabled, action=changed)
    rows = z['rows'][n:]
    if enabled:
        k = changed
        diff = (z['write'][n+k, 7:]-baseline['write'][n+k, 7:])[JOINT]
        pair.update(first_delta_rad=diff.tolist(), prior_N=rows[k, 10:14].tolist(),
                    reaction_N=rows[k+1, 10:14].tolist(),
                    baseline_N=baseline['rows'][n+k+1, 10:14].tolist())
    q = rows[35:45]
    pair.update(peak_up_m_s=float(rows[35:56, 16].max()),
                peak_pitch_deg=float(rows[20:56, 5].max()),
                peak_roll_deg=float(abs(rows[20:56, 4]).max()),
                load_impulse_35_44_Ns=float(.01*q[:, 10:14].sum()),
                pitch_rate_34=float(rows[34, 18]))
    return pair


def audit(folder, prior, previous, *, dry):
    plan = folder/'plans'/(folder.name+'.json')
    controls = previous/'plans'/(previous.name+'.json')
    cases = f.registered(prior, compact=True)
    require(read(controls) == f.recheck_pairs(cases), 'different guard inputs')
    cases = trials(cases)
    require(read(plan) == cases, 'unregistered projection')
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
        enabled = role != 'guard'
        control = 'foothold-guard-'+base
        baseline = f.recording(previous, matched, control)
        require(json.loads(str(baseline['case'])) == dict(c, name=control, r_robust_foothold='guard')
                and str(baseline['plan_hash']) == fingerprint(controls), 'different control')
        data = dict(name=name, dry=dry, guard_sha256=matched['results/'+control+'.npz'])
        z = baseline
        if not dry:
            path = folder/'results'/(name+'.npz')
            z = f.recording(folder, measured, name)
            require(json.loads(str(z['case'])) == c and str(z['plan_hash']) == fingerprint(plan),
                    'different projection case')
            data['sha256'] = fingerprint(path)
            data.update(evidence(z, baseline, n, enabled))
            if role == 'pitch':
                other = f.recording(folder, measured, 'foothold-total-'+base)
                data['pitch_pair'] = evidence(z, other, n, True)
        if enabled:
            report, goals = replay(z, n, bank, ref, bounds, role, dry)
            data.update(report)
            if not dry:
                require(data['first_projected'] == data['first_write'], 'wrong first actuator tick')
            elif role == 'total':
                common = goals
            else:
                changed = first((abs(goals-common) > 1.e-6).any(1))
                require(changed is not None and changed < 15, 'no early pitch correction')
                data['first_pitch_change'] = changed+20
        else:
            data.update(f.replay(z, n, bank, ref, bounds, guard=True, dry=False))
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
        print(row['name'], row.get('first_projected'), row.get('output_peak_rad'),
              row.get('measured_overlap'), row.get('passed'))
