"""Inspect signed W/S motor probes on RFixed, including aborted trials."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_robust_straight import BrakeFeedback, CHANNELS, JOINT, LEG, LIMIT, leg_jacobians
from ..experiments.go2_robust_straight_landing import Landing, AXIS_FIELDS
from ..experiments.go2_robust_straight_landing_trials import landing
from ..experiments.go2_robust_straight_predictive import (
    AXIS_FIELDS as PREDICTIVE_FIELDS, Predictive, pressure_map)
from ..experiments.go2_robust_straight_predictive_trials import predictive
from ..experiments.go2_robust_straight_tangent import Tangent, AXIS_FIELDS as TANGENT_FIELDS
from ..experiments.go2_robust_straight_tangent_trials import tangent
from ..experiments.go2_robust_straight_trials import probes
from .go2_compound_audit import measured_stop
from .go2_robust_acceptance_trials import home_score, stand_window
from .go2_robust_straight import JOINTS, NAMES, Records, analyze, first, save


def state(row):
    angles = np.deg2rad(row[None, 4:7])
    return SimpleNamespace(pos=row[None, 1:4], rpy=angles, loads=row[None, 10:14],
                           world_velocity=row[None, 14:17], omega=row[None, 17:20],
                           q=row[None, 20:32], dq=row[None, 32:44],
                           feet=row[44:56].reshape(1, 4, 3),
                           rot=Rotation.from_euler('xyz', angles).inv())


def require(value, message):
    if not value:
        raise ValueError(message)


def check_pair(z, ref, n, gain):
    for field in ('stand', 'mu', 'arm0', 'r_heading', 'r_base_table',
                  'r_ref_body', 'r_ref_rpy', 'r_ref_joints', 'r_ref_feet'):
        np.testing.assert_array_equal(z[field], ref[field])
    size = min(len(z['write']), len(ref['write']))
    commit = first((z['write'][n:size, 7:] != ref['write'][n:size, 7:]).any(1))
    motion = first((z['rows'][n:size+1, 1:56] != ref['rows'][n:size+1, 1:56]).any(1))
    pressure = first((z['rows'][n:size+1, 10:14] != ref['rows'][n:size+1, 10:14]).any(1))
    for field in ('r_target', 'write', 'rows', 'r_owned'):
        length = n if field == 'write' else n+1
        np.testing.assert_array_equal(z[field][:length], ref[field][:length])
    if not gain:
        for field in ('r_target', 'write', 'rows', 'r_owned', 'r_knee', 'r_distances', 'fault'):
            np.testing.assert_array_equal(z[field], ref[field])
    else:
        require(commit is not None and motion == commit + 1, 'missing physical effect')
        require(pressure is not None and pressure >= motion, 'missing contact response')
    return dict(first_write=commit, first_changed_state=motion, first_changed_load=pressure)


def motor(data, c, ref, bounds):
    n = c['n']
    s, w = data['rows'][n:-1], data['write'][n:]
    command = data['r_robust_axis']
    ticks = data['r_robust_tick']
    count = len(s)
    require(command.shape == (count, len(CHANNELS), 12) and np.isfinite(command).all()
            and ticks.shape == (count, 17) and np.isfinite(ticks).all(), 'motor packet')
    np.testing.assert_array_equal(data['r_robust_channels'], CHANNELS)
    np.testing.assert_array_equal(ticks[:, 0], np.arange(count))
    np.testing.assert_array_equal(ticks[:, 1], w[:, 1])
    np.testing.assert_array_equal(ticks[:, -4:], s[:, 10:14])
    require(np.all(data['source'][:, 0] == 3) and np.all(data['write'][:, 0] == 1), 'sole Home writer')
    raw, kp, kd, request, room, angle, delta, torque, output = command.transpose(1, 0, 2)
    np.testing.assert_array_equal(w[:, 7:][:, JOINT], output)
    np.testing.assert_allclose(output - raw, np.where(w[:, 1:2], delta, torque), atol=1.e-12)
    np.testing.assert_allclose(torque, kp * delta, atol=1.e-12)
    require((abs(delta) <= LIMIT).all() and (abs(delta[2:]-delta[:-2]) <= .01).all(), 'rate')
    require(not delta[np.tile(s[:, 10:14] <= 5., (1, 3))].any(), 'unloaded contact')
    require(not delta[96:].any(), 'late intervention')
    require(not delta[data['r_owned'][n:].astype(bool)].any(), 'existing Stand owner')
    require((abs(torque) <= np.maximum(0., room) + 1.e-10).all(), 'added torque')
    require((abs(delta) <= np.maximum(0., angle) + 1.e-10).all(), 'added position')
    # Recreate the measured-state input and the native scheduled gains. The
    # stored r_target excludes downstream contact corrections, so it cannot
    # stand in for the final pre-intervention command here.
    policy = SimpleNamespace(bounds=bounds)
    gait = SimpleNamespace(ref=ref, policy=policy)
    replay = BrakeFeedback(c['r_robust_straight'], float(data['r_heading']), state(s[0]))
    for i, row in enumerate(s):
        u = min(1., (i//2 + 1)/6.)
        policy.kp, policy.kd = ((50.-30.*u, .79*(1.-u)+.5*u) if c['key'] == 'W'
                                else (50., np.sqrt(50./80.)))
        replay.command(i, state(row), gait, raw[i, LEG], bool(w[i, 1]))
    report = replay.export()
    np.testing.assert_allclose(report['r_robust_tick'], ticks, atol=1.e-5, rtol=2.e-6)
    np.testing.assert_allclose(report['r_robust_axis'], command, atol=1.e-5, rtol=2.e-6)
    enabled = abs(request) > 1.e-10
    at_stop = room < 2.e-5
    at_limit = abs(delta) >= LIMIT-1.e-10
    prevented = enabled & (abs(delta) <= 1.e-10)
    clipped = abs(request - torque) > 1.e-9
    change = (output != raw).any(1)
    summary = dict(active_ticks=int(change.sum()), first_effective=first(change),
                   requested_axes=int(enabled.sum()), blocked_axes=int(prevented.sum()),
                   clipped_axes=int(clipped.sum()), cap_axes=int(at_limit.sum()),
                   blocked_by_torque=int((prevented & at_stop).sum()),
                   blocked_by_angle=int((prevented & (angle <= 1.e-6)).sum()),
                   max_delta_rad=np.max(abs(delta)), max_increment_Nm=np.max(abs(torque)),
                   max_replay_error=np.max(abs(report['r_robust_axis'] - command)))
    axes = []
    for j, joint in enumerate(JOINTS):
        axes.append(dict(name=c['name'], joint=joint, requests=enabled[:, j].sum(),
                         blocked=prevented[:, j].sum(), clipped=clipped[:, j].sum(),
                         at_probe_limit=at_limit[:, j].sum(),
                         first_torque_stop=first(at_stop[:, j]),
                         native_at_torque_limit=at_stop[:, j].sum(),
                         blocked_by_torque=(at_stop[:, j] & prevented[:, j]).sum(),
                         blocked_by_angle=((angle[:, j] <= 1.e-6) & prevented[:, j]).sum(),
                         max_request_Nm=np.max(abs(request[:, j])),
                         max_added_Nm=np.max(abs(torque[:, j])),
                         max_added_rad=np.max(abs(delta[:, j]))))
    return summary, axes


def landing_motor(data, c, ref, bounds):
    n = c['n']
    rows, w = data['rows'][n:], data['write'][n:]
    command, ticks = data['r_touch_axis'], data['r_touch_tick']
    count = len(w)
    require(command.shape == (count, len(AXIS_FIELDS), 12) and np.isfinite(command).all()
            and ticks.shape == (count, 9) and np.isfinite(ticks).all(), 'landing packet')
    np.testing.assert_array_equal(data['r_touch_channels'], AXIS_FIELDS)
    np.testing.assert_array_equal(ticks[:, 0], np.arange(count))
    np.testing.assert_array_equal(ticks[:, 1], w[:, 1])
    np.testing.assert_array_equal(ticks[:, -4:], rows[:-1, 10:14])
    require(np.all(data['source'][:, 0] == 3) and np.all(data['write'][:, 0] == 1), 'sole Home writer')
    raw, request, held, torque, angle, delta, output = command.transpose(1, 0, 2)
    np.testing.assert_array_equal(w[:, 7:][:, JOINT], output)
    np.testing.assert_allclose(output-raw, delta, atol=1.e-12)
    np.testing.assert_array_equal(held[1::2], held[:-1:2])
    for x in (held, delta):
        require((abs(x) <= .04).all() and (abs(x[2:]-x[:-2]) <= .01).all(), 'rate')
    require(not delta[np.tile(rows[:-1, 10:14] > 1., (1, 3))].any(), 'loaded correction')
    require(not delta[w[:, 1] == 0.].any() and not delta[98:].any(), 'owner handoff')
    require(not delta[data['r_owned'][n:].astype(bool)].any(), 'existing Stand owner')
    require((abs(delta*ref['kp']) <= np.maximum(0., torque)+1.e-10).all(), 'added torque')
    require((abs(delta) <= np.maximum(0., angle)+1.e-10).all(), 'added position')
    monitor = Landing(c['r_robust_landing'], float(data['r_heading']), state(rows[0]), ref)
    gait = SimpleNamespace(ref=ref, policy=SimpleNamespace(bounds=bounds))
    for t, sensors in enumerate(rows[:-1]):
        monitor.command(t, state(sensors), gait, raw[t, LEG], bool(w[t, 1]))
    replay = monitor.export()
    for key in ('r_touch_axis', 'r_touch_tick', 'r_touch_leg'):
        np.testing.assert_allclose(data[key], replay[key], atol=1.e-5, rtol=2.e-6)
    change = (output != raw).any(1)
    summary = dict(active_ticks=int(change.sum()), first_effective=first(change),
                   requested_axes=int(np.count_nonzero(request)),
                   blocked_axes=int(np.sum((held != 0.) & (delta == 0.))),
                   max_delta_rad=abs(delta).max(), max_increment_Nm=abs(delta*ref['kp']).max(),
                   max_slew_rad=abs(delta[2:]-delta[:-2]).max(),
                   max_replay_error=abs(replay['r_touch_axis']-command).max())
    channels = [dict(name=c['name'], joint=joint, requests=np.count_nonzero(request[:, j]),
                     first_applied=first(delta[:,j] != 0.), max_added_rad=abs(delta[:,j]).max(),
                     max_added_Nm=abs(delta[:,j]*ref['kp'][j]).max(),
                     at_torque_limit=int((torque[:,j]<2.e-5).sum()),
                     blocked_by_torque=int(((held[:,j]!=0.) & (torque[:,j]<2.e-5)).sum()))
                for j, joint in enumerate(JOINTS)]
    return summary, channels


def contacts(data, original, c, ref):
    """Final contact origins in the release frame, independent of hand fit."""
    h, n = float(data['r_heading']), c['n']
    axes = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    points = []
    for run in (original, data):
        rows = run['rows'][n:]
        if len(rows) != 221 or not (rows[-1, 10:14] > 1.).all():
            points.append(None)
            continue
        off = rows[:, 10:14] <= 1.
        start = (np.where(off, np.arange(len(rows))[:,None], -1).max(0) + 1)
        at = rows[:,44:56].reshape(-1,4,3)[start, np.arange(4), :2]
        centers = 1000.*((at - rows[0, 1:3]) @ axes - ref['feet'][:, :2])
        points.append((start, centers))
    prefix, fields = (('r_pred_', PREDICTIVE_FIELDS) if 'r_robust_predictive' in c
                      else ('r_touch_', AXIS_FIELDS))
    np.testing.assert_array_equal(data[prefix+'channels'], fields)
    delta = data[prefix+'axis'][:,fields.index('applied_rad')]
    for i, name in enumerate(NAMES):
        hit = (abs(delta[:,i::4])>0.).any(1)
        out = dict(name=c['name'], leg=name, first_action=first(hit), active_ticks=hit.sum())
        for k, record in zip(('before', 'after'), points):
            if record is not None:
                t, centers = record
                out[k+'_tick'] = int(t[i])
                out[k+'_origin_x_mm'],out[k+'_origin_y_mm'] = centers[i]
        if all(r is not None for r in points):
            out['contact_shift_mm'] = np.linalg.norm(points[1][1][i]-points[0][1][i])
        yield out


def preload_margin_audit(record, replay, dq, gain):
    """Verify directional headroom independently on both arithmetic paths.

    Subtracting one slew step can land at zero or its adjacent rounding
    residue. The sign branch for headroom is discontinuous there even if
    neither path sent any correction. Never exempt motor writes or torques.
    """
    from ..experiments.go2_robust_straight_predictive import STEP

    high = np.clip(23.5*(1.-dq/30.),0.,23.5)
    low = np.clip(23.5*(-1.-dq/30.),-23.5,0.)
    for packet in (record,replay):
        tau,room,request,held = (packet[:,i] for i in (3,4,6,7))
        state = np.zeros(12)
        for i in range(0,len(packet),2):
            target = gain*np.clip((.96-i*.01)/.10,0.,1.)*request[i]
            if np.max(abs(target-state)) > STEP:
                target = np.zeros(12)
            state += np.clip(target-state,-STEP,STEP)
            np.testing.assert_array_equal(held[i],state)
        np.testing.assert_array_equal(held[1::2],held[:-1:2])
        expected = np.where(held>0.,high-tau,np.where(held<0.,tau-low,np.minimum(high-tau,tau-low)))
        np.testing.assert_array_equal(room,expected)
    change = np.sign(record[:,7]) != np.sign(replay[:,7])
    for packet in (record,replay):
        require((abs(packet[:,7][change]) <= np.spacing(STEP)).all()
                and not packet[:,8][change].any() and not packet[:,9][change].any()
                and np.array_equal(packet[:,10][change],packet[:,0][change]),
                'direction change with nonzero motor effect')
    return change


def tangent_motor(data, c, ref, bounds, *, incomplete_diagnostic=False):
    n = c['n']
    rows, w = data['rows'][n:], data['write'][n:]
    matrix = 'r_robust_predictive' in c
    tag, fields = (('r_pred_',PREDICTIVE_FIELDS) if matrix else ('r_tan_',TANGENT_FIELDS))
    record, ticks = data[tag+'axis'], data[tag+'tick']
    count = len(w)
    require(record.shape == (count, len(fields), 12) and np.isfinite(record).all()
            and ticks.shape == (count,22 if matrix else 6) and np.isfinite(ticks).all(), 'contact packet')
    np.testing.assert_array_equal(data[tag+'channels'], fields)
    np.testing.assert_array_equal(ticks[:, 0], np.arange(count))
    np.testing.assert_array_equal(ticks[:, 1], w[:, 1])
    np.testing.assert_array_equal(ticks[:, 2:6], rows[:-1,10:14])
    require(np.all(data['source'][:,0]==3) and np.all(data['write'][:,0]==1), 'sole Home writer')
    raw,kp,kd,nominal,room,angle,request,held,delta,effort,output = record.transpose(1,0,2)
    np.testing.assert_array_equal(output, w[:,7:][:,JOINT])
    np.testing.assert_array_equal(held[1::2], held[:-1:2])
    np.testing.assert_allclose(output-raw,np.where(w[:,1:2],delta,effort),atol=1.e-12)
    np.testing.assert_allclose(effort,kp*delta,atol=1.e-12)
    loads = rows[:-1,10:14]
    ambiguous = loads<=5.
    if matrix:
        ambiguous &= loads>1.
        changed = data[tag+'leg'][:,:,0].astype(bool)!=(loads>1.)
        require(not delta[np.tile(changed,(1,3))].any(), 'wrong contact on odd motor tick')
    require(not delta[np.tile(ambiguous,(1,3))].any(), 'unloaded contact')
    for x in (held,delta):
        require((abs(x)<=.04).all() and (abs(x[2:]-x[:-2])<=.01).all(), 'tangent slew')
    deadline = 96 if matrix else 64
    require(not delta[deadline:].any() and not delta[data['r_owned'][n:].astype(bool)].any(), 'late correction')
    require((abs(effort)<=np.maximum(0.,room)+1.e-10).all(), 'tangent torque')
    require((abs(delta)<=np.maximum(0.,angle)+1.e-10).all(), 'tangent angle')
    policy = SimpleNamespace(bounds=bounds)
    gait = SimpleNamespace(ref=ref,policy=policy)
    monitor = (Predictive(c['r_robust_predictive'],float(data['r_heading']),state(rows[0]),ref)
               if matrix else Tangent(c['r_robust_tangent'],state(rows[0])))
    for i, row in enumerate(rows[:-1]):
        u = min(1.,(i//2+1)/6.)
        policy.kp, policy.kd = ((50.-30.*u,.79*(1.-u)+.5*u) if c['key']=='W'
                                else (50.,np.sqrt(50./80.)))
        s = state(row)
        monitor.command(i,s,gait,raw[i,LEG],bool(w[i,1]))
        if matrix:
            push = pressure_map(s.rot.inv()[0].as_matrix()@leg_jacobians(s.q[0]))
            applied = (push@effort[i,LEG].reshape(4,3,1))[...,0]
            contact = loads[i] > 1.
            cap = .12*np.maximum(0.,loads[i]-5.)
            require((np.linalg.norm(applied[contact],axis=1) <= cap[contact]+1.e-5).all(),
                    'extra contact demand')
    replay = monitor.export()
    changed_signs = 0
    for key in (tag+'tick',tag+'axis',tag+'leg'):
        expected = replay[key]
        if matrix and monitor.preload and key == tag+'axis':
            signs = preload_margin_audit(record,expected,rows[:-1,32:44],monitor.gain)
            changed_signs = int(signs.sum())
            # Both margins were checked exactly against their own sign.
            compare = np.ones(record.shape,dtype=bool)
            compare[:,4] = ~signs
            np.testing.assert_allclose(record[compare],expected[compare],atol=1.e-5,rtol=2.e-6)
        else:
            np.testing.assert_allclose(data[key],expected,atol=1.e-5,rtol=2.e-6)
    sensors = data[tag+'contact']
    require(sensors.shape==(count,4,7) and np.isfinite(sensors).all(), 'contact capture')
    absent = not sensors.any() and bool((rows[1:,10:14]>1.).any())
    if not (absent and incomplete_diagnostic and not matrix):
        np.testing.assert_allclose(sensors[:,:,6], rows[1:,10:14], atol=1.e-4, rtol=1.e-5)
    require((sensors[:,:,0]>=0.).all() and not sensors[sensors[:,:,0]==0.].any(),
            'unexpected contact vector')
    change = (output!=raw).any(1)
    summary = dict(active_ticks=int(change.sum()),first_effective=first(change),
                   contact_vector_valid=not absent,
                   requested_axes=int(np.count_nonzero(request)),
                   blocked_axes=int(np.sum((held!=0.) & (delta==0.))),
                   max_delta_rad=abs(delta).max(), max_slew_rad=abs(delta[2:]-delta[:-2]).max(),
                   max_increment_Nm=abs(effort).max(),
                   max_contact_error_N=abs(sensors[:,:,6]-rows[1:,10:14]).max(),
                   max_replay_error=abs(replay[tag+'axis']-record).max())
    if matrix and monitor.preload:
        summary.update(margin_sign_roundoff=changed_signs,
                       max_motor_replay_error=abs(replay[tag+'axis'][:,-1]-output).max())
    channels = [dict(name=c['name'],joint=joint,requests=np.count_nonzero(request[:,j]),
                     first_applied=first(delta[:,j]!=0.),max_added_rad=abs(delta[:,j]).max(),
                     max_added_Nm=abs(effort[:,j]).max(),at_torque_limit=int((room[:,j]<2.e-5).sum()),
                     blocked_by_torque=int(((held[:,j]!=0.) & (room[:,j]<2.e-5)).sum()))
                for j,joint in enumerate(JOINTS)]
    return summary,channels


def contact_response(data, c):
    """Pair the issued command at +t with solved contacts at +t+1."""
    rows = data['rows'][c['n']:]
    feet = rows[:,44:56].reshape(-1,4,3)
    matrix = 'r_robust_predictive' in c
    tag = 'r_pred_' if matrix else 'r_tan_'
    request = data[tag+'leg']
    action = data[tag+'axis'][:,9]
    for t, pads in enumerate(data[tag+'contact']):
        for i, name in enumerate(NAMES):
            xy = request[t,i,6:8] if matrix else request[t,i,4:6]
            movement = 1000.*(feet[t+1,i,:2]-feet[t,i,:2])
            measured = pads[i,4:]
            effective = abs(action[t,i::4]).max()
            info = (dict(foot_goal_mm=1000.*np.linalg.norm(request[t,i,12:])) if matrix
                    else dict(requested_pull_N=np.linalg.norm(request[t,i,11:])))
            gain = c['r_robust_predictive'] if matrix else c['r_robust_tangent']
            yield dict(name=c['name'], gain=gain, leg=name, t=t, measured_tick=t+1,
                       supported_N=rows[t,10+i],risk=request[t,i,11 if matrix else 10], effective_Nm=effective,
                       equivalent_x_N=xy[0], equivalent_y_N=xy[1],
                       **info,
                       points=int(pads[i,0]), applied_x_N=measured[0], applied_y_N=measured[1],
                       measured_z_N=measured[2], measured_tangent_N=np.linalg.norm(measured[:2]),
                       dx_mm=movement[0],dy_mm=movement[1])


def tangent_at_violation(z, n, leg, age, ref):
    """Retrospective direction test on exposed failures, not a policy input."""
    i = NAMES.index(leg)
    rows, w = z['rows'][n:], z['write'][n:]
    tick = 2*((age - 1)//2)
    feet = rows[:,44:56].reshape(-1,4,3)[:,i,:2]
    slip = feet[age]-feet[tick]
    out = dict(last_control=tick, step_mm=np.linalg.norm(slip)*1000.)
    for lead in (0,2,4):
        t = tick-lead
        if t < 0 or rows[t,10+i] <= 1.:
            continue
        q, dq = rows[t,20:32], rows[t,32:44]
        native = w[t,7:][JOINT]
        tau = ref['kp']*(native-q)-ref['kd']*dq if w[t,1] else native
        jac = state(rows[t]).rot.inv()[0].as_matrix() @ leg_jacobians(q)[i]
        force = np.linalg.solve(jac@jac.T + .001*np.eye(3), jac@tau[i::4])
        scale = np.linalg.norm(force[:2]) * np.linalg.norm(slip)
        out[f'cosine_{lead}'] = float(force[:2]@slip/scale) if scale>0 else None
        out[f'projected_N_{lead}'] = np.linalg.norm(force[:2])
        out[f'load_N_{lead}'] = rows[t,10+i]
    return out


def coverage(root, dest, evidence):
    """Evaluate the landing law on frozen inputs up to the intervention.

    Only first opportunity and failures through that tick are causal. Later
    actions in this mode do not advance physics or establish effectiveness.
    """
    reader = Records(evidence)
    bounds = reader.data(root/'src/home_gait/forward_80_regulated_params.npz')['final_joint_limits']
    gait = SimpleNamespace(ref=reader.ref, policy=SimpleNamespace(bounds=bounds))
    values = []
    for record in reader.read(dest/'straight.csv'):
        z = reader.results(record['name'])
        n = int(record['release'])
        controller = Landing(1, float(z['r_heading']), state(z['rows'][n]), reader.ref)
        for i, (r, w) in enumerate(zip(z['rows'][n:n+100], z['write'][n:n+100])):
            controller.command(i, state(r), gait, w[7:], bool(w[1]))
        delta = controller.export()['r_touch_axis'][:,5]
        active = first((abs(delta) > 1.e-10).any(1))
        early = int(record['first_slip_tick']) if record['first_slip_tick'] else None
        blocked = early is not None and (active is None or early <= active)
        retrospective = tangent_at_violation(z, n, record['first_leg'], early, reader.ref) if blocked else {}
        values.append(dict(name=record['name'], group=record['group'], first_action=active,
                           first_possible_motion=None if active is None else active+1,
                           first_slip_tick=early, first_leg=record['first_leg'],
                           already_failed=blocked, peak_rad=abs(delta).max(),
                           max_step_rad=abs(delta[2:]-delta[:-2]).max(), **retrospective))
    save(dest, 'coverage.csv', values)
    return values


def run(root, dest, evidence, *, incomplete_diagnostic=False):
    reader = Records(evidence)
    plan_path = reader.mark(root / 'plans' / (root.name+'.json'))
    checksum = sha256(plan_path.read_bytes()).hexdigest()
    plan = json.loads(plan_path.read_bytes())
    airborne = 'r_robust_landing' in plan[0]
    if airborne:
        make, check, flag, lane = landing, landing_motor, 'r_robust_landing', 'landing'
    elif 'r_robust_predictive' in plan[0]:
        make, check, flag, lane = predictive, tangent_motor, 'r_robust_predictive', 'predictive'
    elif 'r_robust_tangent' in plan[0]:
        make, check, flag, lane = tangent, tangent_motor, 'r_robust_tangent', 'tangent'
    else:
        make, check, flag, lane = probes, motor, 'r_robust_straight', 'straight'
    require(plan == make(json.loads(reader.mark(reader.r/'sealed/oldR.json').read_bytes())), 'plan')
    bounds = reader.data(root/'src/home_gait/forward_80_regulated_params.npz')['final_joint_limits']
    records, axes, series, feet, force = [], [], [], [], []
    for c in plan:
        n, name, gain = c['n'], c['name'], c[flag]
        path = root / 'results' / (name + '.npz')
        z = reader.data(path)
        require(json.loads(str(z['case'])) == c and str(z['plan_hash']) == checksum, 'input identity')
        original = name.split('-', 2)[2]
        ref = reader.results(original) if not gain else reader.data(root/f'results/{lane}-zero-{original}.npz')
        pairs = check_pair(z, ref, n, gain)
        flags = (dict(incomplete_diagnostic=incomplete_diagnostic) if lane == 'tangent' else {})
        logs, channels = check(z, c, reader.ref, bounds, **flags)
        if airborne or lane == 'predictive':
            feet.extend(contacts(z, ref, c, reader.ref))
        if lane in ('tangent','predictive') and logs['contact_vector_valid']:
            force.extend(contact_response(z,c))
        require(pairs['first_write'] == logs['first_effective'], 'unexpected change to baseline')
        axes.extend(channels)
        d, steps = analyze(z, reader.bank[c['key']], reader.ref)
        series.extend(steps)
        score, faults = home_score(path, c, n)
        ready = measured_stop(z['rows'], reader.ref)
        np.testing.assert_array_equal(ready, z['rows'][:, 9])
        if score['completed']:
            hold, faults_hold = stand_window(ready[n+1:], n)
            d.update(hold)
            faults.extend(faults_hold)
        for key in ('completed','primary_pass','walk_mirror_pass','first_breach_tick','first_breach',
                    'distance_pass','stop_error_m','stand_s','cycle_net_deg','cycle_mean_deg',
                    'brake_knee_m','hold_yaw_deg','path_m','front_bearing_before_lift',
                    'front_unloaded_after_transfer_ms'):
            d[key] = score.get(key)
        d.update(gain=gain, **pairs, **logs, passed=bool(not faults and score['completed']
                 and logs.get('contact_vector_valid', True)),
                 faults=' '.join(f'{k}:{reason}' for k, reason in sorted(faults)))
        records.append(d)
    dest.mkdir(parents=True, exist_ok=True)
    for path, data in [('runs.csv', records), ('axes.csv', axes), ('100hz.csv', series)]:
        save(dest, path, data)
    if feet:
        save(dest, 'touchdowns.csv', feet)
    if force:
        save(dest, 'force.csv', force)
    save(dest, 'inputs.csv', [dict(path=str(p), sha256=sha256(p.read_bytes()).hexdigest())
                              for p in sorted(reader.used)])
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, default=Path('workbench/evidence'))
    parser.add_argument('--cover', action='store_true')
    parser.add_argument('--missing-contact-diagnostic', action='store_true',
                        help='Quarantine all-empty auxiliary contact arrays. Never accept these runs.')
    args = parser.parse_args()
    if args.cover:
        trials = coverage(args.root, args.out, args.evidence)
        print('too late', sum(row['already_failed'] for row in trials), '/', len(trials))
    else:
        trials = run(args.root, args.out, args.evidence, incomplete_diagnostic=args.missing_contact_diagnostic)
        print('passes', sum(row['passed'] for row in trials), '/', len(trials),
              'invalid contact traces', sum(not v.get('contact_vector_valid', True) for v in trials))
