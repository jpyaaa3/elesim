"""Resolve the 145 reference stops against RFixed without replaying a simulator.

The old short-* archives are used only through the release sample. Their
post-release controllers predate the adopted Stand return. The source of final
reference metrics is the adopted score sheet, never a donor trajectory.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_compound_regression import JOINT

NAMES = ('FL', 'FR', 'RL', 'RR')
JOINTS = tuple(f'{leg}_{joint}' for joint in ('hip', 'thigh', 'calf') for leg in NAMES)


def contact_travel(load, feet):
    """Return displacement in mm since the current >1 N contact began."""
    if (feet.shape != (*load.shape, 3) or load.ndim != 2 or load.shape[1] != 4
            or not len(load) or not np.isfinite(feet).all() or not np.isfinite(load).all()):
        raise ValueError('incomplete foot history')
    valid = load > 1.
    start = np.ones_like(valid)
    start[1:] = ~(valid[1:] & valid[:-1])
    t = np.maximum.accumulate(np.where(start, np.arange(len(load))[:, None], 0), axis=0)
    d = feet[..., :2]-feet[t, np.arange(4), :2]
    return np.linalg.norm(d, axis=-1)*1000.


def pair_clearance(centers, heading, ref):
    """Necessary bound at any simultaneous R and Goal Stand sample, in mm.

    After factoring out yaw, world xy equals A @ body_xy + b * world_z
    for a point relative to the torso. Difference two feet to eliminate the
    body's translation. The bounds are deliberately loose for every term.
    """
    if centers.shape != (4, 2) or not np.isfinite(centers).all():
        raise ValueError('expected four finite contact centers')
    roll, pitch = np.minimum(.06, abs(ref['rpy'][:2]) + np.deg2rad(1.))
    perturbation = np.linalg.norm([1./np.cos(pitch)-1., 1./np.cos(roll)-1.,
                                   np.tan(pitch)*np.tan(roll)])
    height_sensitivity = np.hypot(np.tan(pitch), np.tan(roll)/np.cos(pitch))
    yaw_perturbation = 2.*np.sin(np.deg2rad(.25))
    i, j = np.triu_indices(4, 1)
    c, s = np.cos(heading), np.sin(heading)
    desired = (ref['feet'][i, :2]-ref['feet'][j, :2]) @ np.array([[c,s],[-s,c]])
    error = np.linalg.norm((centers[i]-centers[j])-desired, axis=1)
    # Two anchor radii, two body-frame xy tolerances, the foot-height
    # spread and both orientation perturbations of the nominal footprint.
    budget = (.020 + .020*(1.+perturbation) + .010*height_sensitivity
              + (perturbation+yaw_perturbation)*np.linalg.norm(desired, axis=1))
    return {NAMES[a]+'_'+NAMES[b]:float(gap) for a,b,gap in zip(i,j,1000.*(budget-error))}


def final_contacts(z, n, ref):
    """Assess the observed last contacts, never supply them to the policy."""
    rows = z['rows'][n:]
    owner = first(z['r_owned'][n:])
    if len(rows)!=221 or owner is None or not 21<=owner<=120:
        return {}
    # An R Stand would have to start between owner and 120, and last for
    # 101 samples. It must overlap the final 100 Goal samples at tick 121.
    supported = rows[:, 10:14] > 1.
    renewed = np.ones_like(supported)
    renewed[1:] = ~(supported[1:] & supported[:-1])
    start = np.where(renewed, np.arange(221)[:,None], 0).max(0)
    if start.max()>121 or not supported[-1].all():
        return {}
    anchors = rows[:, 44:56].reshape(-1, 4, 3)[start, np.arange(4), :2]
    gaps = pair_clearance(anchors, float(z['r_heading']), ref)
    limiting = min(gaps, key=gaps.get)
    return dict(first_owner_tick=owner, latest_anchor_tick=int(start.max()),
                limiting_pair=limiting, anchor_margin_mm=gaps[limiting],
                **{f'{leg}_anchor_tick':int(t) for leg,t in zip(NAMES,start)},
                **{pair+'_margin_mm':gap for pair,gap in gaps.items()})


def actuator_margin(write, state, kp, kd):
    """Headroom of the bounded *command* at the motor tick, not substep torque."""
    if (write.shape != (len(state), 19) or state.ndim != 2 or state.shape[1] < 44
            or not np.all(write[:, 0] == 1) or not np.isin(write[:, 1], [0, 1]).all()):
        raise ValueError('missing or duplicate motor write')
    q, dq = state[:, 20:32], state[:, 32:44]
    u = write[:, 7:][:, JOINT]
    tau = np.where(write[:, 1, None], kp*(u-q)-kd*dq, u)
    lo = np.clip(23.5*(-1-dq/30), -23.5, 0.)
    hi = np.clip(23.5*(1-dq/30), 0., 23.5)
    room = np.minimum(hi-tau, tau-lo)
    if not np.isfinite(room).all() or room.min() < -2.e-5:
        raise ValueError('servo limits or joint order mismatch')
    return room


def distance_change(old_speed, old_travel, speed, travel):
    """Exact signed change in distance error. Positive speed is along command."""
    a, b = 480.*(speed-old_speed), 1000.*(travel-old_travel)
    return dict(target_change_mm=a, travel_change_mm=b,
                error_change_mm=b-a, error_mm=1000.*travel-480.*speed)


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def compare_signature(bank, actual, recorded):
    """Compare with bank spacing without assuming any row ID correspondence."""
    if (actual.shape != (24,) or bank.shape != (len(recorded), 24)
            or len(bank) < 2 or not np.isfinite(bank).all() or not np.isfinite(actual).all()):
        raise ValueError('signature shape or data invalid')
    distance = np.linalg.norm(bank-actual, axis=1)
    np.testing.assert_allclose(recorded, distance, rtol=2.e-6, atol=2.e-7)
    idx = int(recorded.argmin())
    spacing = np.linalg.norm(np.delete(bank, idx, axis=0)-bank[idx], axis=1).min()
    delta = bank[idx]-actual
    return dict(selected=idx, nearest=distance[idx], reference_spacing=spacing,
                q_max_rad=np.max(abs(delta[:12])), dq_max_rad_s=np.max(abs(delta[12:]))/.08)


def matches(entry, row):
    return (entry['source'], entry['wait'], entry['half'], entry['phase']) == (
        int(row['source']), int(row['idle_tick']), round(100*float(row.get('idle_offset_seconds', 0))),
        int(row['phase']))


class Records:
    def __init__(self, root):
        self.z = root/'generated'
        self.p = root/'curated/planning'
        self.r = self.z/'go2-repair-1215g1'
        self.used = set()
        self.bank = {}
        self.ref = self.data(self.p/'go2_home_loaded_stand.npz')
        for name in ('loaded_stand', 'forward_80_stand_return', 'forward_80_regulated'):
            old = self.data(self.z/f'stand-return/package-gold-test/go2_home_{name}.npz')
            new = self.data(self.r/f'src/home_gait/{name}.npz')
            if old.keys() != new.keys():
                raise ValueError('historical deployment fields changed')
            for field in old:
                np.testing.assert_array_equal(old[field], new[field])
        for key, name in [('W', 'forward_80'), ('S', 'backward_28')]:
            bank = self.data(self.p/f'go2_home_{name}_stand_return.npz')
            with np.load(self.mark(self.r/f'src/home_gait/{name}_stand_return.npz')) as sim:
                for field in bank:
                    np.testing.assert_array_equal(bank[field], sim[field])
            self.bank[key] = bank

    def mark(self, path):
        self.used.add(path)
        return path

    def read(self, path):
        with self.mark(path).open(newline='') as stream:
            return list(csv.DictReader(stream))

    def data(self, path):
        with np.load(self.mark(path), allow_pickle=False) as z:
            return dict(z)

    def results(self, name):
        return self.data(self.r/f'results/{name}.npz')

    def reference(self):
        for group, archive, count in [('forward', 'full', 120), ('middle', 'mid', 20),
                                      ('unseen', None, 20)]:
            records = self.read(self.z/f'stand-return/{group}-gold-test/scores.csv')
            if len(records) != count:
                raise ValueError(group)
            if archive:
                folder = self.z/f'forward-precision/short-{archive}'
                older = self.data(folder/'stop.npz')
                with np.load(self.mark(folder/'motion.npz')) as motion:
                    body = motion['state']
                    np.testing.assert_array_equal(body[726, :, :7], older['body'][0, :, :7])
                    np.testing.assert_array_equal(motion['foot_loads_n'][1451], older['loads'][0])
            for i, record in enumerate(records):
                if archive:
                    if float(record['initial_m_s']) != older['speed'][i]:
                        raise ValueError('wrong donor at release')
                    yield 'W', record, older, i, body[:727, i]
                else:
                    yield 'W', record, None, i, None
        records = [t for t in self.read(self.p/'go2_backward_28_forefoot_handoff.csv')
                   if t['controller'] == 'after']
        for part, count in enumerate((4, 1)):
            z = self.data(self.z/f'back-smooth/adopted/ramp-{part}.npz')
            for i in range(count):
                yield 'S', records[4*part+i], z, i, None


def analyze(z, bank, ref):
    c = json.loads(str(z['case']))
    n, key = c['n'], c['key']
    sign = 1 if key == 'W' else -1
    onset = round(float(bank.get('lead_begin', bank['start']))*100)
    switch = round(float(bank['start'])*100)
    rows = z['rows']
    if (len(rows) != len(z['write'])+1 or not np.array_equal(rows[:, 0], np.arange(len(rows)))
            or (len(rows) != n+221 and not str(z['fault'])) or c.get('domain')):
        raise ValueError('unexpected sample boundary')
    s = rows[n:]
    load = s[:, 10:14]
    feet = s[:, 44:56].reshape(-1, 4, 3)
    slip = contact_travel(load, feet)
    first_slip = first((slip > 10.).any(1))
    signature = np.r_[s[onset, 20:32], .08*s[onset, 32:44]]
    np.testing.assert_allclose(z['r_brake_signature'][0], signature, rtol=0, atol=2.e-7)
    selected = compare_signature(bank['signatures'], signature, z['r_distances'])
    h = float(z['r_heading'])
    travel = np.array([np.cos(h), np.sin(h)])*sign
    speed = s[:, 14:16]@travel
    distance = (s[:, 1:3]-s[0, 1:3])@travel
    position = z['write'][n:, 1]
    np.testing.assert_array_equal(position, np.arange(len(position)) >= switch)
    room = actuator_margin(z['write'][n:], s[:-1], ref['kp'], ref['kd'])
    saturated = room < 2.e-5
    flight = np.max(load, axis=1) < 1.
    gap = max((len(list(v)) for b, v in groupby(flight) if b), default=0)
    data = dict(name=c['name'], key=key, group=c['r_group'], phase=c['phase'], release=n,
                measured_ticks=len(s)-1, fault=str(z['fault']), speed=speed[0],
                target_mm=speed[0]*480, last_travel_mm=distance[-1]*1000, sharpest_loss_ticks=gap,
                first_slip_tick=first_slip,
                first_leg=NAMES[slip[first_slip].argmax()] if first_slip is not None else None,
                max_slip_mm=slip.max(), selection_tick=onset, position_tick=switch,
                saturated_force_ticks=saturated[:switch].any(1).sum(),
                saturated_position_ticks=saturated[switch:].any(1).sum(), **selected)
    data.update(final_contacts(z, n, ref))
    for t in [7, 16, 20, 35, 45, 50, 62, 84, 109, 120]:
        if t < len(s):
            data[f'slip_through_{t}_mm'] = slip[:t+1].max()
            data[f'speed_{t}'] = speed[t]
    series = []
    for t, sample in enumerate(s):
        rec = dict(name=c['name'], t=t, k=n+t, mode=('end' if t == len(room) else
                   ('position' if position[t] else 'force')), speed=speed[t], distance_mm=distance[t]*1000,
                   up_m_s=sample[16], z_mm=sample[3]*1000, roll_deg=sample[4], pitch_deg=sample[5],
                   yaw_offset_deg=sample[6]-np.rad2deg(h),
                   saturated=' '.join(JOINTS[i] for i in np.flatnonzero(saturated[t])) if t<len(room) else '')
        for i, name in enumerate(NAMES):
            rec[name+'_N'] = load[t, i]
            rec[name+'_height_mm'] = feet[t, i, 2]*1000
            rec[name+'_slip_mm'] = slip[t, i]
        series.append(rec)
    return data, series


def old_score(item, data, z):
    key, record, archive, i, history = item
    c = json.loads(str(z['case']))
    if key != c['key'] or not matches(c, record):
        raise ValueError('unmatched historical start')
    data['historical_pass'] = record['stand_and_brake_pass'] == 'True'
    if key == 'W':
        data.update(old_slip_mm=1000.*float(record['slip_m']),
                    old_net_deg=float(record['stand_cycle_net_deg']),
                    old_speed=float(record['initial_m_s']), old_travel_mm=1000.*float(record['distance_m']))
    else:
        sign = -1.
        h = float(archive['heading'][i])
        travel = sign*np.array([np.cos(h), np.sin(h)])
        body = archive['body'][:, i]
        data.update(old_slip_mm=float(record['slip_mm']), old_net_deg=float(record['cycle_net_deg']),
                    old_speed=archive['speed'][i], old_travel_mm=1000.*((body[-1, :2]-body[0, :2])@travel))
        slip = contact_travel(archive['loads'][:, i], archive['feet'][:, i])
        np.testing.assert_allclose(slip.max(), data['old_slip_mm'], atol=.001)
    if not data['fault']:
        data.update(distance_change(data['old_speed'], data['old_travel_mm']*.001,
                                    data['speed'], data['last_travel_mm']*.001))
    if archive is None:
        return
    if (archive['idle'][i], archive['source'][i], archive['command_phase'][i]) != (
            c['wait'], c['source'], c['phase']):
        raise ValueError('wrong release archive')
    release = z['rows'][c['n']]
    old = archive['body'][0, i]
    old_feet = archive['feet'][0, i]-old[:3]
    feet = release[44:56].reshape(4, 3)-release[1:4]
    data['release_leg_max_mm'] = np.linalg.norm(feet-old_feet, axis=1).max()*1000
    data['release_load_max_N'] = abs(release[10:14]-archive['loads'][0, i]).max()
    data['release_height_shift_mm'] = 1000*(release[3]-old[2])
    if history is None:
        return
    np.testing.assert_allclose(float(z['r_heading']), archive['heading'][i], atol=1.e-6)
    for t in (0, 96, 384, 720, 1440, 1452):
        p = z['rows'][t, 1:4]
        data[f'body_diff_{t}_mm'] = np.linalg.norm(p-history[t//2, :3])*1000
    yaw = Rotation.from_quat(old[[4, 5, 6, 3]]).as_euler('xyz', degrees=True)
    data['release_yaw_delta_deg'] = release[6]-yaw[2]
    data['release_pitch_delta_deg'] = release[5]-yaw[1]


def arm_contrast(reader):
    metrics = {v['name']:v for path in ('home1.csv','home2.csv','homePD-full.csv')
               for v in reader.read(reader.r/'home'/path)}
    press = ['home1-servo-S-000', *(f'homePD-servo-S-{i:03d}' for i in (1,2,3)),
             'home2-newpd-S-004','home1-servo-W-000','home2-newpd-W-000',
             'home2-newpd-W-120','home2-newpd-W-140']
    for servo_name in press:
        pinned = 'home1-pin-'+servo_name[-5:]
        a,b = (reader.results(x) for x in (servo_name, pinned))
        np.testing.assert_array_equal(a['r_base_table'],b['r_base_table'])
        ca,cb = map(lambda z:json.loads(str(z['case'])),(a,b))
        for attr in ('key','source','wait','half','phase','cmd','n','heading'):
            if ca.get(attr) != cb.get(attr):
                raise ValueError('not a paired release')
        if not ca.get('r_research_arm') or cb.get('r_research_arm'):
            raise ValueError('missing arm contrast')
        n = ca['n']
        av,bv = a['rows'][:n+1],b['rows'][:n+1]
        frozen = reader.results('full-R-RFixed-'+pinned[-5:])
        np.testing.assert_array_equal(a['mu'],b['mu'])
        np.testing.assert_array_equal(frozen['mu'],b['mu'])
        record = dict(servo=servo_name,pin=pinned,
                      sampled_forward_servo=ca['key']=='W' and bool(ca.get('r_research_samples')),
                      fixed_first_write_change=first((frozen['write']!=b['write']).any(1)),
                      fixed_first_state_change=first((frozen['rows']!=b['rows']).any(1)),
                      arm_at_settle_slide_diff_mm=1000.*abs(a['arm0'][0]-b['arm0'][0]),
                      arm_at_settle_max_rad=abs(a['arm0'][1:12]-b['arm0'][1:12]).max(),
                      initial_body_diff_mm=np.linalg.norm(av[0,1:4]-bv[0,1:4])*1000,
                      initial_load_diff_N=abs(av[0,10:14]-bv[0,10:14]).max(),
                      initial_leg_diff_rad=abs(av[0,20:32]-bv[0,20:32]).max(),
                      initial_rate_diff_rad_s=abs(av[0,32:44]-bv[0,32:44]).max(),
                      initial_tau_diff_Nm=abs(a['write'][0,7:]-b['write'][0,7:]).max(),
                      first_target_change=first((abs(a['r_target'][:n]-b['r_target'][:n])>1.e-6).any(1)),
                      first_motor_change=first((abs(a['write'][:n,7:]-b['write'][:n,7:])>1.e-6).any(1)),
                      release_body_diff_mm=np.linalg.norm(av[n,1:4]-bv[n,1:4])*1000)
        for kind, data in (('servo',a),('pin',b)):
            name = str(record[kind])
            for field in ('pass','speed_at_stop_m_s','slip_mm','stand_s','cycle_net_deg','fault'):
                record[kind+'_'+field] = metrics[name][field]
            record[kind+'_nearest'] = data['r_distances'].min()
            record[kind+'_idx'] = data['r_distances'].argmin()
        if ca['key']=='S':
            i = int(pinned[-3:])
            old = reader.data(reader.z/f'back-smooth/adopted/ramp-{i//4}.npz')
            for key, section, unit, factor in [('body',slice(1,4),'mm',1000.),
                                               ('loads',slice(10,14),'N',1.),
                                               ('joints',slice(20,32),'rad',1.),
                                               ('feet',slice(44,56),'mm',1000.)]:
                reference = old[key][:,i%4].reshape(221,-1)
                for kind, data in (('servo',a),('pin',b)):
                    actual = data['rows'][n:,section]
                    residual = abs(actual-reference[:,:actual.shape[1]])
                    record[f'{kind}_{key}_max_diff_{unit}'] = factor*residual.max()
        yield record


def entry_contrast(reader):
    """Separate W entry PD changes from the arm and paired sample changes."""
    metrics = {v['name']:v for path in ('home1.csv','home2.csv','regression/runs.csv')
               for v in reader.read(reader.r/'home'/path)}
    for suffix, folder in (('W-000','full'),('W-120','mid')):
        with np.load(reader.mark(reader.z/f'forward-precision/short-{folder}/motion.npz')) as old:
            xyz = old['state'][:727,0,:3].copy()
        for prefix in ('home2-oldpd','home1-servo','home2-newpd','home1-pin','full-R-RFixed'):
            name = prefix+'-'+suffix
            if name not in metrics:
                continue
            data = reader.results(name)
            c = json.loads(str(data['case']))
            if c['n'] != 1452:
                raise ValueError('unexpected W onset')
            xyz_err = np.linalg.norm(data['rows'][:1453:2,1:4]-xyz,axis=1)*1000.
            first_error = first(xyz_err>0.)
            command = data['write'][0]
            if command[0]!=1 or command[1]!=0:
                raise ValueError('unexpected leg control mode')
            out = dict(name=name,servo=bool(c.get('r_research_arm')),
                       inherited=bool(c.get('repair_home')),paired=bool(c.get('r_research_samples')),
                       first_changed_sample=None if first_error is None else first_error*2,
                       **{f'err_{t}_mm':xyz_err[t//2] for t in (0,2,6,96,1452)})
            for j, axis in enumerate(JOINTS):
                out[axis+'_Nm'] = command[7+JOINT[j]]
                out[axis+'_target'] = data['r_target'][0,j]
            for k in ('speed_at_stop_m_s','slip_mm','cycle_net_deg','stand_s','pass','fault'):
                out[k] = metrics[name][k]
            yield out


def save(out, path, records):
    if not records:
        raise ValueError('empty analysis')
    with (out/path).open('w',newline='') as stream:
        fields = list(dict.fromkeys(k for row in records for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=Path('workbench/evidence'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    records = Records(args.evidence)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    scores = {d['name']:d for d in records.read(records.r/'home/regression/runs.csv')}
    groups = {'W':0,'S':0}
    cases, series = [], []
    for item in records.reference():
        key = item[0]
        name = f'full-R-RFixed-{key}-{groups[key]:03d}'
        groups[key] += 1
        z = records.results(name)
        d, steps = analyze(z, records.bank[key], records.ref)
        if d['name'] != name:
            raise ValueError('stale job result')
        old_score(item, d, z)
        score = scores[name]
        if not d['fault']:
            np.testing.assert_allclose(d['max_slip_mm'],float(score['slip_mm']),atol=1.e-6)
            np.testing.assert_allclose(d['error_mm'],1000.*float(score['stop_error_m']),atol=1.e-6)
        for field in ('walk_pass','brake_pass','stand_s','cycle_net_deg','cycle_mean_deg','pass'):
            d[field] = score[field]
        cases.append(d)
        series.extend(steps)
    if groups != {'W':160,'S':5} or sum(row['historical_pass'] for row in cases)!=145:
        raise ValueError('missing historical comparisons')
    novel = []
    for key in groups:
        z = records.results(f'novel-R-RFixed-{key}-000')
        d, steps = analyze(z,records.bank[key],records.ref)
        novel.append(d)
        series.extend(steps)
    save(out,'arm.csv',list(arm_contrast(records)))
    save(out,'entry.csv',list(entry_contrast(records)))
    save(out,'straight.csv',cases)
    save(out,'novel.csv',novel)
    save(out,'100hz.csv',series)
    save(out,'inputs.csv',[dict(file=str(p),sha256=sha256(p.read_bytes()).hexdigest())
                           for p in sorted(records.used)])
    print(groups, len(novel), len(series), len(records.used))


if __name__ == '__main__':
    main()
