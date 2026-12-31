"""Audit the post-scan automatic pivot and separate refusal, motion and brake."""
from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def first(mask):
    hit = np.flatnonzero(mask)
    return int(hit[0]) if len(hit) else None


def length(mask):
    delta = np.diff(np.r_[0, mask, 0].astype(int))
    return int(np.max(np.flatnonzero(delta == -1)-np.flatnonzero(delta == 1), initial=0))


def timing(a, i, stream='walk'):
    if not len(i):
        return {}
    if stream=='bench':
        costs = a['bench_ms'][i]
    else:
        costs = (a['ctrl_ms']+a['contact_ms'])[i]
        if stream=='sim':
            costs = costs+a['physics_ms'][i]+a['arm_ms'][i]
    return dict(stream=stream, samples=len(costs), p50=np.median(costs), p95=np.percentile(costs, 95),
                peak=max(costs), over=int(np.sum(costs > 10)), consecutive=length(costs > 10),
                total=sum(costs), first=costs[0])


def read(path, initial):
    with np.load(path, allow_pickle=False) as npz:
        a = dict(npz)
    k = len(a['out'])
    if not k or not np.array_equal(a['tick'], np.arange(k+1)) or not np.all(a['writes'] == 1):
        raise ValueError(f'{path}: missing states or writer conflict')
    for key in ('q', 'pos', 'rpy', 'feet', 'loads', 'vel', 'omega', 'dq', 'stand'):
        if len(a[key]) != k+1 or not np.isfinite(a[key]).all():
            raise ValueError(f'{path}: invalid state series {key}')
    for key in ('out', 'requested', 'ctrl_ms', 'contact_ms', 'writes', 'yaw_target', 'target_z'):
        if len(a[key]) != k or not np.isfinite(a[key]).all():
            raise ValueError(f'{path}: invalid action series {key}')
    if not np.array_equal(np.diff(a['owner_calls'], prepend=0), a['writer']=='MPC'):
        raise ValueError(f'{path}: inconsistent ownership')
    if np.any(np.diff(a['submits'])<0) or np.any(np.diff(a['receives'])<0):
        raise ValueError(f'{path}: solver counters regressed')
    for name in ('q', 'pos', 'feet'):
        np.testing.assert_allclose(a[name][0], initial[name], atol=2e-6)
    motion, begin, release = [int(a[key]) for key in ('motion', 'begin', 'release')]
    intent = np.zeros(k)
    intent[int(a['delay']):release if release >= 0 else k] = -.15
    if str(a['path']) == 'handoff':
        diff = np.deg2rad(-18.16-a['rpy'][:-1, 2])
        yaw = np.arctan2(np.sin(diff), np.cos(diff))
        intent = np.sign(yaw)*np.clip(.8*abs(yaw), .055, .15)
        hold = first(abs(yaw)<=.085)
        if hold is not None:
            intent[hold:] = 0.
        brake = first(abs(yaw)<=.677)
        if int(a['tail']) != (-1 if hold is None else hold) or release != (-1 if brake is None else brake):
            raise ValueError(f'{path}: erroneous feedback release')
    if not np.allclose(a['requested'], intent, atol=1e-10, rtol=0):
        raise ValueError(f'{path}: wrong external request')
    if 'accepted_count' in a:
        for key in ('accepted_count', 'no_finite'):
            if np.any(np.diff(a[key])<0):
                raise ValueError(f'{path}: {key} count regressed')
        if (np.any(a['accepted_count']+a['no_finite']>a['submits'])
                or np.any((a['accepted_count']>0) & ~np.isfinite(a['cost']))):
            raise ValueError(f'{path}: invalid MPPI receipt')
    if 'frame_tick' in a:
        if not np.array_equal(a['frame_tick'], np.arange(0, k+1, 4)):
            raise ValueError(f'{path}: wrong 25 Hz frames')
        base = list(a['links']).index('base')
        np.testing.assert_allclose(a['link_pos'][:, base], a['pos'][::4], atol=1e-5)
    if release >= 0 and str(a['path'])=='repair' and (begin < 0 or release-begin != motion):
        raise ValueError(f'{path}: release time differs from registered motion')
    if str(a['path']) not in ('repair','handoff') and k != 250 and not str(a['fault']):
        raise ValueError(f'{path}: incomplete baseline')
    return a


def replants(path, a):
    """Align motor k to measured state k. The 70th reference tick precedes lift."""
    legs = a['entry_leg']
    steps = a['entry_steps']
    for n in np.unique(steps[steps>0]):
        ix = np.flatnonzero((steps==n) & (legs>=0))
        if not len(ix):
            continue
        i, j = ix[0], ix[-1]
        leg = int(legs[i])
        support = np.arange(4) != leg
        p = a['feet'][ix]
        f = a['loads'][ix]
        speed = np.linalg.norm(a['vel'][ix], axis=1)
        ready = ((np.ptp(p[:, support, 2], axis=1)<.01) & (f[:, support].min(1)>5.)
                 & (f[:, support].sum(1)>=.90*f.sum(1)))
        lift = first(a['entry_age'][ix]>70)
        slip = np.linalg.norm(p[:, support]-p[0, support], axis=2)
        yield dict(name=path.stem, number=n, leg=('FL','FR','RL','RR')[leg],
                   start=i, end=j, lift=None if lift is None else i+lift, min_load=f[:, support].min(),
                   min_margin_mm=a['entry_margin'][ix].min()*1000, max_slip_mm=slip.max()*1000,
                   max_speed=speed.max(), triplet=bool(lift is not None and lift>=2 and ready[lift-2:lift+1].all()),
                   minimum_contacts=int((f>5.).sum(1).min()))


def timeline(path, a):
    """The readback immediately before tick k is paired with the action at k."""
    state = ('loads',)
    action = ('target_z','confirmed','shares','observed')
    legs = ('FL','FR','RL','RR')
    n = len(a['out'])
    for k in range(n+1):
        result = dict(name=path.stem, tick=k, z_mm=a['pos'][k,2]*1000, roll=a['rpy'][k,0],
                      pitch=a['rpy'][k,1], yaw=a['rpy'][k,2], stand=int(a['stand'][k]),
                      fault=str(a['fault']) if k==n else '')
        for field in ('phase','pose','writer','kind','requested','yaw_target','shaped','submits',
                      'receives','accepted_count','no_finite','source_tick','cost','ctrl_ms','contact_ms'):
            result[field] = a[field][k] if k<n and field in a else None
        for field in state+action:
            available = k>0 if field in state else k<n
            for index, leg in enumerate(legs):
                result[field+'_'+leg] = a[field][k,index] if available else None
        yield result


def summarize(path, a):
    k = len(a['out'])
    motion, begin, release, blocked = [int(a[key]) for key in ('motion', 'begin', 'release', 'blocked')]
    tag = path.stem[6:].rsplit('-', 2)[0]
    name = str(a['path'])
    tail = int(a.get('tail', release))
    actions = list(replants(path, a))
    ready = all(r['triplet'] and r['minimum_contacts']>=3 and r['min_load']>5
                and r['min_margin_mm']>=10 and r['max_slip_mm']<=10 for r in actions)
    tilt = abs(a['rpy'][:, :2])
    pos = a['pos']
    yaw = np.unwrap(np.deg2rad(a['rpy'][:, 2]))
    heading = np.rad2deg(yaw-yaw[0])
    reason = first(a['reason'] != '')
    hold = name in ('hold', 'reject')
    contact = (a['loads'][1:] > 5.)
    maximum = np.max(tilt, axis=1)
    good = not str(a['fault']) and max(maximum) <= 10 and not np.any(a['recovery'])
    entry_end = min(k, begin if begin >= 0 else blocked if blocked >= 0 else k)
    entry_start = first(a['entry_steps'] > 0)
    sweep = angle = 0.
    if entry_start is not None and entry_end >= entry_start:
        segment = slice(entry_start, entry_end+1)
        sweep = float(np.linalg.norm(pos[segment]-pos[entry_start], axis=1).max())
        rot = Rotation.from_euler('xyz', a['rpy'][segment], degrees=True)
        angle = float((rot[0].inv()*rot).magnitude().max())
    q = json.loads(str(a['pins']))
    force = a['kind']=='force'
    age = np.arange(k)-a['source_tick']
    owners = np.flatnonzero(a['writer'][1:]!=a['writer'][:-1])+1
    result = dict(name=path.stem, tag=tag, path=name, seed=int(a['seed']), ticks=k,
                  mu=float(a['mu'][0]), motion=motion, first_mpc=int(a['first']),
                  first_force=first(a['kind']=='force'), first_request=first(a['requested'] != 0),
                  begin=begin, release=release, tail=tail, blocked=blocked, reason_tick=reason,
                  reason='' if reason is None else str(a['reason'][reason]), fault=str(a['fault']),
                  recovery=int(np.sum(np.diff(a['recovery'].astype(int), prepend=0)>0)),
                  max_roll=tilt[:, 0].max(), max_pitch=tilt[:, 1].max(),
                  first_tilt=first(maximum>10), min_z_mm=pos[:, 2].min()*1000.,
                  yaw_total_deg=heading[-1], first_zero_left_rear=first((a['loads'][:, 2]<=1.)&(a['tick']>0)),
                  minimum_contacts=int(contact.sum(axis=1).min()), home_outputs=int(a['home_outputs'].max()),
                  entry_count=int(a['entry_steps'].max()), max_entry_ms=a['search_ms'].max(),
                  all_tripods=bool(ready and actions), under_10s=bool(0<=begin<1000),
                  first_entry_ms=None if entry_start is None else a['ctrl_ms'][entry_start],
                  first_home_brake=first(a['phase']=='brake'),
                  first_after_home=first((a['writer']=='MPC')&(a['home_outputs']>0)),
                  sweep_mm=sweep*1000, sweep_angle_rad=angle,
                  mpc_submits=int(a['submits'][-1]), mpc_received=int(a['receives'][-1]),
                  first_accepted=first(a.get('accepted_count', a['receives'])>0),
                  first_rejected_cost=first(a['no_finite']>0) if 'no_finite' in a else None,
                  mpc_accepts=int(a['accepted_count'][-1]) if 'accepted_count' in a else None,
                  nonfinite=int(a['no_finite'][-1]) if 'no_finite' in a else None,
                  older_source_force_ticks=int(np.sum(force & (age>0))),
                  force_without_receipt=int(np.sum(force & (a['source_tick']<0))),
                  force_max_age=int(np.max(age[force & (a['source_tick']>=0)], initial=0)),
                  owner_changes=len(owners),
                  switch_max_ms=np.max((a['ctrl_ms']+a['contact_ms'])[owners], initial=0.),
                  warm_contact_ms=float(a.get('warm_contact_ms', np.nan)),
                  preparation_ms=float(a.get('prep_ms', np.nan)), wall_ms=float(a.get('wall_ms', np.nan)),
                  critical_ms=None if reason is None else a['ctrl_ms'][reason],
                  stand100=bool(k>=100 and a['stand'][-100:].all()),
                  hold250=bool(hold and good and k==250 and contact.all()
                               and a['planted'][-100:].all() and np.all(a['yaw_target']==0.)
                               and not np.any(a['home_outputs']) and not a['submits'][-1]
                               and (name=='hold' or blocked >= 0)),
                  entered=bool(begin >= 0 and a['stand'][begin] and sweep<=.03 and angle<=.05 and ready),
                  origin_xy_mm=None, cruise_rad_s=None, tracking=False, target_deg=None,
                  pivot_deg=None, brake_mm=None, brake_ok=False, passed=False,
                  residual_stop_mm=None, residual_error_deg=None, handoff_ok=False,
                  residual_rad_s=None, residual_tracking=None, residual_brake_ok=False,
                  measured_stand50=bool(k>=50 and a['planted'][-50:].all() and
                                        np.all(a['pose'][-50:]=='stand') and np.all(a['writer'][-50:]=='MPC')),
                  first_stand_after_release=None, last_stand_miss=None,
                  sha256=sha256(path.read_bytes()).hexdigest(), code=q['go2_repair_pivot_control.py'])
    if tail >= 0:
        standing = first(a['stand'][tail:])
        miss = np.flatnonzero(~a['stand'][tail:])
        result.update(first_stand_after_release=None if standing is None else tail+standing,
                      last_stand_miss=None if not len(miss) else tail+miss[-1])
    if begin >= 0:
        xy = pos[:, :2]
        stop = release if release >= 0 else k
        result.update(origin_xy_mm=np.linalg.norm(xy[begin:stop+1]-xy[begin], axis=1).max()*1000,
                      pivot_deg=heading[stop]-heading[begin], target_deg=-np.rad2deg(.15*(stop-begin)*.01))
        if stop-begin>100:
            rate = (yaw[stop]-yaw[begin+100])/((stop-begin-100)*.01)
            result.update(cruise_rad_s=rate, tracking=bool(.9<=rate/-.15<=1.1))
    if release >= 0:
        stop = int(a['first']) if int(a['first'])>=0 else k
        drift = np.linalg.norm(pos[release:stop+1, :2]-pos[release, :2], axis=1).max()
        result.update(brake_mm=drift*1000, brake_ok=bool(drift<=.01 and
                      ((name=='repair' and k==release+220 and result['stand100'])
                       or (name=='handoff' and stop<k and a['stand'][stop]))))
    if name=='handoff' and tail>=0:
        drift = np.linalg.norm(pos[tail:, :2]-pos[tail, :2], axis=1).max()
        error = a['rpy'][-1,2]+18.16
        st = int(a['first'])
        if st>=0 and tail-st>100:
            rate = (yaw[tail]-yaw[st+100])/((tail-st-100)*.01)
            target = a['requested'][st+100:tail].mean()
            result.update(residual_rad_s=rate, residual_tracking=bool(abs(target)>1e-5 and .9<=rate/target<=1.1))
        result.update(residual_stop_mm=drift*1000, residual_error_deg=error,
                      residual_brake_ok=bool(drift<=.01 and result['stand100'] and k==tail+220),
                      handoff_ok=bool(good and blocked<0 and result['under_10s'] and result['entered']
                                      and result['tracking'] and result['brake_ok'] and result['stand100']
                                      and k==tail+220 and abs(np.deg2rad(error))<=.085 and drift<=.01))
    result['passed'] = bool(name=='repair' and good and blocked < 0 and result['entered'] and result['under_10s']
                            and result['tracking'] and result['brake_ok'] and result['pivot_deg'] < 0
                            and not a['submits'][-1])
    return result


def times(row, data):
    n = len(data['out'])
    index = np.arange(n)
    spans = {'all': index, 'start': index[:1], 'entry': index[data['phase']=='entry'],
             'move': index[data['phase']=='travel'], 'brake': index[data['phase']=='brake']}
    if row['tail'] >= 0:
        spans['end'] = index[row['tail']:]
    for label, at in (('switch',row['first_after_home']),('residual',row['first_mpc']),
                      ('force',row['first_force']),('first_home',row['begin'])):
        if at is not None and at>=0:
            spans[label] = index[at:at+1]
    streams = ('walk','sim','bench') if 'bench_ms' in data else ('walk',)
    return [dict(name=row['name'], phase=key, **timing(data, items, stream))
            for key, items in spans.items() if len(items) for stream in streams]


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def check_pairs(rows):
    for entry in rows.values():
        if len(entry) < 2:
            continue
        a = next(iter(entry.values()))
        for b in entry.values():
            for key in ('pos', 'q', 'dq', 'vel', 'rpy', 'feet', 'preload', 'mu'):
                np.testing.assert_array_equal(a[key] if key in ('preload','mu') else a[key][0],
                                              b[key] if key in ('preload','mu') else b[key][0])
            for key in ('rng','warm_start'):
                if key in a:
                    np.testing.assert_array_equal(a[key], b[key])
        for left, right in (('gated','delayed'),('reject','hold')):
            if left in entry and right in entry:
                for key in ('yaw_target', 'kind', 'out', 'q', 'pos', 'feet', 'loads', 'target_z', 'cost'):
                    np.testing.assert_array_equal(entry[left][key], entry[right][key])
        if 'repair' in entry and 'handoff' in entry:
            a, b = entry['repair'], entry['handoff']
            until = min(len(a['out']), len(b['out']), *[int(r['release']) for r in (a,b)
                                                       if int(r['release'])>=0])
            for key in ('yaw_target','kind','out','q','pos','feet','loads','requested'):
                np.testing.assert_array_equal(a[key][:until], b[key][:until])


def reference_check(path, data, root):
    source = root/f'pivot-{int(data["seed"])}-{data["path"]}.npz'
    if not source.exists():
        return None
    # The original run records the last successful cost. Compare NaN only
    # at matching positions where neither run has a committed solution yet.
    with np.load(source, allow_pickle=False) as old:
        fields = [k for k in old.files if k not in ('solve_ms','ctrl_ms','pins')]
        for name in fields:
            np.testing.assert_array_equal(data[name],old[name],err_msg=f'{path} differs in {name}')
    return dict(name=path.stem,reference=source.name,reference_sha=sha256(source.read_bytes()).hexdigest(),
                matched=len(fields),columns=' '.join(fields))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--snapshot', type=Path, required=True)
    ap.add_argument('--tag')
    ap.add_argument('--reference',type=Path,help='Historical nominal NPZ directory for exact replay checks')
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    initial = dict(np.load(args.snapshot, allow_pickle=False))
    expected = sha256(args.snapshot.read_bytes()).hexdigest()
    rows, metrics, groups, lifts, matches = [], [], {}, [], []
    for f in sorted(args.root.glob('pivot-*.npz')):
        if args.tag and not f.name.startswith('pivot-'+args.tag+'-'):
            continue
        data = read(f, initial)
        if json.loads(str(data['pins']))['snapshot.npz'] != expected:
            raise ValueError(f'{f}: snapshot input mismatch')
        row = summarize(f, data)
        if args.reference and np.allclose(data['mu'],.8):
            comparison = reference_check(f,data,args.reference)
            if comparison:
                matches.append(comparison)
        rows.append(row)
        lifts.extend(replants(f, data))
        metrics.extend(times(row, data))
        groups.setdefault((row['tag'], row['seed']), {})[row['path']] = data
        print(row['name'], 'entered', row['begin'], 'stopped', row['release'],
              'result', row['passed'], 'hold', row['hold250'], row['fault'], row['reason'])
    if not rows:
        raise ValueError('No matching trials')
    check_pairs(groups)
    write_csv(args.out/'pivot_summary.csv', rows)
    write_csv(args.out/'pivot_timing.csv', metrics)
    write_csv(args.out/'pivot_replants.csv', lifts)
    write_csv(args.out/'pivot_replay.csv', matches)
    with gzip.open(args.out/'pivot_timeline.csv.gz', 'wt', newline='') as stream:
        writer = None
        for (tag, seed), group in groups.items():
            for data in group.values():
                name = f'pivot-{tag}-{seed}-{data["path"]}'
                for record in timeline(Path(name), data):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)


if __name__ == '__main__':
    main()
