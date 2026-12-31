"""Replay the writer, segment and measured command boundaries of a D100 task."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_repair_pivot import length, write_csv


def load_trace(path):
    with path.open() as stream:
        info = json.loads(next(stream))['setup']
        rows = [json.loads(line) for line in stream]
    if info['shape'] != [4096,4,.02,12] or not rows:
        raise ValueError('empty trace or changed MPPI scope')
    if [row['tick'] for row in rows] != list(range(len(rows))):
        raise ValueError('tick gap')
    if any(row['writes']>1 or row['calls']>1 for row in rows):
        raise ValueError('more than one motor write or controller call')
    for key in ('time','ms','cmd'):
        if not np.isfinite([r[key] for r in rows]).all():
            raise ValueError('nonfinite '+key)
    for key in ('time','submits','accepted','rejected'):
        if np.any(np.diff([r[key] for r in rows])<0):
            raise ValueError('reversed counter '+key)
    for r in rows:
        if r['accepted']+r['rejected']>r['submits'] or r['source']>r['tick']:
            raise ValueError('invalid solver receipt')
        if not info['enabled'] and (r['output']>0 or r['request']):
            raise ValueError('Home disabled but emitted a gait')
    return info, rows


def owner(row):
    if row['writes'] != 1:
        return 'No write'
    if row['calls']:
        return 'MPC'
    if row['phase'] in ('entry','travel','brake'):
        return 'Home'
    return 'Other'


def phase(row):
    if owner(row) == 'Home':
        return row['phase']
    return row['stage']


def operating_group(row):
    return owner(row), phase(row), row['request'], row['segment'], bool(np.any(row['cmd'])), row['fault']


def intervals(path, rows):
    for key, group in groupby(rows,key=operating_group):
        writer,status,request,segment,commanded,fault = key
        items = list(group)
        start,end = items[0],items[-1]
        duration = np.array([r['ms'] for r in items])
        previous = rows[start['tick']-1] if start['tick']>0 else {}
        def count(key):
            return end[key]-previous.get(key,0)
        yield dict(trace=path.stem, start=start['tick'], end=end['tick'], writer=writer, phase=status,
                   request=request, segment=segment, commanded=commanded, first_cmd=start['cmd'],
                   fault=fault, reason=end['reason'], home_ticks=end['output'],
                   seconds=len(items)/100., first_ms=duration[0], p50_ms=np.median(duration),
                   p95_ms=np.percentile(duration,95), peak_ms=duration.max(),
                   over10=int((duration>10.).sum()), max_run=length(duration>10.),
                   wall_control_ms=duration.sum(), submits=count('submits'), receipts=count('accepted'),
                   rejected=count('rejected'), recovery_ticks=sum(bool(r['recovery']) for r in items))


def solved_contacts(s, tick):
    if 'foot_ids' not in s or s['contact'] is None:
        return np.empty((0,4,3))
    ids = np.asarray(s['foot_ids'],dtype=int)
    history = s['contact_history']
    if len(history) not in (1,2,3) or [p['tick'] for p in history]!=list(range(tick+1-len(history),tick+1)):
        raise ValueError('contact readback tick gap')
    values = np.asarray([p['forces'] for p in history])
    if (ids.shape!=(4,) or len(set(ids))<4 or ids.min()<0 or values.shape!=(len(history),4,3)
            or not np.isfinite(values).all()):
        raise ValueError('invalid foot history')
    np.testing.assert_array_equal(values[-1],np.asarray(s['contact'])[ids])
    return values


def contact_rows(path, rows):
    """Net forces from completed physics, distinct from the requested support."""
    for r in rows:
        s = r.get('snapshot')
        if not s or 'foot_ids' not in s:
            continue
        q = np.asarray(s['qpos']).reshape(-1)
        links = np.asarray(s['foot_pos']).reshape(4,3)
        quat = np.asarray(s['foot_quat']).reshape(4,4)
        feet = links+Rotation.from_quat(quat[:,[1,2,3,0]]).apply([-.002,0.,0.])
        local = Rotation.from_quat(q[[4,5,6,3]]).inv().apply(feet-q[:3])
        f = solved_contacts(s,r['tick'])
        for i,leg in enumerate(('FL','FR','RL','RR')):
            yield dict(trace=path.stem, tick=r['tick'], request=r['request'], segment=r['segment'],
                       leg=leg, link=s['foot_ids'][i], x_mm=1000.*feet[i,0], y_mm=1000.*feet[i,1],
                       z_mm=1000.*feet[i,2], body_x_mm=1000.*local[i,0], body_y_mm=1000.*local[i,1],
                       body_z_mm=1000.*local[i,2], reads=len(f),
                       previous2_n=f[-3,i,2] if len(f)>=3 else None,
                       previous1_n=f[-2,i,2] if len(f)>=2 else None,
                       current_n=f[-1,i,2] if len(f) else None)


def captured_turn(path, info, row):
    """Export measured entry data for a new comparison, never substitute run39."""
    s = row['snapshot']
    contacts = solved_contacts(s,row['tick'])
    if (len(contacts)!=3 or contacts[:,:,2].min()<=5. or s.get('last_mode')!='position'
            or s['last'] is None or s['standing'] is None
            or s['pending'] or row['fault'] or row['recovery']):
        raise ValueError('turn did not begin in a complete, supported control history')
    indices = np.asarray(s['legs'],dtype=int)
    qpos, dq = np.asarray(s['qpos']).ravel(), np.asarray(s['dq']).ravel()
    if (len(qpos)!=len(dq)+1 or len(set(indices))!=12 or min(indices)<6 or max(indices)>=len(dq)
            or np.asarray(s['last']).size!=12):
        raise ValueError('unexpected entry state or motor order')
    quat = np.asarray(s['foot_quat']).reshape(4,4)
    feet = np.asarray(s['foot_pos']).reshape(4,3) + Rotation.from_quat(
        quat[:,[1,2,3,0]]).apply([-.002,0.,0.])
    rotation = Rotation.from_quat(qpos[[4,5,6,3]])
    j = indices.reshape(4,3).T.ravel()
    values = dict(pos=qpos[:3], quat_wxyz=qpos[3:7], rpy=rotation.as_euler('xyz'), qpos=qpos, dq_full=dq,
                  q=qpos[j+1], dq=dq[j], indices=indices, q_leg_major=qpos[indices+1],
                  feet=feet, feet_body=rotation.inv().apply(feet-qpos[:3]),
                  loads=contacts[-1,:,2], contact_history=contacts, arm=row['arm'],
                  leg_target=np.asarray(s['last']).ravel(), standing=s['standing'],
                  command=row['cmd'], rng=np.asarray(s['rng'],dtype=np.uint32),
                  warm_start=[] if s['mean'] is None else s['mean'], seed=s['seed'])
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError('nonfinite entry snapshot')
    return dict(**values, exact_dynamic_state=False, segment=row['segment'] or '',
                request=row['request'] or '', tick=row['tick'], home_enabled=info['enabled'],
                trace=path.name, source_sha256=sha256(path.read_bytes()).hexdigest(),
                provenance=json.dumps(info,sort_keys=True))


def snapshots(path, rows):
    for r in rows:
        if 'snapshot' not in r:
            continue
        s = r['snapshot']
        q = np.array(s['qpos']).reshape(-1)
        dq = np.array(s['dq']).reshape(-1)
        if (len(q)!=len(dq)+1 or len(s['legs'])!=12 or not np.isfinite(q).all()
                or not np.isfinite(dq).all()):
            raise ValueError('unexpected floating base layout')
        f = solved_contacts(s,r['tick'])
        rpy = Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz',degrees=True)
        yield dict(trace=path.stem, tick=r['tick'], stage=r['before'], request=r['request'],
                   segment=r['segment'], arm_home=r['arm_home'], cmd=r['cmd'], x_m=q[0],y_m=q[1],
                   z_m=q[2],roll=rpy[0],pitch=rpy[1],yaw=rpy[2],last_mode=s['last_mode'],
                   max_leg_speed=abs(dq[np.asarray(s['legs'])]).max(),contact_read=s['contact'] is not None,
                   last_read=s['last'] is not None, seed=s['seed'], pending=s['pending'],
                   warm_start=s['mean'] is not None, contact_samples=len(f),
                   min_force_n=f[:,:,2].min() if len(f) else None, last_solve=s.get('last_solve'),
                   sim_time=s.get('sim_time'), held=s.get('held') is not None)


def summary(path, info, rows):
    start = next((i for i,r in enumerate(rows) if r['request'] in ('cw','ccw')), None)
    active = [] if start is None else rows[start:]
    first_output = next((r['tick'] for r in active if owner(r)=='Home' and r['output']>0),None)
    end = next((r['tick'] for r in active if owner(r)=='MPC' and r['reason']=='stand'),None)
    residual = next((r['tick'] for r in active if end is not None and r['tick']>=end
                     and owner(r)=='MPC' and abs(r['target'])>1.e-6),None)
    last = rows[-1]
    return dict(trace=path.stem, home=info['enabled'], ticks=len(rows),
                home_writes=sum(owner(r)=='Home' and r['output']>0 for r in rows),
                entry_writes=sum(owner(r)=='Home' and r['phase']=='entry' for r in rows),
                mpc_writes=sum(owner(r)=='MPC' for r in rows), no_write=sum(not r['writes'] for r in rows),
                other_writes=sum(owner(r)=='Other' for r in rows), submits=last['submits'],
                receipts=last['accepted'], rejected=last['rejected'], first_pivot=start, first_output=first_output,
                home_end=end, residual=residual, recovery_ticks=sum(bool(r['recovery']) for r in rows),
                fault=next((r['fault'] for r in rows if r['fault']),''), sha256=sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--capture',type=int,help='save a specific turn snapshot from one trace')
    args = parser.parse_args()
    if args.capture is not None and (args.capture<0 or len(args.traces)!=1):
        parser.error('select a single trace and a nonnegative control tick')
    totals, windows, states, contacts = [], [], [], []
    for path in args.traces:
        info, rows = load_trace(path)
        totals.append(summary(path,info,rows))
        windows.extend(intervals(path,rows))
        states.extend(snapshots(path,rows))
        contacts.extend(contact_rows(path,rows))
        print(totals[-1])
    args.out.mkdir(exist_ok=True,parents=True)
    if args.capture is not None:
        if args.capture>=len(rows) or 'snapshot' not in rows[args.capture]:
            parser.error('selected control tick has no snapshot')
        row = rows[args.capture]
        if abs(row['cmd'][0])+abs(row['cmd'][1])>1e-6 or abs(row['cmd'][2])<1e-6:
            parser.error('selected control tick is not a turn')
        capture = captured_turn(path,info,row)
        np.savez_compressed(args.out/f'{path.stem}-k{args.capture}.npz',**capture)
    write_csv(args.out/'task_summary.csv',totals)
    write_csv(args.out/'task_intervals.csv',windows)
    write_csv(args.out/'task_snapshots.csv',states)
    write_csv(args.out/'task_contacts.csv',contacts)


if __name__=='__main__':
    main()
