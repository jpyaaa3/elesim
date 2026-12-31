"""Inspect residual MPC tracking, stopping, and loaded-pose return separately."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .go2_repair_pivot import read, summarize, first, timing, write_csv


def compare(base, path, a):
    row = summarize(path,a)
    start = int(a['first'])
    stop = int(a['tail'])
    shared = min(len(base['out']),len(a['out']),first(base['kind']=='force'))
    for field in ('q','dq','feet','loads','pos','rpy','out','requested','kind','writer'):
        np.testing.assert_array_equal(a[field][:shared],base[field][:shared])
    for field in ('rng','warm_start','preload','mu'):
        np.testing.assert_array_equal(a[field],base[field])
    common = min(len(base['out']),len(a['out']))
    changed = first(np.any(a['out'][:common]!=base['out'][:common],axis=1))
    switches = np.flatnonzero(a['writer'][1:]!=a['writer'][:-1])+1
    pins = json.loads(str(a['pins']))
    result = dict(name=path.stem, strategy=pins.get('strategy','baseline' if row['tag']=='dev2' else row['tag']),
                  seed=row['seed'], start=start, stop=stop, first_change=changed, first_force=row['first_force'],
                  switches=' '.join(map(str,switches)), max_switch_ms=row['switch_max_ms'],
                  max_roll=row['max_roll'], max_pitch=row['max_pitch'],
                  submissions=row['mpc_submits'], receipts=row['mpc_accepts'], nonfinite=row['nonfinite'],
                  fault=row['fault'], recovery=row['recovery'], blocked=row['blocked'],
                  rate=row['residual_rad_s'], commanded=None, tracking_pct=None, move_peak_mm=None,
                  first_50mm=None, release_error_deg=None, brake_yaw_deg=None, final_error_deg=None,
                  brake_mm=row['residual_stop_mm'], brake_first_over=None, home_ticks=0, home100=False,
                  stand50=row['measured_stand50'], last_miss=row['last_stand_miss'], correct=False,
                  sha256=row['sha256'], code=pins.get('go2_repair_pivot_residual.py',row['code']))
    if start < 0 or stop < start+101:
        return result
    travel = 1000.*np.linalg.norm(a['pos'][start:stop+1,:2]-a['pos'][start,:2],axis=1)
    brake = 1000.*np.linalg.norm(a['pos'][stop:,:2]-a['pos'][stop,:2],axis=1)
    over = first(brake>10.)
    outside = first(travel>50.)
    command = a['requested'][start+100:stop].mean()
    release_error = a['rpy'][stop,2]+18.16
    final_error = row['residual_error_deg']
    result.update(commanded=command,tracking_pct=100.*row['residual_rad_s']/command,
                  move_peak_mm=travel.max(), first_50mm=None if outside is None else start+outside,
                  release_error_deg=release_error, brake_yaw_deg=final_error-release_error,
                  final_error_deg=final_error, brake_first_over=None if over is None else stop+over,
                  home100=row['stand100'],home_ticks=int(a['stand'][-100:].sum()),
                  correct=bool(row['handoff_ok'] and row['residual_tracking'] and not row['nonfinite']))
    return result


def release(row,a):
    k = row['stop']
    if k < 0:
        return None
    radius = 1.e3*np.linalg.norm(a['pos'][k:,:2]-a['pos'][k,:2],axis=1)
    transfer = first(a['writer'][k:]=='Home')
    n = len(radius)-1 if transfer is None else transfer
    return dict(name=row['name'], stop=k, speed_m_s=np.linalg.norm(a['vel'][k,:2]),
                angular_velocity_body_z_rad_s=a['omega'][k,2], transfer=None if transfer is None else n+k,
                mpc_max_mm=radius[:n+1].max(), mpc_peak=k+radius[:n+1].argmax(),
                at_transfer_mm=None if transfer is None else radius[n],
                after_max_mm=None if transfer is None else radius[n:].max(),
                after_peak=None if transfer is None else k+n+radius[n:].argmax(),
                final_mm=radius[-1], brake_first_over=row['brake_first_over'],
                first_over_owner=None if row['brake_first_over'] is None
                else str(a['writer'][max(0,row['brake_first_over']-1)]))


def compute(row,a):
    """Use equal-duration windows so a shorter turn cannot hide a slow step."""
    start,stop = row['start'],row['stop']
    if start<0 or stop<start+250 or len(a['out'])!=stop+220:
        return
    spans = [('motion_250',start,250),('stop_220',stop,220)]
    for tick in map(int,row['switches'].split()):
        spans.append(('first_'+str(a['writer'][tick]),tick,1))
    for label,first_tick,n in spans:
        ix = np.arange(first_tick,first_tick+n)
        for stream in ('walk','sim','bench'):
            yield dict(name=row['name'],phase=label,start=first_tick,**timing(a,ix,stream))


def check_return_pair(left,right):
    """A braking-only variant must share both the drive and the initial catch."""
    tail = int(left['tail'])
    if tail<0 or tail!=int(right['tail']):
        raise ValueError('different release')
    for name in ['rng','warm_start','preload','mu']:
        np.testing.assert_array_equal(left[name],right[name])
    returns = [first(a['writer'][tail:]=='Home') for a in (left,right)]
    if returns[0] is None or returns[0]!=returns[1]:
        raise ValueError('missing matched load transfer')
    until = tail+returns[0]+1
    for name in ('q','dq','feet','loads','pos','rpy','out','requested','kind','writer','target_z'):
        np.testing.assert_array_equal(left[name][:until],right[name][:until])
    common = min(len(left['out']),len(right['out']))
    return first(np.any(left['out'][:common]!=right['out'][:common],axis=1))


def turn_windows(row,a,previous):
    """Split the existing tracking window at the first Pilot rate reduction."""
    start,stop = row['start']+100,row['stop']
    if row['start']<0 or stop<=start:
        return
    requests = a['requested']
    slowed = first(abs(requests[start:stop])<.15-1.e-9)
    cut = stop if slowed is None else start+slowed
    reference,change = '',None
    if previous is not None:
        reference,left = previous
        common = min(len(left),len(a['out']))
        change = first(np.any(left[:common]!=a['out'][:common],axis=1))
    for label,i,j in [('cruise',start,cut),('slowing',cut,stop)]:
        if j<=i:
            continue
        cmd = requests[i:j].mean()
        yaw = np.unwrap(np.deg2rad(a['rpy'][i:j+1,2]))
        rate = (yaw[-1]-yaw[0])/((j-i)*.01)
        yield dict(name=row['name'],phase=label,start=i,end_exclusive=j,requested=cmd,
                   actual=rate,pct=100.*rate/cmd,compare_to=reference,first_change=change)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--tags',nargs='+',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--detail',action='store_true')
    p.add_argument('--windows',action='store_true',help='compare each turn against the preceding tag')
    args = p.parse_args()
    initial = dict(np.load(args.snapshot,allow_pickle=False))
    digest = sha256(args.snapshot.read_bytes()).hexdigest()
    all_rows, braking, costs, matches, windows = [], [], [], [], []
    for seed in args.seeds:
        base = read(args.root/f'pivot-dev2-{seed}-handoff.npz',initial)
        pairs = {}
        previous = None
        for tag in dict.fromkeys(['dev2',*args.tags]):
            src = args.root/f'pivot-{tag}-{seed}-handoff.npz'
            a = read(src,initial)
            if json.loads(str(a['pins']))['snapshot.npz']!=digest:
                raise ValueError('snapshot mismatch')
            row = compare(base,src,a)
            print(row['name'],row['tracking_pct'],row['brake_mm'],row['final_error_deg'],row['correct'])
            all_rows.append(row)
            if args.windows:
                windows.extend(turn_windows(row,a,previous))
                previous = row['name'],a['out']
            if args.detail:
                measure = release(row,a)
                if measure is not None:
                    braking.append(measure)
                costs.extend(compute(row,a))
                if row['strategy'] in ('rate','settle'):
                    pairs[row['strategy']] = a
        if set(pairs)=={'rate','settle'}:
            matches.append(dict(seed=seed,stop=int(pairs['rate']['tail']),
                                first_change=check_return_pair(pairs['rate'],pairs['settle'])))
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/'pivot_residual.csv',all_rows)
    write_csv(args.out/'pivot_release.csv',braking)
    write_csv(args.out/'pivot_compute.csv',costs)
    write_csv(args.out/'pivot_matched.csv',matches)
    write_csv(args.out/'pivot_motion.csv',windows)


if __name__=='__main__':
    main()
