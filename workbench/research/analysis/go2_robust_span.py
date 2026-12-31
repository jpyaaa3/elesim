"""Paired development audit of late front-foot spacing and the Stand deadline."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_stand_deltas import diagnose, reference
from .go2_robust_release_effect import audit as release_effect


def spacing(r, phases, ref):
    """Report the final *confirmed* front placements, not one-tick proposals."""
    require(len(r)==len(phases)+1,'wrong endpoint')
    ends=[]
    for leg in ('FL','FR'):
        active=phases=='place_'+leg
        ticks=np.flatnonzero(active[1:] & active[:-1])+1
        if not len(ticks) or ticks[-1]==len(phases)-1:
            return None
        ends.append(int(ticks[-1]+1))
    leg=int(ends[1]>ends[0])
    t=ends[leg]
    feet=r[:,44:56].reshape(-1,4,3)
    width=np.linalg.norm(feet[:,0]-feet[:,1],axis=1)
    target=np.linalg.norm(ref['feet'][0]-ref['feet'][1])
    error=(width-target)*1000
    after=np.flatnonzero(phases=='hold')
    return dict(last_leg=leg,finish=t,hold=int(after[0]) if len(after) else None,
                end_mm=float(error[t]),deadline_mm=float(error[121]) if len(r)>121 else None,
                min_mm=float(error[t:].min()),final_mm=float(error[-1]),
                lost=[int(np.sum(r[e:,10+i]<=5)) for i,e in enumerate(ends)],
                remaining_ticks=len(phases)-t)


def flight_observation(feedback, clocks, leg, start, end):
    """First two distinct unloaded samples with 3mm of relative toe clearance."""
    for k in range(start+1,end):
        if clocks[k,1]<=clocks[k-1,1] or max(feedback[k-1:k+1,12+leg])>5:
            continue
        heights=feedback[k,42:52:3]
        if heights[leg]-np.median(heights)>=.003:
            return k
    return None


def first_front(z, n, stand):
    """Replay the fixed registration using the delivered IMU and joint clocks."""
    from ..experiments.go2_compound_finish import LoadedFinish
    r=z['rows']
    ph=z['robust_phase']
    front=np.flatnonzero(np.isin(ph[1:],['place_FL','place_FR']) & (ph[1:]==ph[:-1]))
    if not len(front):
        return None
    start=int(front[0])
    leg=int(ph[start]=='place_FR')
    end=start+2
    while end<len(ph) and ph[end]==ph[start]:
        end+=1
    if end==len(ph):
        return None
    k=n+int(np.flatnonzero(z['write'][n:,1])[0])
    require(n+24<=k<start,'missing registration')
    obs=z['robust_feedback'][k]
    imu=int(z['rl_clock'][k,3])
    state=SimpleNamespace(pos=r[imu:imu+1,1:4],rpy=obs[None,3:6],
                          world_velocity=obs[None,6:9],q=obs[None,16:28],
                          dq=obs[None,28:40],feet=obs[None,40:52].reshape(1,4,3))
    # These dummy initial torques do not enter Cartesian targets.
    finish=LoadedFinish(stand,np.zeros(12))
    finish._begin(state,np.zeros(12))
    yaw=obs[5]
    side=np.array([-np.sin(yaw),np.cos(yaw)])*(1-2*leg)
    feet=r[:,44:56].reshape(-1,4,3)[:,leg]
    error=(finish.targets[leg,:2]-feet[:,:2])@side*1000
    force=r[:,10+leg]
    low=np.flatnonzero(force[start:end]<=5.)
    ret=np.flatnonzero(force[start+low[0]:end+1]>5.) if len(low) else []
    t=int(start+low[0]+ret[0]) if len(ret) else None
    seen=flight_observation(z['robust_feedback'],z['rl_clock'],leg,start,end)
    return dict(observed=None if seen is None else seen-n,
                lead=None if t is None or seen is None else t-seen,
                leg=leg,start=start-n,end=end-n,start_mm=float(error[start]),end_mm=float(error[end]),
                return_tick=t-n if t is not None else None,
                return_mm=float(error[t]) if t is not None else None,
                return_load=float(force[t]) if t is not None else None,
                after_mm=float(error[n+121]) if n+121<len(r) else None)


def audit(folder):
    job=folder.name
    changes=release_effect(folder)['changes']
    checks=folder/'checks'
    paired=(checks/'veto-credit.json').exists() and (checks/'phase-exposure.json').exists()
    reg=read(checks/'training.json') if paired else read(checks/'single-phase-diagnostic.json')['result']
    ledger=read(checks/'veto-credit.json')['rows'] if paired else read(checks/'single-credit.json')
    def source(rel):
        return checked_path(folder,rel,reg['files'][job+'/'+rel])
    with np.load(source('src/home_gait/loaded_stand.npz'),allow_pickle=False) as s:
        stand=dict(s)
    plan=read(source('plans/'+job+'.json'))
    by_noise={p['pair']:p for p in ledger}
    out=[]
    for i in range(64):
        draw=by_noise[plan[2*i]['robust']['noise']]
        flip=any(x['index']==i//2 and x['group']=='fixed_world' for x in changes)
        for choice in ('off','on'):
            item=draw[choice]
            path=source('results/'+item['name']+'.npz')
            with np.load(path,allow_pickle=False) as z:
                c=json.loads(str(z['case']))
                require(c['name']==item['name'] and c['split']=='train' and c['n']==item['release'],
                        'unexpected training row')
                ref=reference(z,c,stand)
                n=c['n']
                r=z['rows'][n:]
                phases=z['robust_phase'][n:]
                stamp=np.flatnonzero(z['robust_targets'][n:,14:26].any(1))
                span=spacing(r,phases,ref)
                opt,=[o for o in z['rl_options'] if o[4]==.5]
                require(opt[2]==int(choice=='on') and int(opt[0])<=draw['motor'],'action alignment')
                out.append(dict(slot=i,key=c['key'],action=draw['action'],choice=choice,
                                fixed_flip=flip,decision=int(opt[0])-n,motor=draw['motor']-n,
                                last_rl=int(stamp[-1]) if len(stamp) else None,
                                deadline=diagnose(r,ref,121) if len(r)>121 else None,
                                span=span,first=first_front(z,n,stand),reason=item['reason'],stable=item['stable']))
    return out


def summary(rows):
    counts=Counter()
    for x in rows:
        s=x['span']
        counts['rollouts']+=1
        if s is None or s['remaining_ticks']+s['finish']!=220 or s['finish']>121:
            counts['incomplete_or_late']+=1
            continue
        # Two feet each within 10mm horizontally allow 20mm difference
        # in planar span. This 3D diagnostic is descriptive, never a gate.
        group='narrow' if s['end_mm'] < -20 else 'other'
        counts[group]+=1
        counts[group+'_late']+=bool(x['deadline'])
        counts[group+'_width']+='footprint_mm' in x['deadline']
        counts[group+'_loss']+=bool(sum(s['lost']))
    return counts


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    all_rows=[]
    for folder in parser.parse_args().folders:
        rows=audit(folder)
        all_rows.extend(rows)
        (folder/'checks/span.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
        print(folder.name,summary(rows))
    print('total',summary(all_rows))
