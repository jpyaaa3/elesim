"""Score 100 Hz measured movement. T and R have separate task-specific verdicts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def velocity(rows):
    yaw = np.unwrap(np.deg2rad(rows[:,6]))
    a = (yaw[:-1]+yaw[1:])*.5
    x,y = np.diff(rows[:,1:3],axis=0).T
    return np.stack([x*np.cos(a)+y*np.sin(a), y*np.cos(a)-x*np.sin(a), np.diff(yaw)],1)*100


def final_hold(ready, count):
    return len(ready)>=count and bool(np.all(ready[-count:]))


def stable(ready, count):
    """A first declaration that was later revoked is not a stable stop."""
    return final_hold(ready,count) and bool(ready[np.flatnonzero(ready)[0]:].all())


def ratios(v,u):
    return [100*x/y if y else np.nan for x,y in zip(v,u)]


def commanded(case, k):
    key=case['key']
    default=[.8*(('W' in key)-('S' in key)),.35*(('A' in key)-('D' in key)),.8*(('Q' in key)-('E' in key))]
    a=np.tile(case.get('cmd',default),(k+1,1)).astype(float)
    for t,u in case.get('switch',[]):
        a[t:]=u
    a[case.get('n',350):]=0
    return a


def history(a,case,r,w,ms,fault):
    k=len(r)-1
    n=case.get('n',350)
    length=n+case.get('tail',220)
    if (r.shape!=(k+1,59) or not np.array_equal(r[:,0],np.arange(k+1)) or not np.isfinite(r).all()
            or w.shape!=(k,19) or ms.shape!=(k,5) or len(a['stages'])!=k+1
            or not np.isfinite(ms).all() or not np.isfinite(w).all() or np.any(ms<0)
            or k>length or (k!=length and not fault)
            or not np.allclose(r[:,56:59],commanded(case,k),atol=1e-10,rtol=0)):
        raise ValueError('invalid history '+case['name'])
    if 'mu' in a and not np.allclose(a['mu'],.8*case.get('mu',1.),rtol=1e-6):
        raise ValueError('friction '+case['name'])


def solver_audit(a,case,w):
    """A pure servo history requires both exclusive motor writes and force provenance."""
    single=bool(len(w) and np.all(w[:,0]==1))
    required=('source','boundary','prep','attempts','boot')
    if not all(x in a for x in required):
        return single,False,False,False
    src=a['source']
    complete=(src.shape==(len(w),7) and a['prep'].shape==(5,) and a['boundary'].shape==(3,)
              and bool(np.isfinite(src).all() and np.isfinite(a['boundary']).all()))
    if not complete:
        return single,False,False,False
    owner=3 if case.get('r_home') else 2
    zero=bool(case['path']!='A' and single and np.all(src==[owner,0,-1,-1,-1,0,0])
              and not w[:,2:7].any() and not len(a['attempts']) and not a['boundary'][0])
    boot=bool(zero and a['boot'] and not a['prep'].any() and not a['boundary'].any())
    return single,True,zero,boot


def airborne(r):
    mask=r[:,10:14].sum(1)<1.
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return float(np.max(edges[1::2]-edges[::2],initial=0)*.01)


def stance_excursion(r):
    """Foot-centre excursion per stance. Includes rolling and is not contact-point slip."""
    feet=r[:,44:56].reshape(-1,4,3)[:,:,:2]
    loaded=r[:,10:14]>5
    indices=np.where(loaded & ~np.vstack([np.zeros((1,4),bool),loaded[:-1]]),
                     np.arange(len(r))[:,None],0)
    anchor=np.maximum.accumulate(indices,axis=0)
    dist=np.linalg.norm(feet-feet[anchor,np.arange(4)],axis=2)
    return np.max(np.where(loaded,dist,0),axis=0)*1000.


def within(target,actual):
    return not target or 90.-1e-8<=actual<=110.+1e-8


def score(file, expected=None):
    with np.load(file,allow_pickle=False) as a:
        case=json.loads(str(a['case']))
        if Path(file).stem!=case['name']:
            raise ValueError('trial ID differs from filename')
        if expected is not None and case!={**expected,'boot':bool(a['boot'])}:
            raise ValueError('different plan '+case['name'])
        r,ms,w,stages=a['rows'],a['ms'],a['write'],a['stages']
        wall,fault=float(a['wall']),str(a['fault'])
        history(a,case,r,w,ms,fault)
        single,audited,no_solver,independent=solver_audit(a,case,w)
        knee=np.min(a['knee_z']) if 'knee_z' in a and a['knee_z'].size else np.nan
        trace=a['trace'] if 'trace' in a else np.empty(0)
        sat=np.nan
        force=w[:,1]==0
        if force.any():
            if trace.size and trace.shape[0]==len(w):
                sat=np.mean(abs(trace[force,3:15]-trace[force,15:27])>1e-6)*100.
            elif 'motor' in a and a['motor'].size:
                motor=a['motor'][force]
                sat=np.mean(abs(motor[:,:12])>motor[:,24:])*100.
        initial=bool(r[0,9])
        onset=int(a['entry']) if 'entry' in a else -1
    n=case.get('n',350)
    k=len(r)-1
    v=velocity(r)
    u=r[0,56:59]
    motion=not case.get('switch') and case.get('suite')!='R' and n>=350
    means=v[150:350].mean(0) if motion and k>=350 else np.full(3,np.nan)
    tracked=ratios(means,u)
    roll,pitch=np.max(abs(r[:,4:6]),0)
    ready=r[n+1:,9]>0
    stand=stable(ready,50)
    home=final_hold(ready,100)
    stage=stages[n+1:]=='stand' if case['path']=='A' else ready
    legacy=stable(stage,50)
    intervention=int(np.sum(np.diff(r[:,7],prepend=0)>0))
    reposition=int(np.sum(np.diff(r[:,8],prepend=0)>0))
    reasons=[]
    if fault: reasons.append(fault)
    if k<n+case.get('tail',220): reasons.append('short')
    if max(roll,pitch)>10: reasons.append('tilt')
    if intervention or reposition: reasons.append('rescue')
    if not single: reasons.append('write')
    if motion:
        if not initial: reasons.append('preparation')
        for axis,p,target in zip('xyw',tracked,u):
            if not within(target,p): reasons.append(axis)
    else:
        reasons.append('separate_protocol')
    ok=not reasons
    if not stand: reasons.append('stand')
    if not home: reasons.append('home')
    stop=np.linalg.norm(r[n:,1:3]-r[n,1:3],axis=1)*100 if k>=n else np.array([np.nan])
    t=ms[:,1]+(ms[:,3] if case['path']=='A' else ms[:,0]+ms[:,4])
    warm=t[1:n] if len(t)>1 else np.array([np.nan])
    slip=stance_excursion(r)
    yaw=np.unwrap(np.deg2rad(r[:,6]))
    distance=np.sum(v[:n,:2],0)*.01 if k>=n else np.full(2,np.nan)
    first_tilt=np.flatnonzero((abs(r[:,4:6])>10.).any(1))
    return dict(name=case['name'],key=case['key'],path=case['path'],ticks=k,rx=tracked[0],
                ry=tracked[1],rw=tracked[2],roll=roll,pitch=pitch,recovery=intervention,
                reposition=reposition,stand=stand,home=home,legacy=ok and legacy,
                physical=ok and stand,solo=no_solver,submits=int(w[-1,5]) if k else 0,
                stop_cm=stop[-1],peak_cm=max(stop),yaw_deg=np.rad2deg(yaw[n]-yaw[0]) if k>=n else np.nan,
                first_ms=t[0] if k else np.nan,p50=np.median(warm),p95=np.percentile(warm,95),
                maximum=max(warm),over10=np.mean(warm>10)*100,wall=wall,reason=' '.join(reasons),
                audited=audited,independent=independent,initial=initial,entry=onset,
                strict=bool(ok and stand and legacy and home and no_solver),
                first_tilt=int(first_tilt[0]) if len(first_tilt) else -1,
                fault=fault,final50=final_hold(ready,50),reentered=final_hold(ready,50) and not stand,
                stop_deg=np.rad2deg(yaw[-1]-yaw[n]) if k>=n else np.nan,
                dx_body=distance[0],dy_body=distance[1],vx=means[0],vy=means[1],wz=means[2],
                max_air_s=airborne(r),min_knee_m=knee,saturation_pct=sat,
                stance_mm=max(slip),**dict(zip(('fl_mm','fr_mm','rl_mm','rr_mm'),slip)))


def write_table(path,rows):
    if rows:
        with Path(path).open('w',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--match',default='*.npz')
    parser.add_argument('--out',default='trials.csv')
    args=parser.parse_args()
    table=[score(f) for f in sorted((args.root/'results').glob(args.match))]
    write_table(args.root/args.out,table)
    for row in table:
        print(row['name'],*[round(row[k],2) for k in ('rx','ry','rw','roll','pitch','p50','p95','wall')],row['reason'] or 'PASS')
