"""Verify what the learned brake option physically does on matched training pairs."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_phase_generalization import observations
from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint
from ..experiments.go2_repair_reward import speeds
from ..experiments.go2_repair_finish import _reaction_torque
from ..experiments.go2_robust_control import LEG_ORDER, JOINT_ORDER
from ..experiments.go2_robust_binary import SCALE

WINDOWS=(1,4,8,12,16,24)


def measure(rows, k, n):
    """Project both trajectories along the shared pre-intervention direction."""
    a,b=rows
    np.testing.assert_array_equal(a[:k+1],b[:k+1])
    require(k>=n and k+max(WINDOWS)<min(len(a),len(b)),'incomplete paired window')
    v=(a[k,1:3]-a[k-1,1:3])*100.
    require(np.linalg.norm(v)>.01,'ambiguous travel direction')
    unit=v/np.linalg.norm(v)
    side=np.array([-unit[1],unit[0]])
    out={}
    for h in WINDOWS:
        s=slice(k,k+h+1)
        delta=(b[k+h,1:3]-a[k+h,1:3])*1000.
        out[h]=dict(projected_mm=float(delta@unit),cross_mm=float(delta@side),
                    speed_mm_s=float(1000.*(np.linalg.norm(speeds(b[s])[-1,:2])-
                                              np.linalg.norm(speeds(a[s])[-1,:2]))),
                    tilt_deg=float(abs(b[s,4:6]).max()-abs(a[s,4:6]).max()))
    return out


def distribution(z,k):
    """Requested body-axis shear, distinct from measured ground reaction."""
    active=np.flatnonzero(z['robust_phase']=='decel')
    active=active[(active>=k)&(active%2==0)]
    require(len(active)>0,'no brake writes')
    counts=[]
    for t in active:
        obs=z['robust_feedback'][t]
        yaw=obs[5]
        c,s=np.cos(yaw),np.sin(yaw)
        vx,vy=obs[6:8].astype(np.float32)
        demand=np.clip(4.*np.array([c*vx+s*vy,-s*vx+c*vy]),-2.,2.)
        loads=obs[12:16].astype(np.float32).astype(float)
        w=np.maximum(loads-7.,0.)
        if np.count_nonzero(w)<2:
            w[:]=0.
        force=SCALE[3]*w[:,None]*np.r_[demand,0.]/max(w.sum(),np.linalg.norm(demand)/.06,1.)
        q=obs[16:28].astype(np.float32)[LEG_ORDER].reshape(4,3)
        expected=_reaction_torque(q,force).ravel()[JOINT_ORDER]/20.
        np.testing.assert_allclose(z['robust_policy_raw'][t],expected,atol=1.e-9,rtol=0)
        f=np.linalg.norm(force,axis=1)
        actual=z['rows'][t,10:14]
        counts.append(np.r_[f,f[actual<=5.].sum(),(f[actual<=5.]>0).any()])
    totals=np.sum(counts,axis=0)
    return dict(writes=len(active),unloaded=int(totals[-1]),requested=totals[:4].tolist(),
                unloaded_share=float(totals[-2]/totals[:4].sum()))


def audit(folder):
    reg=read(folder/'checks/training.json')
    _,labels,*_=observations(folder)
    report=[]
    for entry in labels:
        if entry['action']!='brake':
            continue
        traces=[]
        k=entry['motor']
        for role in ('off','on'):
            case=entry[role]
            rel='results/'+case['name']+'.npz'
            with np.load(checked_path(folder,rel,reg['files'][folder.name+'/'+rel])) as z:
                choices=z['rl_options']
                choice=choices[(choices[:,1]==3)&(choices[:,4]==.5)]
                require(len(choice)==1 and choice[0,2]==int(role=='on') and choice[0,0]<=k,
                        'unmatched exploration')
                traces.append(z['rows'])
                if role=='on':
                    load=distribution(z,k)
        n=entry['off']['release']
        require(n==entry['on']['release'],'different stop tick')
        values=measure(traces,k,n)
        def change(key):
            a,b=entry['off'][key],entry['on'][key]
            return None if a is None or b is None else b-a
        report.append(dict(load=load,pair=entry['pair'],command=entry['cmd'],delay=k-n,windows=values,
                           passing=int(entry['on']['passed'])-int(entry['off']['passed']),
                           gain=entry['gain'],slip=change('slip_mm'),
                           travel=change('peak_mm')))
    return dict(source=fingerprint(folder/'checks/training.json'),rows=report)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    data={j:audit(root/j) for j in ('zq01','zq02','zq03','zq04')}
    flat=[r for group in data.values() for r in group['rows']]
    require(len(flat)==128,'incomplete study')
    (root/'checks/brake-impulse.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    for label,rows in [('all',flat)]+[(key,[r for r in flat if r['command'][0] in key])
                                      for key in ('WS','AD')]:
        print(label,len(rows))
        for h in WINDOWS:
            delta=np.array([list(r['windows'][h].values()) for r in rows])
            print(h,(delta<0).sum(axis=0),np.round(np.median(delta,axis=0),4))
        for key in ('travel','slip','gain','passing'):
            a=np.array([r[key] for r in rows if r[key] is not None])
            print(key,len(a),int((a<0).sum()),int((a>0).sum()),round(float(np.median(a)),4))
