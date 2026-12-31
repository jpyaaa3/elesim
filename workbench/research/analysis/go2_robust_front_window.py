"""Public paired traces only. Decide at the first divergent write, before physics."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_front_arc import PARENTS, checked_path, read, require, compare
from .go2_robust_stand_deltas import diagnose, reference


def window(obs, height, leg):
    """RepairFinish roll window before clipping to the minimum swing time."""
    require(leg in (0,1) and height>0 and np.isfinite(obs).all(), 'invalid window inputs')
    sign=2*leg-1
    yaw=obs[5]
    speed=np.array([-np.sin(yaw),np.cos(yaw)])@obs[6:8]
    rate=max(0.,sign*obs[9])+max(0.,-sign*speed/max(.15,height))
    if rate<=0:
        return None
    return int(np.floor(100*(np.deg2rad(10.)-sign*obs[3])/rate))-4


def evaluate(root):
    out=[]
    for job,(parent,_,slots) in PARENTS.items():
        folder=root/job
        with np.load(folder/'src/home_gait/loaded_stand.npz') as raw:
            stand=dict(raw)
        pairs=read(folder/'checks/front-arc.json')
        require(len(pairs)==2*len(slots),'missing trials')
        for pair in pairs:
            name=pair['name']
            def load(mode,source,prefix):
                f=checked_path(root/source,'results/'+prefix+name+'.npz',pair[mode]['sha256'])
                with np.load(f,allow_pickle=False) as raw:
                    return dict(raw)
            base=load('baseline',parent,'')
            arc=load('arc',job,'arc-')
            effect=pair['arc']['effect']
            compare(base,arc,effect)
            choice='baseline'
            available=None
            if effect:
                k=effect['tick']
                obs=base['robust_feedback'][k]
                imu=int(base['rl_clock'][k,3])
                require(0<=imu<=k and effect['step']==1,'late decision')
                height=base['rows'][imu,3]-min(obs[42:52:3])
                available=window(obs,height,effect['leg'])
                n=json.loads(str(base['case']))['n']
                start=n+int(np.flatnonzero(base['write'][n:k,1])[0])
                initial=base['robust_feedback'][start]
                forward=np.array([np.cos(initial[5]),np.sin(initial[5])])
                limit=10 if initial[6:8].astype(np.float32)@forward>.10 else 12
                log=arc['front_log']
                observed,=log[log[:,2]==1,3]
                require(observed==limit,'different swing time')
                if available is None or available>=limit-1:
                    choice='arc'
            row=dict(job=job,name=name,available=available,choice=choice)
            for mode,z in [('baseline',base),('arc',arc)]:
                d=pair[mode]
                row[mode]={key:d[key] for key in ('status','reason','stand','issues','peak_N','slip_mm','sha256')}
                if d['reason']=='home100':
                    c=json.loads(str(z['case']))
                    ref=reference(z,c,stand)
                    r=z['rows'][c['n']:]
                    misses=np.flatnonzero(r[121:,9]==0)+121
                    row[mode].update(first=diagnose(r,ref,misses[0]),last=diagnose(r,ref,misses[-1]))
            out.append(row)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    rows=evaluate(root)
    (root/'checks/front-window.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for job in PARENTS:
        trial=[r for r in rows if r['job']==job]
        print(job,sum(r['choice']=='arc' for r in trial),sum(r[r['choice']]['status']=='PASS' for r in trial))
        print([(r['name'],r['available'],r['choice']) for r in trial if r['baseline']['reason']])
