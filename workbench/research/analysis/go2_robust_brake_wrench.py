"""Compare requested contact wrenches on the same training sensor stream."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint
from ..experiments.go2_robust_brake_wrench import LEG_ORDER, Rotation, support, request, SCALE


def replay(z,record):
    measures=[]
    prior=None
    for k,(obs,clock,phase) in enumerate(zip(z['robust_feedback'],z['rl_clock'],z['robust_phase'],strict=True)):
        stamp=int(clock[1])
        loads=obs[12:16].astype(np.float32).astype(float)
        last=prior
        if prior is None or stamp!=prior[0]:
            prior=(stamp,loads)
        if phase!='decel' or k%2 or k<record['motor']:
            continue
        q=obs[16:28].astype(np.float32).astype(float)[LEG_ORDER].reshape(4,3)
        w=support(loads,last[1],k-stamp,stamp-last[0])
        delta,f,r,demand=request(q,obs[3:6],obs[6:9].astype(np.float32),w)
        v=np.maximum(loads-7.,0.)
        if np.count_nonzero(v)<2:
            v[:]=0.
        local=Rotation.from_euler('z',-obs[5]).apply(demand)
        old=Rotation.from_euler('xyz',obs[3:6]).apply(local)
        baseline=v[:,None]*old/max(v.sum(),np.linalg.norm(old)/SCALE[3]/.06,1.)
        require(abs(delta).max()<=.009000001 and np.all(np.linalg.norm(f,axis=1)<=.06*w+1.e-9),
                'per-leg limit')
        def summary(force):
            a=np.linalg.norm(force,axis=1)
            tau=np.cross(r,force).sum(0)
            return [np.linalg.norm(tau[:2]),abs(tau[2]),np.linalg.norm(force.sum(0)[:2]),
                    abs(force.sum(0)[2]),a[z['rows'][k,10:14]<=5.].sum(),float(a.sum()>0)]
        measures.append([summary(baseline),summary(f)])
    return np.array(measures)


def audit(folder):
    reg=read(folder/'checks/training.json')
    data=[]
    for r in read(folder/'checks/veto-credit.json')['rows']:
        if r['action']!='brake':
            continue
        rel='results/'+r['on']['name']+'.npz'
        with np.load(checked_path(folder,rel,reg['files'][folder.name+'/'+rel])) as z:
            values=replay(z,r)
        data.append(dict(cmd=r['cmd'],draw=r['pair'],count=len(values),sums=values.sum(axis=0).tolist()))
    return dict(source=fingerprint(folder/'checks/training.json'),rows=data)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    result={j:audit(root/j) for j in ('zq01','zq02','zq03','zq04')}
    rows=[r for group in result.values() for r in group['rows']]
    require(len(rows)==128,'incomplete pairs')
    for group in ('WSAD','WS','AD'):
        items=[r for r in rows if r['cmd'][0] in group]
        n=sum(x['count'] for x in items)
        print(group,n,np.round(np.sum([x['sums'] for x in items],axis=0)/n,5))
    (root/'checks/brake-wrench.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
