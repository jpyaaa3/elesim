"""When can final damping affect a failed trajectory? Use pose-specific Stand references."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_stand_deltas import checked_path, read, require, reference, diagnose


def breakdown(job,folder,reg,stand,record,motor):
    rel='results/'+record['name']+'.npz'
    with np.load(checked_path(folder,rel,reg['files'][job+'/'+rel])) as z:
        c=json.loads(str(z['case']))
        ref=reference(z,c,stand)
        rows,phase=z['rows'],z['robust_phase']
    n=c['n']
    k=record['violation']
    require(record['release']==n and not record['passed'] and n<=k<len(rows),'bad failure index')
    item=dict(name=record['name'],pose=c['pose'],reason=record['reason'],
              motor=motor-n,violation=k-n,prior=k<=motor,phase=str(phase[k-1]))
    if record['reason']!='home100':
        return item
    last=np.flatnonzero(rows[n+121:,9]==0)+n+121
    require(len(last)>0,'not a late Stand')
    k=int(last[0])
    item.update(first_miss=k-n,last_miss=int(last[-1])-n,
                gates=diagnose(rows,ref,k),last_gates=diagnose(rows,ref,int(last[-1])))
    if 'footprint_mm' in item['gates']:
        feet=rows[:,44:56].reshape(-1,4,3)
        rot=Rotation.from_euler('xyz',rows[:,4:7],degrees=True)
        target=np.einsum('tij,fj->tfi',rot.as_matrix(),ref['feet'])+rows[:,None,1:4]
        local=rot[k].inv().apply(feet[k]-rows[k,1:4])-ref['feet']
        foot=int(np.argmax(np.linalg.norm(local[:,:2],axis=1)))
        item['leg']=('FL','FR','RL','RR')[foot]
        item['direction_mm']=(local[foot,:2]*1000).tolist()
        placed=np.flatnonzero(phase[n:k]=='place_'+item['leg'])
        hold=np.flatnonzero(phase[n:k]=='hold')
        if len(placed) and len(hold):
            err=rot.inv().apply(feet[:,foot]-rows[:,1:4])-ref['feet'][foot]
            distance=np.linalg.norm(err[:,:2],axis=1)*1000
            a,h=n+int(placed[-1])+1,n+int(hold[0])
            item.update(placement_end=a-n,placement_mm=float(distance[a]),
                        hold=h-n,hold_mm=float(distance[h]),
                        peak_hold_mm=float(distance[h:k+1].max()))
        # Signed change of the world horizontal residual along its initial
        # direction. Body motion and toe sliding can cancel each other.
        residual=feet[k,foot,:2]-target[k,foot,:2]
        direction=residual/max(np.linalg.norm(residual),1.e-10)
        end=min(int(last[-1])+1,len(rows)-1)
        item['toe_mm']=float((feet[end,foot,:2]-feet[k,foot,:2])@direction*1000)
        item['body_mm']=float((target[end,foot,:2]-target[k,foot,:2])@direction*1000)
    return item


def run(root,job):
    folder=root/job
    if (folder/'checks/training.json').exists():
        reg=read(folder/'checks/training.json')
        rows=read(folder/'checks/settlement.json')['rows']
    else:
        single=read(folder/'checks/single-settlement.json')
        reg,rows=single['result'],single['details']['rows']
    rel='src/home_gait/loaded_stand.npz'
    with np.load(checked_path(folder,rel,reg['files'][job+'/'+rel])) as raw:
        stand=dict(raw)
    out=[]
    for row in rows:
        for side in ('off','on'):
            if not row[side]['passed']:
                out.append(dict(side=side,pair=row['pair'],key=row['cmd'],
                                **breakdown(job,folder,reg,stand,row[side],row['motor'])))
    (folder/'checks/settle-failures.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(job,Counter((r['reason'],r['prior']) for r in out))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('jobs',nargs='+',choices=['zt01','zt02','zt03','zt04'])
    args=parser.parse_args()
    for job in args.jobs:
        run(args.root,job)
