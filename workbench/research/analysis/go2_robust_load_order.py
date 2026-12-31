"""Physical second-lift order check on both V3 policies and their controls."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_lift_audit import lifts
from .go2_robust_pair_width import checked_path, read, require, fingerprint, replay
from .go2_robust_acceptance_trials import rescore
from ..experiments.go2_robust_load_order import select

PINS={'zv01':'bd6184555447ac7d9653b11fb9540061ca8dccbbfb4dd02d7c2de7bb3b257a89',
      'zv05':'827051f9c2a1e0f48a54b9b3f18fa4bceadb2cdee9f380be72f3b1890846bf5d'}


def sources(root,job):
    require(job=='lo01','unknown batch')
    for batch,pin in PINS.items():
        folder=root/batch
        rows=read(checked_path(folder,'checks/assessment.json',pin))['rows']
        for c in read(folder/'plans'/(batch+'.json')):
            if c['key'] not in ('AQ','DE'):
                continue
            path=folder/'results'/(c['name']+'.npz')
            sha=fingerprint(path)
            r,=[row for row in rows if row['sha256']==sha]
            with np.load(path) as z:
                require(json.loads(str(z['case']))==c and c['boot'] and c['guarded_landing']
                        and c['split']=='development' and c['lateral_limit']<.35
                        and not c.get('lateral_support') and not c.get('switch'),'unexpected case')
                require(str(z['rl_checkpoint'])==c['robust']['sha256'],'policy mismatch')
            yield c,path,dict(r,actor=Path(c['robust']['path']).stem)


def changes(z):
    rows=[r for r in z['landing_log'] if r[4]==0 and int(r[5]).bit_count()==1]
    found=[]
    for event,record in zip(rows,z['order_log'],strict=True):
        k,_,_,actual,_,mask=map(int,event[:6])
        age,first,old,new=map(int,record[:4])
        require(k==int(z['entry'])+age and mask==1<<first and actual==new,'bad transfer')
        obs=z['robust_feedback'][k]
        np.testing.assert_array_equal(record[4:],np.r_[obs[3],obs[12:16]])
        require(new==select(first,old,obs[3],obs[12:16]),'different order')
        if old!=new:
            found.append(dict(tick=k,old=old,new=new,allowed=bool(event[7])))
    return found


def audit(folder):
    cases=list(sources(folder.parent,folder.name))
    plan=folder/'plans/lo01.json'
    require(len(cases)==18 and read(plan)==[c for c,_,_ in cases],'different plan')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as z:
        stand=dict(z)
    out=[]
    for c,src,before in cases:
        actor=checked_path(folder,'plans/'+before['actor']+'.npz',c['robust']['sha256'])
        path=folder/'results'/(c['name']+'.npz')
        with np.load(src) as prev,np.load(path) as data:
            raw=dict(data)
            require(json.loads(str(raw['case']))==c and str(raw['plan_hash'])==fingerprint(plan)
                    and str(raw['rl_checkpoint'])==fingerprint(actor),'wrong inputs')
            err=replay(raw,c,actor,stand['feet'])
            lifts(raw,c)
            selected=changes(raw)
            n=min(len(raw['write']),len(prev['write']))
            motor=np.flatnonzero((raw['write'][:n,7:]!=prev['write'][:n,7:]).any(axis=1))
            state=np.flatnonzero((raw['rows'][:n+1,1:56]!=prev['rows'][:n+1,1:56]).any(axis=1))
            if motor.size:
                require(selected and selected[0]['tick']<=motor[0] and state.size and
                        state[0]==motor[0]+1,'order effect not causal')
            else:
                for key in ('rows','write','fault','robust_targets'):
                    np.testing.assert_array_equal(raw[key],prev[key])
        out.append(dict(name=c['name'],before=before['status'],prior=before['sha256'],sha=fingerprint(path),
                        replay_error=err,changes=selected,first_write=int(motor[0]) if motor.size else None,
                        after=rescore(path,c,stand,before['role'])))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    out=audit(folder)
    (folder/'checks/load-order.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print(len(out),sum(r['before']=='PASS' for r in out),sum(r['after']['status']=='PASS' for r in out))
