"""Check delivered WQ deceleration and first-pause physics against 1251."""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
from . import go2_gen2_deadline_surface_clock as baseline
from ..support import go2_gen2_deadline_short_front as experiment

require,d=baseline.require,baseline.d


def trace(z,seed):
    score,_=baseline.measure(z,seed)
    a=score['stop']
    n=score['end']
    rows=z['rows'][a:n+1]
    rear=(rows[:,12:14]<=5.).all(axis=1)
    missing=np.flatnonzero(rear)
    intact=np.flatnonzero(~rear)
    worst=int(np.diff(np.r_[-1,intact,len(rows)]).max()-1)
    phase=z['robust_phase'][a:n]
    first=np.flatnonzero(phase!='decel')
    dispatch=z['gen2_dispatch'][a:a+25]
    require(len(dispatch)==25 and np.array_equal(dispatch[:,1],np.arange(25))
            and not dispatch[-1,3:].any(),'brake deadline')
    return dict(score,first_rear_loss_ms=int(missing[0]*10) if missing.size else None,
                longest_rear_loss_ms=10*worst,transfer_ms=int(first[0]*10) if first.size else None,
                excursion_mm=float(np.linalg.norm(rows[:,1:3]-rows[0,1:3],axis=1).max()*1000),
                request=dispatch[:,3].tolist())


def paired(x,y,seed):
    left,right=[trace(z,seed) for z in (x,y)]
    a=left['stop']
    m=min(left['end'],right['end'])
    require((a,left['key'],left['surface'])==(right['stop'],right['key'],right['surface'])
            and np.array_equal(x['arm_target'][:m],y['arm_target'][:m])
            and np.array_equal(x['rows'][:m+1,56:],y['rows'][:m+1,56:]),'unmatched case')
    ix=np.flatnonzero((x['write'][:m]!=y['write'][:m]).any(axis=1))
    k=int(ix[0]) if ix.size else m
    require(np.array_equal(x['rows'][:k+1],y['rows'][:k+1]),'diverged before output')
    if a==180:
        require(not ix.size and left==right,'control changed')
    else:
        require(ix.size and a<k<a+24 and right['request'][k-a]>left['request'][k-a],
                'missing slower taper')
    return dict(original=left,changed=right,first_output=k if ix.size else None)


def compare(base,sid):
    seed=226100+sid
    old=baseline.compare(base,sid)
    require(old==d.read(base/f'v2-review1251/{sid}.json'),'baseline mismatch')
    kit,_,job,top,meta,batch,plan,names=baseline.archive(base,sid,*experiment.bind(base,sid))
    meta['files'][experiment.TRIAL]=d.pin(kit/'trial.py')
    ref=next(r for r in d.read(base/f'v2-control1206{sid}0/scores.json')['records']['parent'].values()
             if r['key']=='WQ' and r['arm']['mode']=='H')
    results=[]
    for i,row in enumerate(batch):
        data,proof=baseline.rail.result._capture(top,meta,job,plan,row['name'],names)
        if not i:
            require(d.read(kit/'collection.json')==dict(receipt=proof,training=False,promote=False),'wrong receipt')
        if i==2:
            x=baseline.clock.source(base/'v2-raw1206',ref)
        else:
            path=top/f'jobs-teacher1251{sid}d2h/optimized/work/trials/results'/(row['name']+'.npz')
            x=np.load(path,allow_pickle=False)
        with x,np.load(BytesIO(data),allow_pickle=False) as y:
            require(baseline.judge.metadata(y,'case')==dict(row,boot=True) and str(y['plan_hash'])==proof['plan'],'wrong plan')
            results.append(paired(x,y,seed))
    return results


if __name__=='__main__':
    import sys
    print(json.dumps(compare(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True,allow_nan=False,default=lambda v:v.tolist()))
