"""Only the first pause of the public 1 kg 2x2 surface and release comparison."""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
from .go2_gen2_deadline_rail_mass import archive, d, rail, judge, h, setup, contents, require
from .go2_gen2_functional_stop import _dynamics, commanded
from ..support import go2_gen2_deadline_surface_clock as clock


def measure(z, seed):
    case=judge.metadata(z,'case')
    a,b,_=h.restart_clock(case)
    x=z['rows']
    n=len(z['write'])
    require(str(z['rl_checkpoint'])==setup.bench.V10[seed] and int(z['rl_updates'])==10
            and x.shape==(n+1,59) and a<n and np.array_equal(commanded(case,n),x[:,56:])
            and not z['domain_force'].size and not z['g2_applied'].size,'unmatched command')
    arm=judge.motion.gates._arm(case,z,n)
    require(arm['payload_kg']==1.,'unexpected payload')
    trace=judge.ground._trace(z,case)
    rules=h.criteria(case)
    cut=x[:b+1]
    mask,_=_dynamics(cut,a,rules)
    pause=judge.motion.gates._pause(mask,a,b,rules)
    tilt=abs(cut[a+1:,4:6]).max(axis=1)
    bad=np.flatnonzero(tilt>rules.tilt)
    return dict(seed=seed,key=case['key'],surface='boundary' if trace.boundary else 'flat',
                stop=a,peak=float(tilt.max()),tilt_ms=int((bad[0]+1)*10) if bad.size else None,
                fault=str(z['fault']) if n<=b else '',pause=pause,
                end=len(cut)-1,tail_ms=int(np.logical_and.accumulate(mask[a+1:][::-1]).sum()*10)),(
                x[:a+1,:56],z['write'][:a],z['arm_target'][:a])


def compare(base,sid,old_only=False):
    seed=226100+sid
    records=[]
    prefixes={}
    def add(z):
        record,prefix=measure(z,seed)
        key=(record['key'],record['surface'])
        if key in prefixes:
            for left,right in zip(prefix,prefixes[key]):
                count=min(len(left),len(right))
                require(np.array_equal(left[:count],right[:count]),f'unmatched prefix {key}')
        prefixes[key]=prefix
        records.append(record)
    old=d.read(base/f'v2-control1206{sid}0/scores.json')['records']['parent']
    for row in old.values():
        if row['key'] in ('WQ','WE') and row['arm']['mode']=='H':
            with clock.source(base/'v2-raw1206',row) as z:
                add(z)
    pair=d.read(base/f'v2-review1236/rail{sid}.json')[0]
    p=pair['receipts'][0]
    path=base/'v2-raw1234'/('jobs-'+p['job'])/'optimized/work/trials/results'/(pair['control']['name']+'.npz')
    with np.load(BytesIO(contents(path,p['sha256'])),allow_pickle=False) as z:
        add(z)
    if old_only:
        return records
    kit,_,job,top,meta,batch,plan,names=archive(base,sid,*clock.bind(base,sid))
    for row in batch:
        data,proof=rail.result._capture(top,meta,job,plan,row['name'],names)
        collection=dict(proof,sha256=d.pin(top/('jobs-'+job)/'optimized/work/trials/results'/(batch[0]['name']+'.npz')))
        require(d.read(kit/'collection.json')==dict(receipt=collection,training=False,promote=False),'wrong receipt')
        with np.load(BytesIO(data),allow_pickle=False) as z:
            require(judge.metadata(z,'case')==dict(row,boot=True) and str(z['plan_hash'])==proof['plan'],'wrong plan')
            add(z)
    require(len(records)==8 and {(r['key'],r['surface'],r['stop']) for r in records}==
            {(k,s,a) for k in ('WQ','WE') for s in ('flat','boundary') for a in (180,188 if k=='WQ' else 178)},
            'missing cell')
    return records


if __name__=='__main__':
    import sys
    print(json.dumps(compare(Path(sys.argv[1]),int(sys.argv[2]),'--old' in sys.argv),
                     sort_keys=True,allow_nan=False,default=lambda v:v.tolist()))
