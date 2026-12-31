"""Causal diagnostic on training trajectories. Never count as learned successes."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil

import numpy as np
from .go2_robust_axle_order import checked_path,fingerprint,read,require,replay,rescore,_check,lifts
from ..experiments.go2_robust_control import LEG_ORDER

# Include both exploration arms and both release times in every draw where
# the first loaded diagonal partner lost contact on the next physics tick.
SLOTS={'zq01':(46,),'zq02':(44,),'zq03':(2,42,56),'zq04':(34,)}


def register(folder,stage=False):
    require(folder.name=='up01','unexpected diagnostic')
    for job,slots in SLOTS.items():
        parent=folder.parent/job
        reg=read(parent/'checks/training.json')
        def src(rel):
            return checked_path(parent,rel,reg['files'][job+'/'+rel])
        plan=src('plans/'+job+'.json')
        actor=folder/'plans'/(job+'.npz')
        if stage:
            shutil.copyfile(src('plans/initial.npz'),actor)
        for slot in slots:
            for base in read(plan)[slot*2:slot*2+4]:
                path=src('results/'+base['name']+'.npz')
                with np.load(path) as z:
                    require(json.loads(str(z['case']))==dict(base,boot=True,training_limit=base['n']+220)
                            and str(z['plan_hash'])==fingerprint(plan),'mismatched training replay')
                require(base['split']=='train' and base['guarded_landing'] and not base['switch']
                        and base['impact_decay'] and fingerprint(actor)==base['robust']['sha256'],'wrong source')
                trial={k:v for k,v in base.items() if not k.startswith('train_')}
                trial['robust']=dict(base['robust'],path='/trial/plans/'+actor.name)
                for sign,tag in ((1,'restore'),(-1,'reduce')):
                    yield dict(trial,name=base['name']+'--'+tag,preload_probe=sign),path,actor


def activation(z,c,stand):
    events=[e for e in lifts(z,c) if e['step']==1 and e['approved'] and len(e['done'])==1]
    if not events or events[0]['leg']!=3-events[0]['done'][0]:
        return None
    require(len(events)==1,'repeated second swing')
    e=events[0]
    k=c['n']+e['tick']
    toe=e['done'][0]
    preload=z['stand'].reshape(4,3)-stand['joints'][LEG_ORDER].reshape(4,3)
    d=np.zeros((4,3))
    d[toe]=.55*.5*preload[toe]
    d*=min(1.,.009/max(1.e-12,abs(d).max()))
    return k,toe,d.ravel()


def audit(folder,preview):
    plan=folder/'plans/up01.json'
    cases=list(register(folder))
    require(len(cases)==48 and read(plan)==[c for c,_,_ in cases],'wrong paired schedule')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as z:
        stand=dict(z)
    rows=[]
    for trial,src,actor in cases:
        with np.load(src) as data:
            a=dict(data)
        original=json.loads(str(a['case']))
        event=activation(a,original,stand)
        sign=trial['preload_probe']
        row=dict(source=fingerprint(src),name=trial['name'],key=trial['key'],sign=sign,
                 original=rescore(src,original,stand,'training')['status'],active=event is not None)
        if event:
            k,toe,d=event
            load=a['rows'][k:k+9,10+toe]
            row.update(first=k,toe=toe,delta=float(abs(d).max()),load=load.tolist())
        if not preview:
            c=dict(trial,boot=True)
            file=folder/'results'/(trial['name']+'.npz')
            with np.load(file) as raw:
                b=dict(raw)
            require(json.loads(str(b['case']))==c and str(b['plan_hash'])==fingerprint(plan),'wrong plan')
            row['issues']=_check(b,c,learned=True)['issues']
            replay(b,c,actor,stand['feet'])
            length=min(len(a['write']),len(b['write']))
            for field in ('domain_force','arm_target','domain_gyro_noise','rl_clock'):
                np.testing.assert_array_equal(a[field][:length],b[field][:length])
            applied=activation(b,c,stand)
            if event:
                require(applied is not None and applied[:2]==(k,toe),'intervention shifted')
                np.testing.assert_array_equal(a['rows'][:k+1],b['rows'][:k+1])
                np.testing.assert_array_equal(a['write'][:k],b['write'][:k])
                for field,start in [('robust_targets',26),('robust_targets',38),('write',7)]:
                    actual=b[field][k,start:start+12]-a[field][k,start:start+12]
                    np.testing.assert_allclose(actual,sign*d,atol=5.e-7,rtol=0.)
                row.update(after_load=b['rows'][k:k+9,10+toe].tolist(),
                           responded=bool(np.any(a['rows'][k+1,1:56]!=b['rows'][k+1,1:56])))
            else:
                require(applied is None,'unexpected pulse')
                np.testing.assert_array_equal(a['rows'],b['rows'])
            row.update(after=rescore(file,c,stand,'training'),sha=fingerprint(file))
        rows.append(row)
    return rows


def summary(rows):
    groups={}
    for r in rows:
        require(r['active'] and r['sign'] in (-1,1),'unregistered swing')
        pair=groups.setdefault(r['source'],{})
        require(r['sign'] not in pair,'duplicate intervention')
        pair[r['sign']]=r
    output=[]
    for digest,pair in groups.items():
        require(set(pair)=={-1,1},'missing sign')
        lo,hi=pair[-1],pair[1]
        require(all(lo[k]==hi[k] for k in ('key','toe','original','first','load')),
                'different control')
        require(min(len(r[key]) for r in (lo,hi) for key in ('load','after_load'))==9,
                'incomplete response window')
        a,b,c=[np.asarray(v) for v in (lo['after_load'],lo['load'],hi['after_load'])]
        require(a[0]==b[0]==c[0],'already different')
        output.append(dict(source=digest,key=lo['key'],toe=lo['toe'],
                     lost_next=bool(b[0]>5. and b[1]<=5.),
                     next_N=[float(v[1]) for v in (a,b,c)],
                     missing=[int((v[1:]<=5.).sum()) for v in (a,b,c)],
                     continuous=[bool((v[1:]>5.).all()) for v in (a,b,c)],
                     impulse_Ns=[float(v[1:].sum()*.01) for v in (a,b,c)],
                     passed=[lo['after']['status']=='PASS' and not lo['issues'],
                             lo['original']=='PASS',hi['after']['status']=='PASS' and not hi['issues']]))
    return output


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    rows=audit(args.folder,args.preview)
    name='preload-preview' if args.preview else 'preload'
    (args.folder/'checks'/(name+'.json')).write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    if not args.preview:
        table=summary(rows)
        require(len(table)==24 and sum(r['lost_next'] for r in table)==11,'unexpected cohort')
        (args.folder/'checks/preload-paired.json').write_text(json.dumps(table,indent=1,allow_nan=False)+'\n')
    print(len(rows),sum(r['active'] for r in rows),sum(r['active'] and r['load'][0]>5 and r['load'][1]<=5 for r in rows))
