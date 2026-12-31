"""Training-only alternate tripod on two release times, both exploration choices."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import json
import numpy as np

from .go2_robust_clock_cross import checked_path, fingerprint, read, require, replay, rescore, _check
from .go2_robust_lift_audit import lifts
from ..experiments.go2_robust_axle_order import select,margins

SOURCES={
    'lu01':[('ur01',60,'35c543520d31086238371637b689c46dad231735d2f08d225bb9b161e8cd7791')],
    'lu02':[('zq02',52,'8b32de5aa766f297ea5799e2a9cea01d7fc63c5cdbcaa5f2bf24d23cee8f3dd5'),
            ('zq04',4,'520a04707810782c814d7bc3df97f917952be8b3c7a9f535c3161b2c5cabf939')]}


def register(folder,stage=False):
    for job,slot,pin in SOURCES[folder.name]:
        parent=folder.parent/job
        manifest=checked_path(parent,'logs/'+job+'.outputs',pin)
        files={p:d for d,p in (line.split() for line in manifest.read_text().splitlines())}
        plan=parent/'plans'/(job+'.json')
        actor=folder/'plans'/(job+'.npz')
        if stage:
            shutil.copyfile(parent/'plans/initial.npz',actor)
        for case in read(plan)[2*slot:2*slot+4]:
            rel='results/'+case['name']+'.npz'
            path=checked_path(parent,rel,files[rel])
            with np.load(path) as z:
                c=json.loads(str(z['case']))
                require(c==dict(case,boot=True,training_limit=case['n']+220)
                        and str(z['plan_hash'])==fingerprint(plan) and c['split']=='train'
                        and c['key'] in ('AE','DQ') and c['guarded_landing']
                        and not c['switch'] and c['lateral_limit']<.35
                        and not c.get('lateral_support') and c['impact_decay'],'wrong training source')
            require(fingerprint(actor)==c['robust']['sha256'],'changed weights')
            trial={k:v for k,v in case.items() if not k.startswith('train_')}
            trial['robust']=dict(c['robust'],path='/trial/plans/'+actor.name)
            yield trial,path,actor


def choices(z):
    obs=z['robust_feedback']
    for e in z['landing_log']:
        k,_,_,leg,step,mask=map(int,e[:6])
        if step or mask.bit_count()!=1:
            continue
        pos=z['rows'][z['rl_clock'][k,3],1:4]
        f=obs[k]
        m=margins(f[40:].reshape(4,3),pos,f[6:9])
        yield k,mask.bit_length()-1,leg,f[12:16],m


def response(z,c):
    n=c['n']
    starts=[]
    for event in lifts(z,c):
        if not event['approved'] or event['step']!=1:
            continue
        t=event['tick']
        ids=[i for i in range(4) if i!=event['leg']]
        load=z['rows'][n+t:n+t+8,10:14][:,ids]
        starts.append(dict(tick=t,leg=event['leg'],missing=event['missing'],
                           sensed=event['sensed_N'],actual=event['actual_N'],
                           lost_ticks=int((load.min(axis=1)<=5.).sum()),window=len(load),
                           lost_by_foot={('FL','FR','RL','RR')[i]:np.flatnonzero(load[:,j]<=5.).tolist()
                                         for j,i in enumerate(ids)}))
    r=z['rows'][n:]
    speed=np.linalg.norm(r[:,14:17],axis=1)
    settle=np.flatnonzero(z['robust_phase'][n:]=='settle')
    return dict(starts=starts,settle=int(settle[0]) if len(settle) else None,
                speed121=float(speed[121]) if len(speed)>121 else None,
                peak_after_four=float(speed[settle[0]:].max()) if len(settle) else None,
                stand=int(np.cumprod(r[1:,9][::-1]).sum()))


def audit(folder,preview=False):
    plan=folder/'plans'/(folder.name+'.json')
    cases=list(register(folder))
    require(read(plan)==[x[0] for x in cases] and len(cases)==4*len(SOURCES[folder.name]),'wrong schedule')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as z:
        stand=dict(z)
    result=[]
    for case,src,actor in cases:
        with np.load(src) as data:
            old=dict(data)
        effects=[(k,i,select(a,i,p,m)) for k,a,i,p,m in choices(old) if select(a,i,p,m)!=i]
        rec=dict(name=case['name'],source=fingerprint(src),predicted=effects[:1])
        before=json.loads(str(old['case']))
        rec['before_response']=response(old,before)
        replay(old,before,actor,stand['feet'],repeat=folder.name=='lu01')
        rec['before']=rescore(src,before,stand,'training')
        if not preview:
            path=folder/'results'/src.name
            with np.load(path) as data:
                raw=dict(data)
            c=dict(case,boot=True)
            require(str(raw['plan_hash'])==fingerprint(plan) and json.loads(str(raw['case']))==c,
                    'unmatched rerun')
            rec['sha']=fingerprint(path)
            _check(raw,c,learned=True)
            rec['after_response']=response(raw,c)
            replay(raw,c,actor,stand['feet'],repeat=folder.name=='lu01')
            applied=[]
            for (k,a,i,p,m),record in zip(choices(raw),raw['order_log'],strict=True):
                age,first,initial,selected=map(int,record[:4])
                require(k==int(raw['entry'])+age and a==first and i==selected==select(a,initial,p,m),
                        'bad order')
                np.testing.assert_allclose(record[4:],np.r_[p,m],atol=1.e-7,rtol=0)
                if i!=initial:
                    applied.append((k,initial,i))
            require(applied[:1]==effects[:1],'unexpected first decision')
            length=min(len(raw['write']),len(old['write']))
            motor=np.flatnonzero((raw['write'][:length,7:]!=old['write'][:length,7:]).any(axis=1))
            state=np.flatnonzero((raw['rows'][:length+1,1:56]!=old['rows'][:length+1,1:56]).any(axis=1))
            if len(motor):
                require(applied and applied[0][0]<=motor[0] and len(state) and state[0]==motor[0]+1,
                        'noncausal motor difference')
            else:
                np.testing.assert_array_equal(raw['rows'],old['rows'])
            for key in ('domain_force','arm_target','domain_gyro_noise','rl_clock'):
                np.testing.assert_array_equal(raw[key][:length],old[key][:length])
            rec.update(after=rescore(path,c,stand,'training'),applied=applied,
                       motor=int(motor[0]) if len(motor) else None)
        result.append(rec)
    return result


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    out=audit(args.folder,args.preview)
    name='axle-preview' if args.preview else 'axle'
    (args.folder/f'checks/{name}.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    for r in out:
        print(r['name'],r['predicted'],r['before']['status'],r.get('after',{}).get('status'))
