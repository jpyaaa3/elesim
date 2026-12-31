"""Register and replay the public high-excursion arm study with pinned arm geometry."""
from argparse import ArgumentParser
import importlib.util
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

from ..experiments import go2_robust_rail as rail
from ..experiments.go2_robust_context_plan import _case
from ..experiments.go2_robust_varied_plan import _physical, physics
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_out_of_sample import REPORTS


@lru_cache(maxsize=1)
def certify():
    payload=Path('local/go2-1216-audit/payload')
    if not payload.exists():
        payload=Path('payload')
    checker=payload/'runtime/docker/pilot/app/elesim_pilot/robot/arm/self_collision.py'
    spec=importlib.util.spec_from_file_location('rail_tube',checker)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model=payload/'data/models'
    planning=model/'planning/zed-mini'
    assembly=model/'assemblies/zed-mini'
    arm=module.ArmSelfCollision(planning,joint_uncertainty=rail.domains.TRACKING)
    require(arm.source_hashes['arm.urdf']==fingerprint(assembly/'arm.urdf'),'geometry mismatch')
    q=np.asarray(rail.POSES)
    require(np.all(q-arm.uncertainty>=arm.bounds[:,0]) and np.all(q+arm.uncertainty<=arm.bounds[:,1]),
            'uncertainty exceeds joint limits')
    segments=[arm.certify_segment(a,b) for a,b in zip(q,q[1:])]
    require(all(x['accepted'] for x in segments),'unsafe sweep')
    home,cap=rail.domains.HOME,rail.domains.CAPTURE
    ref=dict(arm.certify_segment(home,cap),home=list(home),capture=list(cap),
             tracking=list(rail.domains.TRACKING),checker_hash=fingerprint(checker),
             arm_hash=fingerprint(assembly/'arm.physics.urdf'),metadata_hash=fingerprint(planning/'metadata.json'))
    require(ref['accepted'],'reference mismatch')
    speed=1.875*abs(np.diff(q,axis=0))/(np.diff(rail.KNOTS)[:,None]*.01)
    require((speed<3.).all(),'velocity limit')
    return dict(reference=ref,poses=q.tolist(),ticks=list(rail.KNOTS),segments=segments)


def initialize(root,folder,stage):
    # Warm start retains V2. Only the newly observed variables start at zero.
    parent=root/'xc01'
    report=read(checked_path(parent,'checks/training.json',REPORTS['xc01']))
    digest=report['stats']['actor']
    w,v,n=rail.ctx.load(parent/'results/dr-1216201-v2.npz',digest)
    def extend(x):
        return np.column_stack((x[:,:-4],np.zeros((len(x),2)),x[:,-4:]))
    path=folder/'plans/initial.npz'
    with rail.active():
        if stage and not path.exists():
            rail.ctx.save(path,extend(w),extend(v),n)
        a,b,k=rail.ctx.load(path,fingerprint(path))
    require(k==n and np.array_equal(a,extend(w)) and np.array_equal(b,extend(v)),'warm start')
    return fingerprint(path)


def scenario(cert,key,index,seed,*,switch):
    base=_case(dict(n=650,seed=seed),key,False,seed+30000)
    base.update(robust=dict(noise=seed))
    case=_physical(base,cert['reference'],True,2,(10,20,'dynamic')[index%3],
                   ('travel','transfer','brake')[index%3])
    case.update(rail_certificate=cert,film=False)
    event,=[e for e in case['events'] if e['type']=='arm']
    event.update(path='rail_sweep',certificate=rail.CERT)
    if switch:
        sign=1 if key=='WQ' else -1
        case['switch']=[[152,[.8,0.,-.8*sign]],[325,[.8,0.,0.]],[435,[.8,0.,.8*sign]]]
    windows=physics._scoring(dict(case,group='T')) if switch else physics._scoring(case)
    case.update(physics._hashes(case),windows=windows)
    return case


def plan(folder,stage=False):
    cert=certify()
    require(rail.seal(cert)==rail.CERT,'geometry or sweep changed')
    sha=initialize(folder.parent,folder,stage)
    spec=dict(mode='context',path='/trial/plans/initial.npz',sha256=sha)
    if folder.name=='ra01':
        return [dict(scenario(cert,key,i,214000+i,switch=i>=2),split='development',
                     robust=spec,name=f'rail-{i}-{key}',film=True)
                for i,key in enumerate(('WQ','WE','WQ','WE'))]
    if folder.name!='ra02':
        raise ValueError('unregistered rail study')
    out=[]
    # 16 paired decisions at 870 physical ticks per member. Reserves fill
    # remaining time after a safety stop and never replace a recorded failure.
    for slot in range(32):
        i=slot%16
        key=('WQ','WE')[i%2]
        noise=214100+slot
        ch=(1,2,1,2)[i//4]
        start=(18,111,222,458)[(i//2)%4]
        c=scenario(cert,key,slot//2+slot%2,noise,switch=i>=8)
        c.update(branch='rail-2141',train_block=0,train_slot=slot,
                 train_reserve=slot>=16,train_budget=27840)
        for sign in (1,-1):
            option=dict(spec,sign=sign,noise=noise,explore=ch,occurrence=1,window=[start,start+48])
            out.append(dict(c,robust=option,name=f'rail-2141-b0-p{slot}-s{int(sign>0)}'))
    return out


def measured(raw,slide=-6):
    q=raw['arm_measured']
    links=json.loads(str(raw['domain_live_links']))
    mass=sum(links[str(k)] for k in raw['e2_names'] if k!='plate')
    total=float(raw['domain_mass'])
    require(0<mass<total and q.shape[1]==12,'missing moving mass')
    samples=raw['rl_sensors']
    opts=raw['rl_options']
    idx=opts[:,0].astype(int)
    np.testing.assert_array_equal(samples[idx,1],raw['rl_clock'][idx,2])
    # Check the delivered encoder at the decision, never raw state at the same tick.
    qv=samples[idx][:,[2,14]].astype(np.float32).astype(float)
    expected=np.clip((qv+[.12,0.])/[.12,.25],-1,1)
    np.testing.assert_allclose(opts[:,slide:slide+2],expected,atol=1e-7,rtol=0)
    span_mm = 1000 * float(np.ptp(q[:,0]))
    return dict(moving_kg=mass,total_kg=total,range_mm=span_mm,
                com_component_mm=span_mm*mass/total,
                roll_range_deg=float(np.rad2deg(np.ptp(q[:,1]))),
                slide_start_mm=float(q[0,0]*1000),slide_end_mm=float(q[-1,0]*1000),
                decisions_forward=int((qv[:,1]>.01).sum()),decisions_reverse=int((qv[:,1]<-.01).sum()))


def audit(folder):
    return audit_arm(folder,plan(folder),rail.active,-6)


def audit_arm(folder,cases,active,slide):
    from .go2_robust_training_sensors import _check
    from .go2_robust_training_audit import replay
    from .go2_robust_acceptance_trials import rescore
    from .go2_robust_varied_audit import _compare
    registry=folder/'plans'/(folder.name+'.json')
    require(read(registry)==cases,'changed arm study')
    model=folder/'plans/initial.npz'
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        stand=dict(z)
    training='train_block' in cases[0]
    batch=[]
    rows=[]
    remaining=cases[0].get('train_budget')
    result=dict(plan=fingerprint(registry),source=fingerprint(model),certificate=rail.CERT,rows=rows)
    with active():
        w,v,updates=rail.ctx.load(model,result['source'])
        for c in cases:
            if training and remaining==0:
                break
            c=dict(c,boot=True)
            if training:
                c['training_limit']=min(c['n']+220,remaining)
            file=folder/'results'/(c['name']+'.npz')
            with np.load(file,allow_pickle=False) as z:
                raw=dict(z)
            require(str(raw['plan_hash'])==result['plan'] and raw['rl_updates']==updates,'changed actor')
            info=_check(raw,c,learned=True)
            error=replay(raw,c,model,stand['feet'])
            motion=rescore(file,c,stand,'rail-study')
            require(motion['solver_free'] and motion['independent'],'solver dependence')
            rows.append(dict(name=c['name'],sha256=fingerprint(file),sensors=info,
                             replay=error,arm=measured(raw,slide),motion=motion,
                             passed=motion['status']=='PASS' and not info['issues']))
            if training:
                data=rail.ctx.credit(raw,w,v)
                with np.load(file.with_suffix('.credit.npz'),allow_pickle=False) as saved:
                    require(set(data)==set(saved.files),'incomplete credit')
                    for k,item in data.items():
                        _compare(saved[k],item,k)
                batch.append((c,data))
                remaining-=len(data['reward'])
        if training:
            require(remaining==0,'not all registered physics performed')
            a,b,stats=rail.ctx.improve(batch,w,v)
            checkpoint=folder/'results'/(cases[0]['branch']+f'-v{updates+1}.npz')
            x,y,n=rail.ctx.load(checkpoint,fingerprint(checkpoint))
            require(n==updates+1,'extra update')
            np.testing.assert_allclose(x,a,rtol=0,atol=1e-9)
            np.testing.assert_allclose(y,b,rtol=0,atol=1e-9)
            # Generic early/mid/late buckets cannot represent this sweep.
            _,reasons=rail.ctx.matched(batch)
            windows={}
            for (case,data),reason in zip(batch,reasons,strict=True):
                spec=case['robust']
                key=str(spec['window'][0]) if 'window' in spec else case['key']
                cell=windows.setdefault(key,dict(trials=0,reached=0,pairs=0))
                cell['trials']+=1
                cell['reached']+=int(not data['empty'])
                cell['pairs']+=int(not reason and spec['sign']==1)
            require(sum(v['pairs'] for v in windows.values())==stats[:,0].sum(),'window count')
            result.update(windows=windows,output=fingerprint(checkpoint),pairs=int(stats[:,0].sum()),
                          slide_weights=a[:,slide:slide+2].tolist(),steps=cases[0]['train_budget'])
    return result


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    verified=audit(folder)
    (folder/'checks/rail.json').write_text(json.dumps(verified,indent=2,allow_nan=False)+'\n')
