"""Compare measured slide inputs, retraining and actual outputs on public sweeps."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_rail import rail, plan, scenario, certify, measured


def variants(w):
    masked=w.copy()
    masked[:,-6:-4]=0.
    return {'trained':w,'masked':masked}


def registration(folder,stage=False):
    root=folder.parent
    base=plan(root/'ra01')
    require(base==read(root/'ra01/plans/ra01.json'),'changed development controls')
    source=root/'ra02'
    verified=read(source/'checks/rail.json')
    require(verified['plan']==fingerprint(source/'plans/ra02.json') and
            verified['steps']==27840 and verified['certificate']==rail.CERT,'missing training audit')
    models={'before':root/'ra01/plans/initial.npz'}
    with rail.active():
        old=rail.ctx.load(models['before'],verified['source'])
        w,v,k=rail.ctx.load(source/'results/rail-2141-v3.npz',verified['output'])
        require(k==old[2]+1,'wrong update')
        parameters={'before':old,**{key:(a,v,k) for key,a in variants(w).items()}}
        specs={}
        for label,(actor,critic,n) in parameters.items():
            file=folder/'plans'/(label+'.npz')
            if stage and not file.exists():
                rail.ctx.save(file,actor,critic,n)
            sha=fingerprint(file)
            a,b,m=rail.ctx.load(file,sha)
            require(m==n and np.array_equal(actor,a) and np.array_equal(critic,b),'incorrect control')
            specs[label]=dict(mode='context',path='/trial/plans/'+file.name,sha256=sha)
    cases=[]
    for i in range(8):
        # First four have an existing warm-start trace. Avoid repeating it.
        if i<4:
            case=base[i]
            labels=['trained','off','masked']
        else:
            case=scenario(certify(),('WQ','WE')[i%2],i,214300+i,switch=i>=6)
            labels=['before','trained','off','masked']
        start=i%len(labels)
        for label in labels[start:]+labels[:start]:
            row=dict(case,split='development',film=False,name=f'sweep-{i}--{label}',
                     robust=specs['trained' if label=='off' else label])
            if label=='off':
                row['ablate']='off'
            cases.append(row)
    return cases


def audit(folder):
    from .go2_robust_acceptance_trials import rescore, check_condition
    from .go2_robust_acceptance_contribution import contrast
    from .go2_robust_training_sensors import _check
    from .go2_robust_training_audit import replay
    registered=registration(folder)
    path=folder/'plans/ra03.json'
    require(registered==read(path),'changed contrast')
    prior=folder.parent/'ra01'
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        stand=dict(z)
    results=[]
    with rail.active():
        for i in range(8):
            controls=[(folder,c) for c in registered if c['name'].startswith(f'sweep-{i}--')]
            if i<4:
                controls.append((prior,read(prior/'plans/ra01.json')[i]))
            group={}
            targets={}
            traces={}
            for owner,c in controls:
                role=c['name'].split('--')[-1] if owner==folder else 'before'
                c=dict(c,boot=True)
                file=owner/'results'/(c['name']+'.npz')
                model=owner/'plans'/Path(c['robust']['path']).name
                with np.load(file,allow_pickle=False) as z:
                    raw=dict(z)
                require(str(raw['plan_hash'])==fingerprint(owner/'plans'/(owner.name+'.json')),
                        'wrong plan')
                info=_check(raw,c,learned=True,off=role=='off')
                error=replay(raw,c,model,stand['feet'])
                check_condition(controls[0][1],c)
                motion=rescore(file,c,stand,role)
                traces[role]=raw
                require(motion['solver_free'] and motion['independent'],'solver dependence')
                targets[role]=raw['robust_targets'][:,14:26]
                if role=='off':
                    require(not targets[role].any(),'masked residual leakage')
                group[role]=dict(sensors=info,motion=motion,arm=measured(raw),replay=error,
                                 sha256=fingerprint(file),passed=motion['status']=='PASS' and not info['issues'])
            for key in ('masked','before','off'):
                group[key]['motor_effect']=contrast(traces['trained'],traces[key],role='off',
                                                    shared_weights=key=='off')
                n=min(len(targets[key]),len(targets['trained']))
                d=abs(targets[key][:n]-targets['trained'][:n])
                changed=np.flatnonzero((d>1e-9).any(axis=1))
                group[key].update(common_ticks=n,changed_ticks=len(changed),
                                  first_change=int(changed[0]) if len(changed) else None,
                                  max_applied_delta_rad=float(d.max(initial=0.)))
            results.append(group)
    return dict(plan=fingerprint(path),rows=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    report=audit(folder)
    (folder/'checks/contrast.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
