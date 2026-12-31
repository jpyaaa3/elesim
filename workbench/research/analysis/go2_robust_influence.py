"""Leave one full matched training pair out and rescore observed public decisions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from ..experiments import go2_robust_context as context
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_out_of_sample import REPORTS


def regress(x, y):
    require(x.ndim==2 and y.shape==(len(x),) and np.isfinite(x).all()
            and np.isfinite(y).all(),'invalid observations')
    return np.linalg.solve(x.T@x+.5*np.eye(x.shape[1]),x.T@y)


def sensitivity(x, y, test):
    """Remove the whole row, including its contribution to the Gram matrix."""
    require(len(x)>0 and test.ndim==2 and test.shape[1]==x.shape[1] and np.isfinite(test).all(),
            'no training or wrong observation')
    keep=np.arange(len(x))
    w=regress(x,y)
    loo=np.stack([regress(x[keep!=i],y[keep!=i]) for i in keep])
    return test@w, test@loo.T, np.einsum('ij,ij->i',x,loo)


def training(folder):
    job=folder.name
    require(job in ('xc01','xc02','xc03','xc04'),'not a crossed training folder')
    report=folder/'checks/training.json'
    if job in REPORTS:
        require(fingerprint(report)==REPORTS[job],'changed training report')
    meta=read(report)
    def path(name):
        return checked_path(folder,name,meta['files'][job+'/'+name])
    plan={c['name']:c for c in read(path('plans/'+job+'.json'))}
    actor=meta['stats']['actor']
    w,v,n=context.load(path('plans/initial.npz'),meta['stats']['initialization'])
    require(n==0 and not w.any() and not v.any(),'expected zero start')
    examples=defaultdict(list)
    for block in range(2):
        batch=[]
        used=[]
        for record in meta['trials']:
            c=plan[record['case']]
            require(c['split']=='train' and c['branch']==meta['role'],'non-training input')
            if c['train_block']!=block:
                continue
            with np.load(path('results/'+c['name']+'.credit.npz'),allow_pickle=False) as z:
                batch.append((c,dict(z)))
            used.append(record['used'])
        _,reasons=context.matched(batch)
        require([not r for r in reasons]==used,'changed training selection')
        w,v,_=context.improve(batch,w,v)
        checkpoint='results/'+meta['role']+f'-v{block+1}.npz'
        ww,vv,stage=context.load(path(checkpoint),meta['files'][job+'/'+checkpoint])
        np.testing.assert_allclose(w,ww,rtol=0,atol=1.e-10)
        np.testing.assert_allclose(v,vv,rtol=0,atol=1.e-10)
        require(stage==block+1,'wrong update')
        pairs=defaultdict(dict)
        for (c,d),ok in zip(batch,used,strict=True):
            if ok:
                i,=d['experiment']
                opt=d['options'][i]
                pairs[c['robust']['noise']][int(opt[2])]=(opt,d['returns'][i])
        for noise,pair in pairs.items():
            (o,a),(_,b)=pair[0],pair[1]
            h=context.head(int(o[1]),o[7:])
            examples[h].append((noise,o[7:],b-a))
    require(fingerprint(path(checkpoint))==actor and set(examples)==set(range(len(w))),'missing actor rows')
    return actor,examples


def observed(root,job,actor):
    cohorts=('xe01','xf01','xf02','xf03') if job in ('xc01','xc02') else ('xe05','xe06','xe07','xe08')
    for label in cohorts:
        folder=root/label
        plan=folder/'plans'/(label+'.json')
        outputs={name:digest for digest,name in (s.split() for s in (folder/'logs'/(label+'.outputs')).read_text().splitlines())}
        for c in read(plan):
            if 'ablate' in c or c['robust']['sha256']!=actor:
                continue
            require(c['split']=='development' and 'explore' not in c['robust'],'wrong evaluation split')
            name='results/'+c['name']+'.npz'
            with np.load(checked_path(folder,name,outputs[name]),allow_pickle=False) as z:
                require(str(z['plan_hash'])==fingerprint(plan) and str(z['rl_checkpoint'])==actor
                        and json.loads(str(z['case']))==dict(c,boot=True),'unregistered policy')
                yield c['name'],z['rl_options']


def analyze(root,job):
    actor,examples=training(root/job)
    events=defaultdict(list)
    trials=dict(observed(root,job,actor))
    require(len(trials)==20,'incomplete comparisons')
    for name,options in trials.items():
        for o in options:
            events[context.head(int(o[1]),o[7:])].append((name,o))
    rows=[]
    for h,group in sorted(examples.items()):
        ids,x,y=zip(*group)
        obs=events[h]
        test=np.array([o[7:] for name,o in obs]).reshape(-1,len(x[0]))
        score,reduced,held=sensitivity(np.stack(x),np.array(y),test)
        np.testing.assert_allclose(score,[o[3] for name,o in obs],rtol=0,atol=1.e-10)
        enabled=score>0
        np.testing.assert_array_equal(enabled,[o[2] for name,o in obs])
        flip=(reduced>0)!=enabled[:,None]
        rows.append(dict(head=h,family=context.FAMILIES[h//len(context.DECISIONS)],
                         channel=context.DECISIONS[h%len(context.DECISIONS)],
                         ids=ids,gains=y,held=held.tolist(),count=len(obs),on=int(enabled.sum()),
                         fragile=int(flip.any(1).sum()),fragile_on=int((enabled&flip.any(1)).sum()),
                         flips=flip.sum(0).tolist(),changes=[dict(name=name,tick=int(o[0]),on=bool(o[2]),
                         removed=[ids[i] for i in np.flatnonzero(mask)])
                         for (name,o),mask in zip(obs,flip,strict=True) if mask.any()]))
    return dict(actor=actor,job=job,cases=list(trials),rows=rows)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('jobs',nargs='+')
    args=cli.parse_args()
    for job in args.jobs:
        result=analyze(args.root,job)
        (args.root/job/'checks/influence.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        for phase in (False,True):
            sel=[x for x in result['rows'] if (x['head']%9 in (3,4,5,6))==phase]
            print(job,'stop' if phase else 'walk',
                  {k:sum(row[k] for row in sel) for k in ('count','on','fragile','fragile_on')})
