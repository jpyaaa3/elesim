"""Fit only from paired training credits. Compare first altered servo on public inputs."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from ..experiments.go2_robust_control import RobustControl
from ..experiments.go2_robust_stable_context import StablePolicy, ALL, BRAKE, save, ctx
from .go2_robust_influence import regress,training
from .go2_robust_acceptance_registry import read,require,checked_path,fingerprint
from .go2_robust_training_audit import observed_outputs, replay
from .go2_robust_public_summary import GROUPS


def build(root,job,path,*,full=False):
    heads = ALL if full else BRAKE
    actor,examples=training(root/job)
    report=read(root/job/'checks/training.json')
    weights,critic,stage=ctx.load(root/job/'results'/(report['role']+'-v2.npz'),actor)
    require(stage==2,'unexpected policy')
    groups={}
    for i in heads:
        _,x,y=zip(*examples[i])
        x,y=np.stack(x),np.array(y)
        np.testing.assert_allclose(regress(x,y),weights[i],rtol=0,atol=1e-10)
        keep=np.arange(len(x))
        groups[i]=np.stack([weights[i]]+[regress(x[keep!=j],y[keep!=j]) for j in keep])
    if not path.exists():
        save(path,weights,critic,groups,full=full)
    policy=StablePolicy(dict(mode='context',path=str(path),sha256=fingerprint(path)))
    require(policy.full==full,"wrong consensus mode")
    np.testing.assert_array_equal(weights,policy.w)
    np.testing.assert_array_equal(critic,policy.v)
    for i in heads:
        np.testing.assert_array_equal(groups[i],policy.members[i])
    return policy.sha


def inspect(root,batch,models):
    folder=root/batch
    plan=folder/'plans'/(batch+'.json')
    files={k:v for v,k in (s.split() for s in (folder/'logs'/(batch+'.outputs')).read_text().splitlines())}
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        feet=z['feet']
    rows=[]
    for c in read(plan):
        if 'ablate' in c:
            continue
        job=Path(c['robust']['path']).stem
        spec=models[job]
        path=checked_path(folder,'results/'+c['name']+'.npz',files['results/'+c['name']+'.npz'])
        with np.load(path,allow_pickle=False) as z:
            raw=dict(z)
        require(str(raw['plan_hash'])==fingerprint(plan) and json.loads(str(raw['case']))==dict(c,boot=True)
                and str(raw['rl_checkpoint'])==c['robust']['sha256'],'changed input')
        baseline=replay(raw,c,folder/"plans"/(job+".npz"),feet,return_estimate=True)
        old=RobustControl({"mode":"zero"},feet)
        old.actor=StablePolicy(spec)
        estimate=observed_outputs(raw,old,'context')
        a,b=raw['rl_options'],estimate['rl_options']
        np.testing.assert_array_equal(a[:,:2],b[:,:2])
        np.testing.assert_array_equal(baseline["rl_options"][:,4:],b[:,4:])
        changed=a[:,2]!=b[:,2]
        require(np.all(a[changed,2]==1),'unexpected activation')
        if not old.actor.full:
            require(np.all(np.isin(a[changed,1],[3,4,5,6]))
                    and np.all(a[changed,0]>=c['n']),'unexpected brake activation')
        out=estimate['robust_targets']
        diff=np.flatnonzero(np.any(baseline['robust_targets'][:,38:50]!=out[:,38:50],axis=1))
        first=int(diff[0]) if len(diff) else None
        if first is not None:
            require(changed.any() and first>=a[changed,0].min(),'changed outside brake')
        rows.append(dict(batch=batch,name=c['name'],job=job,sha=fingerprint(path),
                         first_target=first,release=c['n'],changes=a[changed,:2].astype(int).tolist()))
    return rows


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--full', action='store_true')
    args=cli.parse_args()
    root=args.root
    dest=root/'checks'/('consensus' if args.full else 'stable')
    dest.mkdir(exist_ok=True)
    specs={}
    for job in (('xc01','xc02','xc03','xc04') if args.full else ('xc01','xc02')):
        path=dest/(job+'.npz')
        specs[job]=dict(mode='context',path=str(path),sha256=build(root,job,path,full=args.full))
    result=[]
    for batch in GROUPS['aligned'] + (GROUPS['second'] if args.full else ()):
        rows=inspect(root,batch,specs)
        print(batch,len(rows),sum(r['first_target'] is not None for r in rows),flush=True)
        result.extend(rows)
    require(len(result)==(80 if args.full else 40),'missing conditions')
    (dest/'prefix.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
