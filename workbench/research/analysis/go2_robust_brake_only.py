"""Public diagnostic: refit deceleration only and find exact motor-equivalent traces."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .go2_robust_phase_generalization import observations
from .go2_robust_refit_compare import PARENT, TRAINING, records
from .go2_robust_refit_prefix import check_change, observed_outputs, RobustControl, replay
from .go2_robust_acceptance_registry import fingerprint, read, require
from ..experiments import go2_robust_context as ctx


def update(samples,old,critic):
    examples=[[] for _ in old]
    for _,h,x,gain,value in samples:
        if h%len(ctx.DECISIONS)==3:
            examples[h].append((x,gain,value))
    return ctx.fit_examples(examples,old,critic)


def fit(folder):
    data,_,old,v,both,_=observations(folder)
    w,c,report=update(data,old,v)
    trained=np.arange(len(w))%len(ctx.DECISIONS)==3
    require(report[:,0].sum()==32 and np.all(report[trained,0]==8),'unbalanced brake exposure')
    reg=read(folder/'checks/training.json')
    _,both_v,_=ctx.load(folder/'results'/(reg['role']+'-v3.npz'),reg['stats']['actor'])
    for prior,updated,joint in ((old,w,both),(v,c,both_v)):
        np.testing.assert_allclose(updated[trained],joint[trained],atol=1.e-10,rtol=0)
        np.testing.assert_array_equal(updated[~trained],prior[~trained])
    path=folder/'checks/brake-only.npz'
    sha=fingerprint(path) if path.exists() else ctx.save(path,w,c,3)
    a,b,step=ctx.load(path,sha)
    require(step==3,'incorrect brake update')
    np.testing.assert_array_equal(a,w)
    np.testing.assert_array_equal(b,c)
    return path,sha


def audit(root,group,combined=False):
    require(group in ('phase1','phase2'),'development only')
    jobs=TRAINING[group][:2]
    models={key:fit(root/job) for key,job in zip(('dr','nominal'),jobs)}
    sources=[PARENT[group]]+([group] if combined else [])
    rows={}
    for g in sources:
        report=read(root/'checks'/('replication-'+g+'.json'))
        for (name,key),(c,path,score) in records(root,g,report).items():
            require(c['split']=='development','public only')
            with np.load(path,allow_pickle=False) as z:
                raw=dict(z)
            folder=path.parents[1]
            with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
                feet=z['feet']
            old=replay(raw,c,folder/'plans'/Path(c['robust']['path']).name,feet,return_estimate=True)
            model,sha=models[key]
            actor=RobustControl(dict(mode='context',path=str(model),sha256=sha),feet)
            new=observed_outputs(raw,actor,'context')
            tick=check_change(old,new,(4,) if g==group else (3,),c['n'])
            # Both replays use the same arithmetic. The saved GPU-side
            # outputs can differ from reconstruction by roundoff.
            match=np.array_equal(new['rl_options'][:,2],raw['rl_options'][:,2])
            if match:
                require(tick is None,'matching choices changed targets')
                np.testing.assert_array_equal(new['robust_targets'],old['robust_targets'])
                np.testing.assert_allclose(new['robust_targets'],raw['robust_targets'],rtol=0,atol=1.e-9)
            row=rows.setdefault((name,key),dict(name=name,branch=key,sha=sha,matches=[],sources={}))
            row['sources'][g]=dict(first_tick=tick,release=c['n'],source_sha=fingerprint(path),
                                   original_pass=score['passed'])
            if match:
                row['matches'].append(g)
    require(len(rows)==40,'missing comparison')
    return list(rows.values())


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--combined',action='store_true')
    args=parser.parse_args()
    for group in ('phase1','phase2'):
        rows=audit(args.root,group,args.combined)
        tag='both' if args.combined else 'parent'
        (args.root/'checks'/f'brake-only-{tag}-{group}.json').write_text(
            json.dumps(rows,indent=2,allow_nan=False)+'\n')
        for key in ('dr','nominal'):
            cohort=[r for r in rows if r['branch']==key]
            print(group,key,'identical decisions',sum(bool(r['matches']) for r in cohort),
                  'need physics',[r['name'] for r in cohort if not r['matches']],flush=True)
