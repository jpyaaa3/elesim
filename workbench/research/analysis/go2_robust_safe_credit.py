"""Public-only ablation of preferences inferred from two posture aborts.

Refit the walking block from paired training, keeping the old brake parameters
for isolation. This diagnostic is not a replacement for on-policy training.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from ..experiments import go2_robust_context as context
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_trials import rescore
from .go2_robust_boundary_intervention import registration
from .go2_robust_out_of_sample import REPORTS
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _check
from .go2_robust_walk_support import readout


def exclusions(groups):
    """Keep one-sided safety evidence. Never filter one sign in isolation."""
    return {k for k,values in groups.items() if len(values)==2 and
            all(v=='body_envelope' for v in values)}


def refit(root):
    folder=root/'xc01'
    report=read(checked_path(folder,'checks/training.json',REPORTS['xc01']))
    def path(name):
        return checked_path(folder,name,report['files']['xc01/'+name])
    def load(name):
        return context.load(path(name),report['files']['xc01/'+name])
    plan={c['name']:c for c in read(path('plans/xc01.json'))}
    batch=[]
    failed=defaultdict(list)
    for record in report['trials']:
        c=plan[record['case']]
        if c['train_block']!=0:
            continue
        require(c['split']=='train' and c['robust']['explore']<3,'unexpected training case')
        with np.load(path('results/'+c['name']+'.credit.npz'),allow_pickle=False) as z:
            batch.append((c,dict(z)))
        if record['used']:
            if record['fault']:
                with np.load(path('results/'+c['name']+'.npz'),allow_pickle=False) as z:
                    require(str(z['fault'])==record['fault'],'fault mismatch')
            failed[c['robust']['noise']].append(record['fault'])
    remove=exclusions(failed)
    w,v,stage=load('plans/initial.npz')
    old_w,old_v,one=load('results/dr-1216201-v1.npz')
    final,critic,two=load('results/dr-1216201-v2.npz')
    require((stage,one,two)==(0,1,2),'unexpected updates')
    a,b,before=context.improve(batch,w,v)
    np.testing.assert_allclose(a,old_w,atol=1e-11,rtol=0)
    np.testing.assert_allclose(b,old_v,atol=1e-11,rtol=0)
    remaining=[(c,d) for c,d in batch if c['robust']['noise'] not in remove]
    x,y,after=context.improve(remaining,w,v)
    changed=np.flatnonzero(before[:,0]!=after[:,0])
    require(len(remove)==1 and changed.tolist()==[7] and before[7,0]==4 and after[7,0]==3,
            'unexpected intervention scope')
    np.testing.assert_array_equal(old_w[changed],final[changed])
    final[changed]=x[changed]
    critic[changed]=y[changed]
    return final,critic,two,sorted(remove)


def parents(root,job):
    if job=='xs01':
        data=registration('xp03')[:3]
    elif job=='xs02':
        data=('xf01','15539de8974fe62007649157a6130e6c1a72d08cd4c60aaa94e4e56dbd0e2e4c',
              '25ff2156d463e128bc419a17953d2f2b3dcd086fc1249146785f52d8de2d03af')
    else:
        raise ValueError('only registered public inputs')
    source,digest,report=data
    prior=root/source
    plan=read(checked_path(prior,'plans/'+source+'.json',digest))
    scores=read(checked_path(prior,'checks/domains.json',report))
    require(scores['plan']==digest,'wrong report')
    cases=[c for c in plan if c['name'].endswith('--dr') and c['key'] in ('WQ','WE')]
    require(len(cases)==(1 if job=='xs01' else 4),'missing public inputs')
    for c in cases:
        require(c['split']=='development' and 'ablate' not in c,'wrong source')
        row,=[s for s in scores['rows'] if s['condition']+'--dr'==c['name']]
        yield c,checked_path(prior,'results/'+c['name']+'.npz',row['scores']['dr']['sha256'])


def plan(folder,stage=False):
    actor=folder/'plans/filtered.npz'
    w,v,n,removed=refit(folder.parent)
    if stage and not actor.exists():
        context.save(actor,w,v,n)
    digest=fingerprint(actor)
    aa,bb,nn=context.load(actor,digest)
    np.testing.assert_allclose(aa,w,rtol=0,atol=1.e-11)
    np.testing.assert_allclose(bb,v,rtol=0,atol=1.e-11)
    require(nn==n,'stage mismatch')
    cases=[]
    for c,path in parents(folder.parent,folder.name):
        with np.load(path,allow_pickle=False) as z:
            opts=z['rl_options']
            chosen=[o for o in opts if context.head(int(o[1]),o[7:])==7]
            require(chosen,'missing steer')
            print(c['name'],removed,len(chosen),sum(o[2] for o in chosen),
                  sum(w[7]@o[7:]>0 for o in chosen))
        spec=dict(c['robust'],path='/trial/plans/filtered.npz',sha256=digest)
        cases.append(dict(c,name=c['name']+'--filtered',robust=spec))
    return cases


def score(file,c,actor,stand,plan_sha):
    with np.load(file,allow_pickle=False) as z:
        raw=dict(z)
    require(str(raw['plan_hash'])==plan_sha and fingerprint(actor)==c['robust']['sha256'],'trial mismatch')
    info=_check(raw,dict(c,boot=True),learned=True)
    error=replay(raw,c,actor,stand['feet'])
    motion=rescore(file,c,stand,'development')
    require(motion['solver_free'] and motion['independent'],'solver dependence')
    support=readout(raw,c['n']) if len(raw['rows'])>=c['n']+32 else None
    return raw,dict(sha256=fingerprint(file),motion=motion,issues=info['issues'],replay=error,
                    support=support,passed=motion['status']=='PASS' and not info['issues'])


def audit(folder):
    root=folder.parent
    cases=plan(folder)
    registry=folder/'plans'/(folder.name+'.json')
    require(cases==read(registry),'changed inputs')
    rows=[]
    for c,(base,file) in zip(cases,parents(root,folder.name),strict=True):
        src=file.parents[1]
        ref='src/home_gait/loaded_stand.npz'
        with np.load(checked_path(folder,ref,fingerprint(src/ref)),allow_pickle=False) as z:
            stand=dict(z)
        old,before=score(file,base,src/'plans/xc01.npz',stand,fingerprint(src/'plans'/(src.name+'.json')))
        new,after=score(folder/'results'/(c['name']+'.npz'),c,folder/'plans/filtered.npz',stand,fingerprint(registry))
        for key in ('initial_hash','command_hash','environment_hash'):
            require(before['motion'][key]==after['motion'][key],'changed '+key)
        effect=contrast(old,new,role='development',shared_weights=False)
        tick=effect['first_write']
        require(tick is None or effect['next_tick'],'unconfirmed physical change')
        if tick is not None:
            np.testing.assert_array_equal(old['robust_feedback'][:tick+1],new['robust_feedback'][:tick+1])
            np.testing.assert_array_equal(old['robust_targets'][tick,26:38],new['robust_targets'][tick,26:38])
            idx=np.flatnonzero(new['rl_options'][:,0]<=tick)
            require(len(idx)>0,'motor without action')
            u,v=old['rl_options'][idx],new['rl_options'][idx]
            np.testing.assert_array_equal(u[:,:2],v[:,:2])
            np.testing.assert_array_equal(u[:,7:],v[:,7:])
            changed=[o for o in v[u[:,2]!=v[:,2]]]
            require(changed and all(context.head(int(o[1]),o[7:])==7 for o in changed),'action mismatch')
        rows.append(dict(name=c['name'],before=before,after=after,effect=effect))
    return rows


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    folder=cli.parse_args().folder
    result=audit(folder)
    (folder/'checks/filtered.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
