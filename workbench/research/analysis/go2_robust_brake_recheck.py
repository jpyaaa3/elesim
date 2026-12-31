"""Replay the first effect of decision expiry without inferring future physics."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .go2_robust_first_descent import PARENTS, REVIEW, read, checked_path, require
from .go2_robust_training_audit import RobustControl, observed_outputs
from ..experiments.go2_robust_brake_recheck import RecheckPolicy


def assess(raw, c, actor, reference):
    spec=dict(c['robust'],path=str(actor))
    require(spec['mode']=='context' and c['split']=='development' and 'ablate' not in c,
            'wrong actor source')
    ctrl=RobustControl(spec,reference)
    ctrl.actor=RecheckPolicy(spec)
    est=observed_outputs(raw,ctrl,'context')
    n=c['n']
    t=n+12+n%2
    original=raw['rl_options']
    old=original[original[:,1]==3]
    choices=est['rl_options']
    new=choices[choices[:,1]==3]
    require(len(old)==1 and len(new) in (1,2), 'unexpected brake option count')
    np.testing.assert_allclose(old,new[:1],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(choices[choices[:,0]<t],original[original[:,0]<t],atol=1.e-9,rtol=0)
    diff=np.max(abs(est['robust_targets'][:,38:]-raw['robust_targets'][:,38:]),axis=1)
    require(diff[:t].max()<1.e-9,'early target change')
    first=np.flatnonzero(diff>1.e-9)
    change=bool(new[-1,2]!=old[0,2])
    require(bool(first.size)==change and (not change or first[0]==new[-1,0]>=t), 'unexplained target')
    return dict(first_option=int(old[0,2]),next_option=int(new[-1,2]),changed=change,
                chosen=int(new[-1,0]-n) if len(new)==2 else None,
                first_delta_rad=float(diff[first[0]]) if change else 0.)


def parents(root):
    for r in read(checked_path(root,'checks/lift-audit.json',REVIEW)):
        if r['branch']=='before':
            job=PARENTS[int(r['job'][-1])-1]
            folder=root/job
            path=checked_path(folder,'results/'+r['name']+'.npz',r['sha'])
            with np.load(path,allow_pickle=False) as raw:
                c=json.loads(str(raw['case']))
            actor=checked_path(folder,'plans/'+r['actor']+'.npz',c['robust']['sha256'])
            yield c,path,actor,r


def preview(root):
    rows=[]
    for c,path,actor,r in parents(root):
        with np.load(path,allow_pickle=False) as z, np.load(path.parents[1]/'src/home_gait/loaded_stand.npz') as s:
            result=assess(dict(z),c,actor,s['feet'])
        rows.append(dict(name=r['name'],source=path.parents[1].name,passed=r['passed'],**result))
    require(len(rows)==80,'incomplete public comparison')
    return rows


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    root=cli.parse_args().root
    rows=preview(root)
    (root/'checks/brake-recheck.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    print(len(rows),sum(x['changed'] for x in rows),sum(x['changed'] and not x['passed'] for x in rows))
