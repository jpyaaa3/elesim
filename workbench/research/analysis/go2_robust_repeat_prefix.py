"""Separate first motor-target effects of sustained decisions and their learned refit."""
import argparse
import json
from pathlib import Path
import numpy as np

from .go2_robust_brake_recheck import parents, observed_outputs, RobustControl
from .go2_robust_acceptance_registry import checked_path, require, fingerprint, read
from ..experiments.go2_robust_repeat_plan import RepeatReplay


def difference(a,b):
    gap=np.max(abs(a['robust_targets'][:,38:]-b['robust_targets'][:,38:]),axis=1)
    changed=np.flatnonzero(gap>1.e-9)
    return int(changed[0]) if len(changed) else None


def simulate(raw,c,feet,actor):
    spec=dict(c['robust'],path=str(actor),sha256=fingerprint(actor))
    ctrl=RobustControl(spec,feet)
    ctrl.actor=RepeatReplay(spec)
    return observed_outputs(raw,ctrl,'context')


def run(root,jobs,refit=False):
    out=[]
    for c,path,actor,r in parents(root):
        job='ur'+actor.stem[2:]
        if job not in jobs:
            continue
        folder=root/job
        require(c['split']=='development' and 'ablate' not in c and
                fingerprint(folder/'plans/initial.npz')==fingerprint(actor),'different parent')
        with np.load(path) as z, np.load(folder/'src/home_gait/loaded_stand.npz') as s:
            raw,feet=dict(z),s['feet']
        baseline=observed_outputs(raw,RobustControl(dict(c['robust'],path=str(actor)),feet),'context')
        np.testing.assert_allclose(baseline['robust_targets'],raw['robust_targets'],atol=1.e-9,rtol=0)
        held=simulate(raw,c,feet,actor)
        change=difference(baseline,held)
        choices=held['rl_options']
        velocity=choices[choices[:,1]==2]
        require(len(velocity)==2 and velocity[1,-1]==1,'not one decision after transfer')
        require(change is None or velocity[1,0]<change<c['n'],'unexpected effect of option duration')
        row=dict(job=job,name=r['name'],key=c['key'],source=r['sha'],passed_before=r['passed'],
                 duration_first=change,chosen=int(velocity[1,0]),before=int(velocity[1,2]))
        if refit:
            report=read(folder/'checks/training.json')
            new=checked_path(folder,'results/'+report['role']+'-v3.npz',report['stats']['actor'])
            fitted=simulate(raw,c,feet,new)
            other=fitted['rl_options']
            v=other[other[:,1]==2]
            np.testing.assert_array_equal(v[:,0],velocity[:,0])
            learned=difference(held,fitted)
            require(learned is None or velocity[1,0]<=learned<c['n'],'effect before learned choice')
            require(learned is None or v[1,2]!=velocity[1,2], 'unexplained refit')
            row.update(refit_first=learned, combined_first=difference(baseline,fitted),
                       after=int(v[1,2]),actor=report['stats']['actor'])
        out.append(row)
    for j in jobs:
        rows=[r for r in out if r['job']==j]
        require(len(rows)==20,'missing public trial')
        key='combined_first' if refit else 'duration_first'
        changed=[r for r in rows if r[key] is not None]
        name='repeat-prefix' if refit else 'duration-prefix'
        (root/j/'checks'/(name+'.json')).write_text(json.dumps(rows,indent=1)+'\n')
        print(j,len(changed),sum(not r['passed_before'] for r in changed),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('jobs',nargs='+',choices=['ur01','ur02','ur03','ur04'])
    p.add_argument('--refit',action='store_true')
    args=p.parse_args()
    run(args.root,args.jobs,args.refit)
