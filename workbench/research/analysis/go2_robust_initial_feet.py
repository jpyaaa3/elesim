"""Public development contrast for a sensor-calibrated landing footprint."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_trials import rescore, check_condition
from .go2_robust_order_effect import deadline
from .go2_robust_training_audit import delivered, replay

PARENT='b83523d81a71483bdfd35380fe9552612cd8543a49b58805911ad292f0cc2b8f'


def parents(root):
    d=root/'xv01'
    scores=read(checked_path(d,'checks/assessment.json',PARENT))['rows']
    plan=d/'plans/xv01.json'
    cases=read(plan)
    require(len(cases)==len(scores)==18,'incomplete parents')
    for c in cases:
        role={'off':'off','xb01':'dr','xb02':'nominal'}[c['name'].split('-')[-1]]
        score,=[r for r in scores if r['condition']==c['name'].split('-')[1]
                and r['role'].split('-')[0]==role]
        f=checked_path(d,'results/'+c['name']+'.npz',score['sha256'])
        with np.load(f,allow_pickle=False) as z:
            require(str(z['plan_hash'])==fingerprint(plan) and json.loads(str(z['case']))==dict(c,boot=True),
                    'changed registration')
            x=z['robust_feedback'][0]
            require(min(x[12:16])>5 and np.ptp(x[42::3])<.01 and abs(x[3:5]).max()<=.06
                    and np.linalg.norm(x[6:9])<.02 and np.linalg.norm(x[9:12])<.08,'unsettled start')
        yield c,score,f


def plan(root):
    return [dict(c,name=c['name'].replace('xv01-','xp16-'),initial_feet=True)
            for c,_,_ in parents(root)]


def verify_targets(z,ref):
    r=z['rows'][0]
    initial=Rotation.from_euler('xyz',r[4:7],degrees=True).inv().apply(r[44:56].reshape(4,3)-r[1:4])
    np.testing.assert_allclose(z['initial_xy'],initial[:,:2],atol=1e-7,rtol=0)
    targets=z['initial_targets']
    require(targets.shape==(9,3),'no calibrated touchdown')
    rot=Rotation.from_euler('xyz',targets[0])
    diff=z['initial_xy']-ref['feet'][:,:2]
    delta=rot.apply(np.column_stack((diff,np.zeros(4))))
    delta[:,2]=0
    np.testing.assert_allclose(targets[5:]-targets[1:5],delta,atol=1e-10,rtol=0)
    return float(np.linalg.norm(delta,axis=1).max()*1000)


def audit(folder):
    root=folder.parent
    registry=folder/'plans/xp16.json'
    cases=plan(root)
    require(read(registry)==cases,'changed roster')
    ref='src/home_gait/loaded_stand.npz'
    with np.load(checked_path(folder,ref,fingerprint(root/'xv01'/ref)),allow_pickle=False) as z:
        stand=dict(z)
    result=[]
    for c,(original,baseline,file) in zip(cases,parents(root),strict=True):
        check_condition(original,c)
        path=folder/'results'/(c['name']+'.npz')
        with np.load(path,allow_pickle=False) as z,np.load(file,allow_pickle=False) as old:
            raw=dict(z)
            require(str(raw['plan_hash'])==fingerprint(registry) and json.loads(str(raw['case']))==dict(c,boot=True)
                    and str(raw['rl_checkpoint'])==c['robust']['sha256'],'changed input')
            delivered(raw,c)
            mm=verify_targets(raw,stand)
            model=checked_path(folder,'plans/'+Path(c['robust']['path']).name,c['robust']['sha256'])
            error=replay(raw,c,model,stand['feet'])
            effect=contrast(raw,dict(old),role='initial_feet')
            t=effect['first_write']
            require(t is None or (t>=c['n']+24 and effect['next_tick']),'premature change')
            upto=t+1 if t is not None else len(old['rows'])
            np.testing.assert_array_equal(old['rows'][:upto],raw['rows'][:upto])
            diag=deadline(raw,c,stand)
        score=rescore(path,c,stand,baseline['role'])
        require(score['independent'] and score['solver_free'],'solver dependence')
        result.append(dict(name=c['name'],sha256=fingerprint(path),delta_mm=mm,replay=error,
                           effect=effect,baseline=baseline['status'],score=score,settling=diag))
    return result


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    folder=cli.parse_args().folder
    rows=audit(folder)
    (folder/'checks/initial-feet.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows:
        print(r['name'],r['baseline'],r['score']['status'],r['score']['reason'],r['effect']['first_write'])
