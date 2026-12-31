"""Separate lateral and yaw deceleration for public lateral turns."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_trials import rescore, check_condition
from .go2_robust_training_audit import replay, delivered
from .go2_robust_lift_margin import front_width, lift
from .go2_robust_swing_brake import metrics, plan as original
from ..experiments.go2_robust_lateral_ramp import engage

SCORES='c02e9736c671e91957edacd2e2377fa7335f5d0eac820d40c8d356e0128fddb5'


def parents(root):
    folder=root/'xp04'
    scores=read(checked_path(folder,'checks/swing_brake.json',SCORES))
    for c in original(root):
        if c['swing_brake']!=0:
            continue
        row,=[x for x in scores if x['name']==c['name']]
        file=checked_path(folder,'results/'+c['name']+'.npz',row['sha256'])
        with np.load(file,allow_pickle=False) as z:
            n=c['n']
            u=z['robust_feedback'][n-1,:3]*z['route_log'][n-1,-3:]
            s=z['robust_feedback'][n]
            active=engage(u,s[3:6],s[6:9])
        yield c,row,file,active


def plan(root):
    cases=[]
    for c,row,_,active in parents(root):
        base=c.copy()
        del base['swing_brake']
        for mode in (('lateral','yaw','both') if active else ('both',)):
            cases.append(dict(base,name=c['name'].removesuffix('base')+mode,lateral_ramp=mode))
    require(len(cases)==24,'different activation cohort')
    return cases


def audit(folder):
    root=folder.parent
    registry=folder/'plans/xp13.json'
    expected=plan(root)
    require(read(registry)==expected,'changed roster')
    lookup={c['name'].removesuffix('base'):(c,row,file,active) for c,row,file,active in parents(root)}
    ref='src/home_gait/loaded_stand.npz'
    with np.load(checked_path(folder,ref,fingerprint(root/'xp04'/ref)),allow_pickle=False) as z:
        stand=dict(z)
    out=[]
    for c in expected:
        mode=c['lateral_ramp']
        parent,baseline,file,active=lookup[c['name'].removesuffix(mode)]
        check_condition(parent,c)
        with np.load(file,allow_pickle=False) as z:
            old=dict(z)
        path=folder/'results'/(c['name']+'.npz')
        with np.load(path,allow_pickle=False) as z:
            raw=dict(z)
        require(str(raw['plan_hash'])==fingerprint(registry) and json.loads(str(raw['case']))==c,
                'changed input')
        delivered(raw,c)
        actor=checked_path(folder,'plans/'+Path(c['robust']['path']).name,c['robust']['sha256'])
        error=replay(raw,c,actor,stand['feet'])
        n=c['n']
        u=old['robust_feedback'][n-1,:3]*old['route_log'][n-1,-3:]
        log=raw['lateral_log']
        ages=np.arange(len(raw['write'])-n)
        scale=np.maximum(0.,1.-ages/24.)
        factors=np.repeat(scale[:,None],3,axis=1)
        if active:
            if mode!='yaw':
                factors[:,1]*=scale
            if mode!='lateral':
                factors[:,2]*=scale
        np.testing.assert_allclose(log,np.column_stack((n+ages,np.full(len(ages),active),u*factors)),
                                   rtol=0,atol=1.e-10)
        effect=contrast(old,raw,role='cts_deceleration')
        if active:
            require(effect['first_write']==n+1 and effect['next_tick'],'wrong intervention time')
            np.testing.assert_array_equal(old['robust_policy_raw'][:n+2],raw['robust_policy_raw'][:n+2])
        else:
            for field in ('write','rows','robust_targets','stages','fault'):
                np.testing.assert_array_equal(old[field],raw[field])
        score=rescore(path,c,stand,baseline['role'])
        require(score['independent'] and score['solver_free'],'solver dependence')
        m=metrics(raw,n)
        side=int(np.sign(u[1]))
        out.append(dict(name=c['name'],sha256=fingerprint(path),engaged=active,mode=mode,
                        replay=error,base_pass=baseline['score']['status']=='PASS',score=score,
                        effect=effect,lift=lift(raw,m['second_lift']),
                        front=front_width(raw['rows'][n:n+27],side),**m))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    outputs=audit(folder)
    (folder/'checks/lateral_ramp.json').write_text(json.dumps(outputs,indent=2,allow_nan=False)+'\n')
