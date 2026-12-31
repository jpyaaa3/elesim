"""Audit the effect of replacing the learned brake direction only."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_decel_balance import (sources,checked_path,read,require,fingerprint,RobustControl,
                                       observed_outputs,contrast,score)
from ..experiments.go2_robust_brake_wrench import WrenchPolicy
from ..experiments.go2_robust_brake_probe import BrakeProbe


def inactive(root,job):
    require(job in ('ug01','ug02','ug04'),'unexpected probe')
    for c,path,r in sources(root,job):
        with np.load(path) as z:
            o=z['rl_options']
            b=o[o[:,1]==3]
        require(len(b)==1 and b[0,4]==1 and b[0,2]==int(b[0,3]>0),'not a deterministic choice')
        if b[0,2]==0:
            yield c,path,r


def simulate(z,c,actor,feet,policy):
    spec=dict(c['robust'],path=str(actor))
    control=RobustControl(spec,feet)
    control.actor=policy(spec)
    return observed_outputs(z,control,'context')


def audit(folder,preview):
    probe=folder.name.startswith('ug')
    policy=BrakeProbe if probe else WrenchPolicy
    pairs=list((inactive if probe else sources)(folder.parent,folder.name))
    plan=folder/'plans'/(folder.name+'.json')
    require(read(plan)==[c for c,_,_ in pairs] and pairs,'unexpected public cohort')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as data:
        stand=dict(data)
    rows=[]
    for c,old,r in pairs:
        actor=checked_path(folder,'plans/'+r['actor']+'.npz',c['robust']['sha256'])
        with np.load(old) as data:
            a=dict(data)
        n=c['n']
        origin=simulate(a,c,actor,stand['feet'],policy)
        expected=a['rl_options'].copy()
        if probe:
            expected[expected[:,1]==3,2]=1.
        np.testing.assert_allclose(origin['rl_options'],expected,atol=1.e-9,rtol=0.)
        change=np.flatnonzero(np.max(abs(a['robust_targets'][:,38:]-origin['robust_targets'][:,38:]),axis=1)>1.e-9)
        first=int(change[0]) if change.size else None
        if probe:
            require(first is not None,'no physical counterfactual')
        if first is not None:
            require(first>=n and a['robust_phase'][first]=='decel','non-braking intervention')
        row=dict(probe=probe,name=c['name'],actor=r['actor'],source=r['sha'],passed_before=r['passed'],first=first)
        if not preview:
            path=folder/'results'/(c['name']+'.npz')
            with np.load(path) as data:
                b=dict(data)
            require(json.loads(str(b['case']))==c and str(b['plan_hash'])==fingerprint(plan)
                    and str(b['rl_checkpoint'])==fingerprint(actor),'unregistered replay')
            est=simulate(b,c,actor,stand['feet'],policy)
            for field in ('rl_options','robust_targets','robust_policy_raw','rl_index','rl_clock'):
                np.testing.assert_allclose(est[field],b[field],atol=1.e-9,rtol=1.e-9)
            effect=contrast(a,b,role='brake_wrench')
            require(effect['first_write']==first,'unexpected physical onset')
            if first is None:
                np.testing.assert_array_equal(a['rows'],b['rows'])
            else:
                require(effect['next_tick'] and effect['load_changed'],'missing physical response')
                for field in ('rows','rl_clock','robust_feedback','rl_sensors','robust_phase'):
                    np.testing.assert_array_equal(a[field][:first+1],b[field][:first+1])
                np.testing.assert_array_equal(a['robust_targets'][first,26:38],b['robust_targets'][first,26:38])
            row.update(effect=effect,after=score(path,c,b,stand),
                       tilt_before=np.max(abs(a['rows'][n:,4:6]),axis=0).tolist(),
                       tilt_after=np.max(abs(b['rows'][n:,4:6]),axis=0).tolist())
        rows.append(row)
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    rows=audit(args.folder,args.preview)
    path=args.folder/'checks'/('wrench-preview.json' if args.preview else 'wrench.json')
    path.write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    print(args.folder.name,len(rows),sum(r['passed_before'] for r in rows),
          sum(r['first'] is not None for r in rows),
          sum(r['first'] is not None and not r['passed_before'] for r in rows))
