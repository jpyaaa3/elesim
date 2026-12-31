"""A causal development probe on every prior first-handover veto and unchanged controls."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_stable_trials import score
from .go2_robust_training_audit import replay
from .go2_robust_lift_audit import lifts
from ..experiments.go2_robust_receive_pulse import pulse, LEG_ORDER

REVIEW='a47ccb893df4a1cd012b3ab9c917db2d2427838785ce2944965792cd16034957'
COHORT={'zl01':('xe01','xe05'),'zl02':('xf03','xe08'),'zl03':('xe06',)}


def trigger(row):
    return next((e['tick'] for e in row['events'] if len(e['done'])==1 and
                 e['step']==1 and not e['approved']),None)


def sources(root, job):
    report=read(checked_path(root,'checks/lift-audit.json',REVIEW))
    parents=('xe01','xf01','xf02','xf03','xe05','xe06','xe07','xe08')
    base=[r for r in report if r['branch']=='before']
    require(len(base)==80 and sum(trigger(r) is not None for r in base)==7,'unexpected audit')
    for batch in COHORT[job]:
        rows=[r for r in base if parents[int(r['job'][-1])-1]==batch]
        controls=[r for r in rows if r['passed'] and trigger(r) is None]
        selected=[r for r in rows if trigger(r) is not None]+controls[:1]
        require(controls and len(selected)>1,'incomplete veto cohort')
        for r in selected:
            file=checked_path(root/batch,'results/'+r['name']+'.npz',r['sha'])
            with np.load(file,allow_pickle=False) as z:
                c=json.loads(str(z['case']))
                require(c['guarded_landing'] and c['split']=='development' and c['boot']
                        and c['robust']['path']=='/trial/plans/'+r['actor']+'.npz'
                        and str(z['rl_checkpoint'])==c['robust']['sha256'],'different actor')
            yield dict(c,name=batch+'-'+c['name']),file,r


def check_trace(raw, kp):
    trace = raw['receive_trace']
    expected=[]
    for k in np.flatnonzero(raw['robust_targets'][:,1]):
        obs=raw['robust_feedback'][k]
        delta=pulse(raw['landing_log'],k,obs[3:6],obs[16:28],kp)
        if delta.any():
            expected.append((k,delta))
    require(trace.shape==(len(expected),25) and len(expected)<=6, 'unlogged pressure change')
    for (k,delta),row in zip(expected,trace,strict=True):
        require(k==row[0] and np.max(abs(delta))<=.018,'pressure outside limits')
        np.testing.assert_allclose(row[1:13],delta,atol=1e-9,rtol=0)
        np.testing.assert_allclose(raw['robust_targets'][k,26:38],row[13:]+delta,atol=1e-9,rtol=0)
    return [int(k) for k,_ in expected]


def audit(folder):
    pairs=list(sources(folder.parent,folder.name))
    plan=folder/'plans'/(folder.name+'.json')
    require(read(plan)==[p[0] for p in pairs],'changed plan')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as z:
        stand=dict(z)
    report=[]
    for c,old,before in pairs:
        actor=checked_path(folder,'plans/'+before['actor']+'.npz',c['robust']['sha256'])
        file=folder/'results'/(c['name']+'.npz')
        with np.load(file,allow_pickle=False) as z,np.load(old,allow_pickle=False) as prev:
            raw=dict(z)
            require(json.loads(str(z['case']))==c and str(z['plan_hash'])==fingerprint(plan)
                    and str(z['rl_checkpoint'])==fingerprint(actor),'different execution')
            effect=contrast(dict(prev),raw,role='pressure')
            active=check_trace(raw,stand['kp'][LEG_ORDER])
            t=trigger(before)
            if t is None:
                require(not active,'unexpected correction')
                for key in ('rows','write','landing_log','robust_targets','fault'):
                    np.testing.assert_array_equal(prev[key],raw[key])
            else:
                k=c['n']+t
                require(active and active[0]==effect['first_write']==k and effect['next_tick'],
                        'missing or late pressure')
                np.testing.assert_array_equal(prev['robust_targets'][k,26:38],z['receive_trace'][0,13:])
                np.testing.assert_array_equal(prev['robust_targets'][:k],z['robust_targets'][:k])
        err=replay(raw,c,actor,stand['feet'])
        result=score(file,c,raw,stand)
        events=lifts(raw,c)
        report.append(dict(name=c['name'],prior=before['sha'],effect=effect,active=active,
                           passed_before=before['passed'],after=result,events=events,replay=err))
    return report


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    folder=cli.parse_args().folder
    rows=audit(folder)
    (folder/'checks/pulse.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    for row in rows:
        print(row['name'],row['passed_before'],row['after']['passed'],row['active'])
