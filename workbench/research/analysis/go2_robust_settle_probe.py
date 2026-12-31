"""Registered change to the base settlement action, never counted as learned."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_stable_trials import score
from .go2_robust_training_audit import replay
from .go2_robust_receive_pulse import REVIEW
from ..experiments.go2_robust_settle_shear import SettleProbe


def active(raw):
    probe=SettleProbe()
    phases=raw['robust_phase']
    for k,phase in enumerate(phases):
        probe.step(k,phase,raw['robust_feedback'],phases,raw['rl_clock'],np.zeros(12))
    return np.asarray(probe.log).reshape(-1,25)[:,:13]


def sources(root,job):
    report=read(checked_path(root,'checks/lift-audit.json',REVIEW))
    cohorts={'zy01':('xe01','xe05'),'zy02':('xe06',), 'zy03':('xe01','xe05'),'zy04':('xe06',)}
    parents=('xe01','xf01','xf02','xf03','xe05','xe06','xe07','xe08')
    for batch in cohorts[job]:
        rows=[]
        for r in report:
            if r['branch']!='before' or parents[int(r['job'][-1])-1]!=batch:
                continue
            file=checked_path(root/batch,'results/'+r['name']+'.npz',r['sha'])
            with np.load(file,allow_pickle=False) as z:
                c=json.loads(str(z['case']))
                require(c['split']=='development' and c['boot'] and c['guarded_landing']
                        and c['robust']['path']=='/trial/plans/'+r['actor']+'.npz'
                        and str(z['rl_checkpoint'])==c['robust']['sha256'],'wrong actor')
                trace=active(dict(z))
            rows.append((dict(c,name=batch+'-'+c['name']),file,dict(r,trigger=int(trace[0,0]) if len(trace) else None)))
        selected=[r for r in rows if r[2]['trigger'] is not None]
        controls=[r for r in rows if r[2]['trigger'] is None and r[2]['passed']]
        require(len(rows)=={'xe01':12,'xe05':12,'xe06':14}[batch] and len(selected)=={'xe01':3,'xe05':4,'xe06':3}[batch] and controls,
                'unexpected settlement coverage')
        yield from selected+controls[:1]


def audit(folder):
    pairs=list(sources(folder.parent,folder.name))
    plan=folder/'plans'/(folder.name+'.json')
    require(read(plan)==[p[0] for p in pairs],'wrong plan')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as z:
        stand=dict(z)
    rows=[]
    for c,old,before in pairs:
        actor=checked_path(folder,'plans/'+before['actor']+'.npz',c['robust']['sha256'])
        file=folder/'results'/(c['name']+'.npz')
        with np.load(file,allow_pickle=False) as z,np.load(old,allow_pickle=False) as prev:
            raw=dict(z)
            require(json.loads(str(z['case']))==c and str(z['plan_hash'])==fingerprint(plan)
                    and str(z['rl_checkpoint'])==fingerprint(actor),'different execution')
            diff=contrast(dict(prev),raw,role='shear')
            expected=active(raw)
            log=raw['shear_trace']
            np.testing.assert_allclose(log[:,:13],expected,atol=1.e-10,rtol=0.)
            k=before['trigger']
            if k is None:
                require(not len(log),'unexpected correction')
                for key in ('rows','write','landing_log','robust_targets','fault'):
                    np.testing.assert_array_equal(prev[key],raw[key])
            else:
                require(len(log) and log[0,0]==diff['first_write']==k and diff['next_tick'],
                        'incorrect first motor effect')
                np.testing.assert_array_equal(prev['robust_targets'][:k],raw['robust_targets'][:k])
                np.testing.assert_allclose(prev['robust_targets'][k,26:38],log[0,13:],rtol=0,atol=1.e-9)
                np.testing.assert_allclose(raw['robust_targets'][log[:,0].astype(int),26:38],
                                           log[:,13:]+log[:,1:13],atol=1.e-9,rtol=0.)
        err=replay(raw,c,actor,stand['feet'])
        rows.append(dict(name=c['name'],prior=before['sha'],effect=diff,ticks=len(log),
                         passed_before=before['passed'],after=score(file,c,raw,stand),replay=err))
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder)
    (folder/'checks/shear.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    print(sum(r['passed_before'] for r in rows),sum(r['after']['passed'] for r in rows),len(rows))
