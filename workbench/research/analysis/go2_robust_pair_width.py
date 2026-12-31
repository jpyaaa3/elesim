"""Replay public V3 foot spacing interventions and matched negative controls."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_stable_trials import score
from .go2_robust_training_audit import replay
from .go2_robust_refit_compare import records
from ..experiments.go2_robust_pair_width import WidthProbe

REPORTS = ('ce2fafad22d9ffc4b407e1fb39d485a8ab444ad5c5c7e84effdd56398a14a1a9',
           'd800fcc12ee8b3f88a80200f7545f294e460282b954670f58f0ba2a34d04d882')


def active(raw,feet,probe_type=WidthProbe):
    probe=probe_type()
    phases,feedback,clock=raw['robust_phase'],raw['robust_feedback'],raw['rl_clock']
    for k,phase in enumerate(phases):
        probe.step(k,phase,feedback,phases,clock,np.zeros(12),feet)
    return np.asarray(probe.log).reshape(-1,25)[:,:13]


def preview(root):
    rows=[]
    for i,digest in enumerate(REPORTS,1):
        group='phase'+str(i)
        report=read(checked_path(root,'checks/replication-'+group+'.json',digest))
        for c,f,m in records(root,group,report).values():
            batch=f.parents[1]
            with np.load(f) as raw,np.load(batch/'src/home_gait/loaded_stand.npz') as ref:
                trace=active(raw,ref['feet'])
            trigger=int(trace[0,0]) if len(trace) else None
            require(trigger is None or 97<=trigger-c['n']<120,'wrong correction window')
            rows.append(dict(batch=batch.name,name=c['name'],actor=Path(c['robust']['path']).stem,
                             sha=fingerprint(f),passed=m['passed'],reason=m['reason'],trigger=trigger))
    require(len(rows)==80 and sum(r['trigger'] is not None for r in rows)==13,'coverage')
    return rows


def sources(root,job):
    report=read(checked_path(root,'checks/width-preview.json','2714e03f5b1070e6d1efb85914283aa28014cca914a4b734aa0914ad24b4613c'))
    batches={'wi01':('zv01','zv05'),'wi02':('zv02','zv06'),'wi04':('zv04','zv08')}[job]
    rows=[r for r in report if r['batch'] in batches]
    selected=[r for r in rows if r['trigger'] is not None]
    controls=[r for r in rows if r['trigger'] is None and r['passed']]
    for r in selected+controls[:1]:
        batch=root/r['batch']
        file=checked_path(batch,'results/'+r['name']+'.npz',r['sha'])
        with np.load(file) as z:
            c=json.loads(str(z['case']))
            require(c['split']=='development' and c['boot'] and c['guarded_landing']
                    and str(z['rl_checkpoint'])==c['robust']['sha256'],'unexpected trial')
        yield dict(c,name=r['batch']+'-'+c['name']),file,r


def audit(folder,source_fn=sources,probe_type=WidthProbe,score_fn=score):
    pairs=list(source_fn(folder.parent,folder.name))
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
            diff=contrast(dict(prev),raw,role='width')
            expected=active(raw,stand['feet'],probe_type)
            log=raw['width_trace']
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
                         passed_before=before['passed'],after=score_fn(file,c,raw,stand),replay=err))
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder)
    (folder/'checks/width.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    print(sum(r['passed_before'] for r in rows),sum(r['after']['passed'] for r in rows),len(rows))
