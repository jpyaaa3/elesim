"""Matched public probe of a fixed tilt basis during two-foot support and transfer."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_refit_compare import records
from .go2_robust_stable_trials import score
from .go2_robust_training_audit import replay
from .go2_robust_lift_audit import lifts
from ..experiments.go2_robust_support_couple import request
from ..experiments.go2_robust_rear_damping import _arms_and_jacobian


COHORT = {'yk01':('xe01','xe05'), 'yk02':('xf03','xe08'), 'yk03':('xe01','xe05'), 'yk04':('xf03','xe08')}


def proposed(raw):
    obs,clock = raw['robust_feedback'],raw['rl_clock'][:,1]
    for k in np.flatnonzero(raw['robust_targets'][:,1]):
        phase = raw['robust_phase'][k]
        value = request(k,phase,obs[k],obs[k-1],clock[k],clock[k-1])
        if value is not None:
            yield int(k),value


def sources(root,job):
    for group,batch in zip(('aligned','second'),COHORT[job],strict=True):
        rep = read(root/'checks'/('replication-'+group+'.json'))
        reference = False
        for (name,label),(case,path,baseline) in sorted(records(root,group,rep).items()):
            if path.parents[1].name!=batch:
                continue
            with np.load(path,allow_pickle=False) as z:
                first = next(proposed(dict(z)),None)
            if first is None:
                if reference:
                    continue
                reference = True
            actor = Path(case['robust']['path']).stem
            require(case['guarded_landing'] and case['split']=='development'
                    and not case.get('ablate') and case['robust']['mode']=='context','wrong branch')
            row = dict(actor=actor,passed=baseline['passed'],sha=fingerprint(path),
                       first=None if first is None else first[0])
            yield dict(case,name=batch+'-'+case['name'],boot=True),path,row
        require(reference,'missing unchanged control')


def verify_force(current,prior,age,phase,delta,force,torque):
    feet,jac = _arms_and_jacobian(current[16:28].reshape(3,4))
    rot = Rotation.from_euler('xyz',[*current[3:5],0.])
    v = Rotation.from_euler('z',-current[5]).apply(current[6:9])
    resultant = force.sum(axis=0)
    m = np.cross(rot.apply(feet),force).sum(axis=0)
    demand = 20*current[3:5]+current[9:11]*[2.,3.5]
    floor = np.minimum(prior[12:16],current[12:16]+age*np.minimum(current[12:16]-prior[12:16],0.))
    if phase!='transfer':
        floor[('FL','FR','RL','RR').index(phase[-2:])] = 0.
    use = np.hypot(np.linalg.norm(force[:,:2],axis=1)/.06,force[:,2]/.12)
    require(abs(resultant[2])<1.e-8 and abs(m[2])<1.e-8 and m[:2]@demand>=-1.e-9
            and resultant[:2]@v[:2]>=-1.e-8 and np.max(abs(delta))<=.00500001
            and np.all(use<=np.maximum(0.,floor-5.)+1.e-8),'invalid additional wrench')
    np.testing.assert_allclose(m[:2],torque,rtol=0.,atol=1.e-8)
    np.testing.assert_allclose(np.einsum('lij,li->lj',jac,rot.inv().apply(force)).ravel()/90.,
                               delta,rtol=0.,atol=1.e-9)


def check_trace(raw):
    trace = raw['couple_trace']
    expected = list(proposed(raw))
    require(trace.shape==(len(expected),39),'missing support record')
    obs,clock = raw['robust_feedback'],raw['rl_clock'][:,1]
    for (k,(delta,force,torque)),row in zip(expected,trace,strict=True):
        require(k==row[0] and not np.any(obs[k,:3]), 'wrong correction time')
        np.testing.assert_allclose(row[1:13],delta,atol=1.e-9,rtol=0.)
        np.testing.assert_allclose(row[25:],np.r_[force.ravel(),torque],atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(raw['robust_targets'][k,26:38],row[13:25]+delta,atol=1.e-9,rtol=0.)
        verify_force(obs[k],obs[k-1],k-clock[k],raw['robust_phase'][k],delta,force,torque)
    return [k for k,_ in expected]


def audit(folder):
    pairs = list(sources(folder.parent,folder.name))
    plan = folder/'plans'/(folder.name+'.json')
    require(read(plan)==[p[0] for p in pairs],'changed plan')
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        stand=dict(z)
    report=[]
    for c,old,before in pairs:
        actor=checked_path(folder,'plans/'+before['actor']+'.npz',c['robust']['sha256'])
        file=folder/'results'/(c['name']+'.npz')
        with np.load(file,allow_pickle=False) as z,np.load(old,allow_pickle=False) as prev:
            raw=dict(z)
            require(json.loads(str(z['case']))==c and str(z['plan_hash'])==fingerprint(plan)
                    and str(z['rl_checkpoint'])==fingerprint(actor),'different execution')
            effect=contrast(dict(prev),raw,role='support_couple')
            active=check_trace(raw)
            k=before['first']
            if k is None:
                require(not active,'unexpected correction')
                for key in ('rows','write','landing_log','robust_targets','fault'):
                    np.testing.assert_array_equal(prev[key],raw[key])
            else:
                require(active and active[0]==effect['first_write']==k and effect['next_tick'],
                        'missing or late support effect')
                np.testing.assert_array_equal(prev['robust_targets'][k,26:38],z['couple_trace'][0,13:25])
                np.testing.assert_array_equal(prev['robust_targets'][:k],z['robust_targets'][:k])
                for key in ('rows','robust_policy_raw','rl_clock','robust_feedback'):
                    np.testing.assert_array_equal(prev[key][:k+1],raw[key][:k+1])
            prior_peak=np.max(abs(prev['rows'][c['n']:,4:6]),axis=0)
        err=replay(raw,c,actor,stand['feet'])
        result=score(file,c,raw,stand)
        report.append(dict(name=c['name'],prior=before['sha'],effect=effect,active=active,
                           prior_peak_deg=prior_peak.tolist(),
                           current_peak_deg=np.max(abs(raw['rows'][c['n']:,4:6]),axis=0).tolist(),
                           passed_before=before['passed'],after=result,events=lifts(raw,c),replay=err))
    return report


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    folder=cli.parse_args().folder
    rows=audit(folder)
    (folder/'checks/support.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    for row in rows:
        print(row['name'],row['passed_before'],row['after']['passed'],len(row['active']))
