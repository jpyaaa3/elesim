"""Audit matched terminal damping from delivered sensors and original motor rows."""
from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import read, require, fingerprint
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered
from .go2_robust_rear_replay import replay
from ..experiments.go2_robust_rear_probe import RearProbe
from ..experiments.go2_robust_control import RobustControl


def reconstruct(raw, case, weights, ref):
    spec = dict(case['robust'],path=str(weights))
    control = RobustControl(spec,ref)
    control.actor = RearProbe(dict(case,robust=spec))
    for k,row in enumerate(raw['robust_feedback']):
        arm = raw['rl_sensors'][k]
        control.actor.observe(k,int(arm[1]),arm[2:14].astype(np.float32),
                              arm[14:].astype(np.float32),stamps=raw['rl_clock'][k])
        rpy = row[None,3:6]
        sample = SimpleNamespace(rpy=rpy,rot=Rotation.from_euler('xyz',rpy).inv(),
            world_velocity=row[None,6:9].astype(np.float32),omega=row[None,9:12],
            loads=row[None,12:16].astype(np.float32),q=row[None,16:28].astype(np.float32),
            dq=row[None,28:40].astype(np.float32),feet=row[40:].reshape(1,4,3))
        control.target(k,sample,row[:3],raw['robust_targets'][k,26:38],
                       bool(raw['write'][k,1]),raw['robust_phase'][k])
    return control.export()


def audit(folder,dry):
    plan = folder/'plans/rd01.json'
    sha = fingerprint(plan)
    require(sha=='a24529b273de4db059d0483a88dc274ec3f6ec754bbb2eab526098e8c38d031e','plan')
    weights = folder/'plans/initial.npz'
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        ref = dict(z)
    expected = {r['case']:r for r in read(folder.parent/'ct02/checks/rear.json')['traces']}
    results = []
    for c in read(plan):
        key = c['name'].rsplit('-',1)[0]
        prev = expected[key]
        src = folder.parent/prev['batch']/'results'/(key+'.npz')
        require(fingerprint(src)==prev['sha256'] and c['robust']['sha256']==fingerprint(weights),'source')
        with np.load(src,allow_pickle=False) as z:
            old = dict(z)
        base = json.loads(str(old['case']))
        fixed = {k:v for k,v in base.items() if k not in ('train_slot','train_block','train_budget',
                                                          'branch','train_reserve','training_limit')}
        require(c==dict(fixed,name=c['name'],rear_probe=c['rear_probe']), 'unpaired external inputs')
        path = folder/'results'/(c['name']+'.npz')
        if dry:
            raw = old
        else:
            with np.load(path,allow_pickle=False) as z:
                raw = dict(z)
            require(json.loads(str(raw['case']))==c and str(raw['plan_hash'])==sha,'wrong input')
        delivered(raw,c)
        check = reconstruct(raw,c,weights,ref['feet'])
        extra,log = replay(raw['robust_feedback'],raw['robust_phase'],raw['rl_clock'])
        for field,arr in log.items():
            if arr.dtype.kind in 'US':
                np.testing.assert_array_equal(arr,check[field])
            else:
                np.testing.assert_allclose(arr,check[field],atol=1.e-9,rtol=1.e-9)
        np.testing.assert_allclose(check['rear_base'] + c['rear_probe']*extra[::2],
                                   check['robust_policy_raw'][::2],atol=1.e-10,rtol=1.e-10)
        for field in ('rl_options','rl_index','rl_clock','robust_targets','robust_policy_raw',
                      'rear_base',*log):
            if dry and (field not in raw or (c['rear_probe'] and field.startswith('robust_'))):
                continue
            if check[field].dtype.kind in 'US':
                np.testing.assert_array_equal(check[field],raw[field])
            else:
                np.testing.assert_allclose(check[field],raw[field],atol=1.e-9,rtol=1.e-9)
        tick = int(np.flatnonzero(extra.any(axis=1))[0])
        require(tick==c['n']+prev['start'],'unexpected intervention start')
        row = dict(name=c['name'],start=tick,old_lost=prev['lost'],original=prev['sha256'])
        if not dry:
            if not c['rear_probe']:
                for field in ('rows','write','robust_targets','fault','stages'):
                    np.testing.assert_array_equal(raw[field],old[field])
            else:
                n=min(len(raw['write']),len(old['write']))
                m=np.flatnonzero((raw['write'][:n,7:]!=old['write'][:n,7:]).any(1))
                y=np.flatnonzero((raw['rows'][:n+1,1:56]!=old['rows'][:n+1,1:56]).any(1))
                require(m.size and y.size and m[0]==tick and y[0]==tick+1,'missing motor effect')
            score=rescore(path,c,ref,'candidate')
            row.update(score=score,sha256=fingerprint(path))
        results.append(row)
    return results


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--dry',action='store_true')
    args=parser.parse_args()
    rows=audit(args.folder,args.dry)
    output='dry.json' if args.dry else 'rear.json'
    (args.folder/'checks'/output).write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows:
        score=r.get('score',{})
        print(r['name'],r['start'],len(r['old_lost']),score.get('final_hold'),score.get('violations'))
