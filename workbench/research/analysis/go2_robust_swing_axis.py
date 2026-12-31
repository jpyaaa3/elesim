"""Signed final swing trials, restricted to previously exposed forward stops."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_brake_swap import (read, checked_path, require, fingerprint, immutable,
                                    check_pair, plan, v)
from ..experiments.go2_robust_brake_swap import SwingAxis

REPORT = '868e5d13f578a8e9814e16fac00d6001bea54eb7d07b818d4277658dbec7f343'


def cases(prior):
    for c in plan(prior):
        if c['r_swap']=='both':
            for label, sign in (('zero',0),('restore',1),('reverse',-1)):
                yield dict(c, name=label+'-'+c['name'], r_axis_direction=sign)


class Probe:
    start = .2

    def goals(self,*args):
        return np.zeros((1,12)),np.array([True]),np.array([False])


def replay(raw, n, sign):
    probe = SwingAxis(Probe(), sign)
    h = np.array([float(raw['r_heading'])])
    for t,r in enumerate(raw['rows'][n:-1],0):
        if not 69<=t<=79:
            continue
        quat = Rotation.from_euler('xyz',r[4:7],degrees=True).as_quat()
        body = np.r_[r[1:4],quat[[3,0,1,2]]][None]
        probe.goals(np.array([t*.01]),r[None,20:32],None,None,
                    r[44:56].reshape(1,4,3),r[None,10:14],body,h)
    return np.asarray(probe.trace)


def audit(folder,prior,dry):
    parent=folder.parent/'jg24'
    src=read(checked_path(parent,'checks/assessment.json',REPORT))
    hashes={r['name']:r['sha256'] for r in src}
    registry=folder/'plans/jg25.json'
    roster=list(cases(prior))
    require(len(roster)==21 and read(registry)==roster,'wrong cohort')
    ref=v._load(folder/'src/home_gait/loaded_stand.npz')
    results=[]
    for c in roster:
        name=c['name']
        base=name.split('-',1)[1]
        p=checked_path(parent,'results/'+base+'.npz',hashes[base])
        old=v._load(p)
        n=c['n']
        sign=c['r_axis_direction']
        path=p if dry else folder/'results'/(name+'.npz')
        raw=old if dry else v._load(path)
        trace=replay(raw,n,sign)
        require(len(trace)>=3 and trace[2,0]==71 and trace[2,2]==1 and
                np.max(abs(trace[:,4:]))<=.035,'unexpected swing')
        if not dry:
            require(json.loads(str(raw['case']))==c and str(raw['plan_hash'])==fingerprint(registry),
                    'unregistered trial')
            np.testing.assert_allclose(raw['r_swing_axis'][:len(trace)],trace,atol=2.e-6,rtol=0)
            require(not raw['r_swing_axis'][len(trace):,4:].any(),'late command')
        effect=check_pair(raw,old,n,sign and not dry)
        if sign and not dry:
            require(effect['first_write']==71,'wrong first intervention')
        score,issues=v.home_score(path,c,n)
        if score['completed']:
            ready=v.measured_stop(raw['rows'],ref)
            np.testing.assert_array_equal(ready,raw['rows'][:,9])
            hold,extra=v.stand_window(ready[n+1:],n)
            score.update(hold)
            issues.extend(extra)
        results.append(dict(name=name,sha256=fingerprint(path),effect=effect,
                            score=score,violations=sorted(issues),shift_mm=1000*trace[2,3]*sign,
                            passed=bool(score['completed'] and not issues)))
    return results


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('prior',type=Path)
    cli.add_argument('--prepare',action='store_true')
    args=cli.parse_args()
    f=args.folder
    if args.prepare:
        (f/'plans').mkdir(parents=True,exist_ok=True)
        immutable(f/'plans/jg25.json',list(cases(args.prior)),create=True)
    rows=audit(f,args.prior,args.prepare)
    path=f/'checks'/('dry.json' if args.prepare else 'assessment.json')
    path.write_text(json.dumps(rows,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
    print(len(rows),sum(x['passed'] for x in rows),[round(x['shift_mm'],2) for x in rows[1::3]])
