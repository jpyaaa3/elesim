"""Audit final swing load evidence and the transition to the new reference."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import require, read, fingerprint
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered, replay


def last_foot(raw):
    log = raw['landing_log']
    last, = [r for r in log if r[4]==1 and r[7] and int(r[5]).bit_count()==3]
    i, k = int(last[3]), int(last[0])+5
    require(int(last[5]) == 15^(1<<i), 'incomplete last support set')
    fb = raw['robust_feedback']
    loads = fb[k-1:k+1,12+i]
    feet = fb[k,40:].reshape(4,3)[:,2]
    gap = feet[i]-np.median(np.delete(feet,i))
    prev,t = raw['rl_clock'][k-1:k+1,1].astype(int)
    eligible = bool(t==prev+1 and max(loads)<=5. and gap>.005)
    return np.r_[k,t,i,6,12,loads,gap,eligible]


def audit(folder):
    prior = folder.parent/'aq05'
    plan = folder/'plans'/'aq06.json'
    sha = fingerprint(plan)
    require(sha=='81c9598c9d39f2fa619792552021e320024be7ec2a884245399852edc18712f7','plan')
    originals = {r['name']:r for r in read(prior/'checks/ramp.json')}
    parents = {p['name']:p for p in read(prior/'plans/aq05.json') if p['lateral_ramp_probe']==-2}
    expected = {(name,on) for name,p in parents.items() for on in (False,True) if on or p['n']==365}
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        stand = dict(z)
    out = []
    for case in read(plan):
        name, enabled = case['name'], case['destination_probe']
        parent = name.rsplit('-',1)[0]
        expected.remove((parent,enabled))
        p = parents[parent]
        require(case==dict(p,name=name,destination_probe=enabled), 'changed trial')
        baseline = prior/'results'/(parent+'.npz')
        path = folder/'results'/(name+'.npz')
        actor = folder/'plans'/Path(p['robust']['path']).name
        require(fingerprint(actor)==p['robust']['sha256'] and
                fingerprint(baseline)==originals[parent]['sha256'],'input digest')
        with np.load(path,allow_pickle=False) as z, np.load(baseline,allow_pickle=False) as old:
            raw = dict(z)
            require(json.loads(str(raw['case']))==dict(case,boot=True) and
                    str(raw['plan_hash'])==sha, 'trial registration')
            delivered(raw,case)
            err = replay(raw,case,actor,stand['feet'])
            record, = raw['destination_log']
            np.testing.assert_allclose(record[:9],last_foot(old),atol=1e-7,rtol=1e-7)
            np.testing.assert_allclose(record[:9],last_foot(raw),atol=1e-7,rtol=1e-7)
            k = int(record[0])
            span = float(1000*np.linalg.norm(record[9:11]-record[12:14]))
            length = min(len(old['write']),len(raw['write']))
            diff = np.flatnonzero((raw['write'][:length,7:]!=old['write'][:length,7:]).any(1))
            motion = np.flatnonzero((raw['rows'][:length+1,1:56]!=old['rows'][:length+1,1:56]).any(1))
            if not enabled or not record[8]:
                for field in ('write','rows','stages','fault','robust_targets','landing_log'):
                    np.testing.assert_array_equal(raw[field],old[field])
            else:
                require(diff.size and motion.size and k<=diff[0]<=k+6 and motion[0]==diff[0]+1,
                        'missing motor effect')
        role = 'off' if 'ablate' in p else 'dr' if 'ct01' in name else 'nominal'
        score = rescore(path,p,stand,role)
        out.append(dict(name=name,sha256=fingerprint(path),replay_error=err,span_mm=span,
                        decision=k,first_motor=int(diff[0]) if diff.size else None,score=score))
    require(not expected,'missing case')
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    result=audit(folder)
    (folder/'checks/destination.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for r in result:
        s=r['score']
        print(r['name'],r['decision'],r['first_motor'],round(r['span_mm'],2),
              round(s['roll'],2),s.get('final_hold','aborted'),s['status'],s['reason'])
