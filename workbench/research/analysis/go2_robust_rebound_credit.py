"""Inspect delivered angular motion before Stand is revoked, training split only."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require, digest
from .go2_robust_acceptance_trials import reference, stand_window
from .go2_lateral_support import physical
from ..experiments.go2_robust_context import head, load
from ..experiments.go2_robust_phase_pair import PINS


def prefix_id(raw,k):
    h=sha256()
    for key in ('rows','robust_feedback','rl_clock','robust_phase','rl_sensors'):
        h.update(raw[key][:k+1].tobytes())
    h.update(raw['write'][:k].tobytes())
    h.update(raw['robust_targets'][k,26:38].tobytes())
    return h.hexdigest()


def detect(s):
    # Low body speed makes a false arrival possible. No Stand bit, command age,
    # sensor truth or future outcome is provided to this predicate.
    return bool(s[12:16].min()>5 and np.linalg.norm(s[6:9]) < .025
                and .035 < np.linalg.norm(s[9:12]) < .10)


def branch(raw,c,stand,actors):
    rows=raw['rows']
    n=c['n']
    out=dict(name=c['name'],key=c['key'],release=n,trigger=None,revoked=None,action=None)
    if len(rows)!=n+221:
        return dict(out,label='partial')
    failures,_=physical(rows[n:],reference(raw,c,stand))
    _,issues=stand_window(rows[n+1:,9]>0,n)
    out['label']=issues[0][1] if issues else 'stand_ok'
    if out['label']=='stand_revoked':
        r=issues[0][0]
        require(failures['omega'][r-n],'new revocation mechanism')
        out.update(revoked=r,rate=float(np.linalg.norm(rows[r,17:20])))
    options=raw['rl_options']
    hits=np.flatnonzero(options[:,1]==5)
    require(len(hits)<=1,'expected a single settlement decision')
    if not len(hits):
        return out
    o=options[hits[0]]
    k=int(o[0])
    require(k>=n and k%2==0 and raw['robust_phase'][k]=='settle'
            and raw['rl_index'][k//2,5]==hits[0], 'wrong decision time')
    obs=raw['robust_feedback'][k]
    features=o[7:]
    h=head(5,features)
    out.update(action=k,selected=int(o[2]),explored=bool(o[4]==.5),head=h,
               observation=digest(features.tolist()),trigger=detect(obs),
               speed=float(np.linalg.norm(obs[6:9])),omega=float(np.linalg.norm(obs[9:12])),
               age=int(k-raw['rl_clock'][k,3]),prefix=prefix_id(raw,k),
               margins={job:float(w[h]@features) for job,w in actors.items()})
    if out['revoked'] is not None:
        v=rows[out['revoked'],17:20]
        out['lead']=out['revoked']-k
        out['cosine']=float(obs[9:12]@v/max(1.e-12,np.linalg.norm(obs[9:12])*np.linalg.norm(v)))
    return out


def audit(root):
    regs={j:read(checked_path(root/j,'checks/training.json',pin)) for j,pin in PINS.items()}
    actors={j:load(root/j/'results'/(r['role']+'-v2.npz'),r['stats']['actor'])[0]
            for j,r in regs.items()}
    result=[]
    for job,reg in regs.items():
        def path(name):
            return checked_path(root/job,name,reg['files'][job+'/'+name])
        cases={c['name']:c for c in read(path('plans/'+job+'.json'))}
        with np.load(path('src/home_gait/loaded_stand.npz'),allow_pickle=False) as z:
            stand=dict(z)
        for t in reg['trials']:
            if not t['used']:
                continue
            c=cases[t['case']]
            require(c['split']=='train' and digest(c)==t['registration_sha256'],'not training')
            with np.load(path('results/'+c['name']+'.npz'),allow_pickle=False) as z:
                r=branch(z,c,stand,actors)
            result.append(dict(job=job,pair=c['robust']['noise'],**r))
    return result


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    root=cli.parse_args().root
    records=audit(root)
    (root/'checks/rebound-credit.json').write_text(json.dumps(records,indent=1,allow_nan=False)+'\n')
    print(Counter((r['label'],r['trigger']) for r in records))
