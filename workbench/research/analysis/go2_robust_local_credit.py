"""Audit unsupported linear action reversals on disjoint paired training draws."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_phase_transfer import observations, require, evaluate, summarize


def estimates(x, X, y, prior):
    """Compare the actual ridge update to local return differences with positive weights."""
    require(len(X)>=3 and len(X)==len(y) and np.isfinite(X).all() and
            np.isfinite(y).all() and np.isfinite(x).all(),'invalid paired decision')
    d=np.sum((X[:,None]-X[None,:])**2,axis=-1)
    scale=np.median(d[np.triu_indices(len(X),1)])
    if scale<=0:
        scale=1.
    query=np.sum((X-x)**2,axis=1)
    weights=np.exp(-.5*(query-query.min())/scale)
    local=float(np.average(y,weights=weights))
    # Recompute rather than subtract to avoid cancellation on high-return falls.
    keep=~np.eye(len(X),dtype=bool)
    scores=[float(np.average(y[m],weights=weights[m])) for m in keep if weights[m].sum()>0.]
    stable=(len(scores)==len(X) and float(query.min())<=scale and
            (min(scores)>0 or max(scores)<0))
    ridge=float(x@prior+x@np.linalg.solve(X.T@X+.5*np.eye(len(x)),X.T@(y-X@prior)))
    return dict(ridge=ridge,local=local,stable=bool(stable),low=float(y.min()),high=float(y.max()),
                outside=ridge<y.min().item() or ridge>y.max().item())


def audit(root):
    jobs={j:observations(root/j) for j in ('zq01','zq02','zq03','zq04')}
    out={}
    for a,b in [('zq01','zq03'),('zq02','zq04'),('zq03','zq01'),('zq04','zq02')]:
        data,_,old,_,actual,_=jobs[a]
        target=jobs[b]
        rows=evaluate(jobs[a],target)
        local=[]
        for r,(_,h,x,adv,_),label in zip(rows,target[0],target[1],strict=True):
            matched=[v for v in data if v[1]==h]
            X=np.stack([v[2] for v in matched])
            y=np.array([v[3] for v in matched])
            s=estimates(x,X,y,old[h])
            np.testing.assert_allclose(s['ridge'],actual[h]@x,atol=1e-10,rtol=0)
            take=s['local']>0 if s['stable'] else r['before']
            delta=int(take)-int(r['before'])
            diff=int(label['on']['passed'])-int(label['off']['passed'])
            local.append(dict(r,after=take,gain=delta*adv,pass_delta=delta*diff,estimates=s))
        out[a+'-on-'+b]=dict(ridge=summarize(rows),local=summarize(local),rows=local,
                              outside=sum(r['estimates']['outside'] for r in local))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    result=audit(root)
    (root/'checks/local-credit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name,r in result.items():
        print(name,r['outside'],r['ridge'],r['local'])
