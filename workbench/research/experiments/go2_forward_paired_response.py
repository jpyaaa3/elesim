"""Estimate the remaining boundary turn and its signed derivative from matched interventions."""
import argparse
import json
from pathlib import Path

import numpy as np
from go2_forward_entry_placement import PHASES,basis


def designs(policy,first,end):
    return [dict(policy,entry_branch=[cycle,k,d]) for cycle in range(first,end)
            for k in range(len(PHASES)) for d in (0.,2.,-2.)]


def paired(folder,k):
    policies=json.loads((folder/'candidates.json').read_text())
    # Recorded candidate configs repeat for each requested bank.
    with np.load(folder/'entry-response.npz') as data:
        x=data[f'state{k}'].reshape(12,len(policies),4,-1)
        y=data[f'delta{k}'].reshape(12,len(policies),4)
        u=data[f'action{k}'].reshape(y.shape)
    xrows=[]; yrows=[]; slopes=[]
    groups=np.array([p['entry_branch'] for p in policies])
    for cycle in np.unique(groups[:,0]).astype(int):
        ids=np.flatnonzero((groups[:,0]==cycle)&(groups[:,1]==k)).reshape(3,-1)
        z,pos,neg=ids
        np.testing.assert_allclose(x[cycle,z],x[cycle,pos],atol=3.e-5,rtol=1.e-5)
        np.testing.assert_allclose(x[cycle,z],x[cycle,neg],atol=3.e-5,rtol=1.e-5)
        delta=u[cycle,pos]-u[cycle,neg]
        np.testing.assert_allclose(delta,4.)
        xrows.extend(x[cycle,z].reshape(-1,x.shape[-1]))
        yrows.extend(y[cycle,z].ravel())
        slopes.extend(((y[cycle,pos]-y[cycle,neg])/delta).ravel())
    return np.array(xrows),np.array(yrows),np.array(slopes)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--policy',type=Path)
    cli.add_argument('--cycles',nargs=2,type=int)
    cli.add_argument('--samples',nargs='+',type=Path)
    args=cli.parse_args()
    if args.policy:
        args.out.write_text(json.dumps(designs(json.loads(args.policy.read_text()),*args.cycles)))
        return
    rng=np.random.default_rng(167)
    model={}
    for k,phase in enumerate(PHASES):
        x,y,g=map(np.concatenate,zip(*(paired(p,k) for p in args.samples)))
        # The unperturbed branch gives the angle still to travel. The matched
        # positive and negative branches supply the local response in deg/mm.
        valid=(x[:,1]>.25)&(abs(y)<6)&np.isfinite(g)
        x,y,g=x[valid],y[valid],g[valid]
        model[f'mean{k}']=x.mean(0)
        model[f'scale{k}']=np.maximum(x.std(0),.002)
        model[f'projection{k}']=rng.normal(0,.22,(x.shape[1],48))
        model[f'bias{k}']=rng.normal(0,.5,48)
        b=basis(model,k,x)
        coeff=np.linalg.solve(b.T@b+np.eye(b.shape[1])*.8,b.T@np.column_stack([y,8*g]))
        model[f'coef{k}']=coeff
        print(phase,len(x),'gain range',np.percentile(g,[10,50,90]),'rms',
              np.mean((b@coeff[:,0]-y)**2)**.5)
    np.savez_compressed(args.out,**model)


if __name__=='__main__':
    main()
