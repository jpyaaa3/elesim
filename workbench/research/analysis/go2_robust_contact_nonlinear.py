"""Offline causal contact estimate across training seeds, no controller changes."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from scipy.special import expit

from .go2_robust_contact_estimate import inputs,collect,require


def impact(obs,clock,write,k):
    """Augment measured vertical motion with a short history of unloading."""
    x=inputs(obs,clock,write,k)[1]
    loads=np.maximum(obs[k[:,None]-np.arange(6),12:16],0.)
    height=obs[k[:,None]-np.arange(6),42:52:3]*1000.
    # Repeated timestamps must not count twice toward an impulse.
    t=clock[k[:,None]-np.arange(6),1]
    valid=np.column_stack((np.ones(len(k),bool),np.diff(t,axis=1)<0))
    peak=loads.max(axis=1)
    recent=loads[:,0]
    impulse=(loads*valid[:,:,None]).sum(axis=1)*.01
    return np.concatenate([x,np.stack([peak/100.,recent/(peak+1.),impulse,
        (loads[:,1]-recent)/50.,height[:,0]-height.min(axis=1),
        height[:,0]-height[:,2],height[:,0]-height[:,4]],axis=2)],axis=2)


def train(x,y):
    require(x.ndim==2 and y.shape==(len(x),) and 0<y.sum()<len(x),'bad contact samples')
    rng=np.random.default_rng(122201)
    avg=x.mean(axis=0)
    scale=np.maximum(.1,x.std(axis=0))
    data=np.clip((x-avg)/scale,-8.,8.)
    weights=[rng.normal(size=(x.shape[1],32))/np.sqrt(x.shape[1]),np.zeros(32),
             rng.normal(size=(32,1))/np.sqrt(32),np.array([np.log(y.mean()/(1.-y.mean()))])]
    first=[np.zeros_like(w) for w in weights]
    second=[np.zeros_like(w) for w in weights]
    tick=0
    for _ in range(16):
        order=rng.permutation(len(data))
        for j in range(0,len(order),256):
            ix=order[j:j+256]
            b=data[ix]
            w,a,v,d=weights
            h=np.tanh(b@w+a)
            g=(expit(h@v+d)-y[ix,None])/len(ix)
            z=(g@v.T)*(1-h*h)
            tick+=1
            for i,grad in enumerate([b.T@z,z.sum(0),h.T@g,g.sum(0)]):
                first[i]=.9*first[i]+.1*grad
                second[i]=.999*second[i]+.001*grad**2
                weights[i]-=.003*(first[i]/(1-.9**tick))/(np.sqrt(second[i]/(1-.999**tick))+1.e-8)
    return dict(avg=avg,scale=scale,w=w,a=a,v=v,d=d)


def infer(x,model):
    m=model
    z=np.clip((x-m['avg'])/m['scale'],-8.,8.)
    return expit(np.tanh(z@m['w']+m['a'])@m['v']+m['d'])[...,0]


def evaluate(model,tests):
    x=np.stack([r[-1] for r in tests])
    score=infer(x,model).max(axis=1)
    y=np.array([r[3] for r in tests],bool)
    return dict(positive=int(y.sum()),n=len(y),detected=int(sum(y&(score>=.5))),
                false=int(sum(~y&(score>=.5))),brier=float(np.mean((score-y)**2)),
                decisions=[dict(name=r[0],tick=r[1],lost=r[3],score=float(p)) for r,p in zip(tests,score)])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--support-only',action='store_true')
    args=p.parse_args()
    root=args.root
    suffix='-support' if args.support_only else ''
    data={j:collect(root/j,extra=impact,exclude_swing=args.support_only) for j in ('zq01','zq03','ur01')}
    out={}
    for job,other in [('zq01','zq03'),('zq03','zq01')]:
        batch=data[job][0]
        model=train(batch[1],batch[2])
        file=root/job/f'checks/contact-diagnostic{suffix}.npz'
        np.savez(file,**model)
        with np.load(file,allow_pickle=False) as src:
            restored=dict(src)
        np.testing.assert_array_equal(infer(batch[1],model),infer(batch[1],restored))
        for target in ([other,'ur01'] if job=='zq03' else [other]):
            key=job+'-on-'+target
            out[key]=evaluate(restored,data[target][1])
            print(key,{k:v for k,v in out[key].items() if k!='decisions'},flush=True)
    (root/f'checks/contact-nonlinear{suffix}.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
