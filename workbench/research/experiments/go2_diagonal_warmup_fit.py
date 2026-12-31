"""Fit an auxiliary left brake after reflecting only the stationary warmup policy."""
import argparse
from pathlib import Path
import numpy as np
import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','out','seed'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--population',type=int,default=20)
    parser.add_argument('--iterations',type=int,default=9)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--trust',action='store_true')
    parser.add_argument('--library',type=Path,help='Initialize from feasible left trials in this outcome library')
    parser.add_argument('--batch',type=int,default=0)
    args=parser.parse_args()
    if args.trust and (not (args.resume or args.library) or args.population<12):
        parser.error('trust refinement requires a checkpoint and at least 12 candidates')
    imp.KNOTS=imp.FINE_KNOTS
    starts=imp.STARTS
    reflected=True
    if args.library:
        generator=np.random.default_rng(46719)
        for _ in range(args.batch+1):
            starts=[(w+int(generator.choice([-1,0,0,0,1])),h+generator.uniform(-.007,.007)) for w,h in imp.STARTS]
        reflected=args.batch%2==0
    pop=args.population
    lanes=[start for start in starts for _ in range(pop)]
    n=len(lanes)*2
    plant=imp.Plant(len(lanes))
    actor=imp.DiagonalPolicy(args.actor)
    rng=np.random.default_rng(92917)
    with np.load(args.seed) as data:
        original=dict(data)
    original_curves=np.concatenate((original['coefficients'],original['geometry'][:,:,None]),axis=2)
    shape=original_curves.shape[-3:]
    best=np.zeros((len(starts),2,*shape))
    limits=np.broadcast_to([10.,.25,12.,12.],(n,4)).copy()
    score=np.full((len(starts),2),np.inf)
    proposals=None
    if args.resume:
        with np.load(args.resume) as data:
            best=np.concatenate((data['coefficients'],data['geometry'][:,:,None]),axis=2)
            score=data['left_scores'].copy()
            bounds=data['limits'].copy()
        limits[:,2:]=np.broadcast_to(bounds[:,None],(len(starts),pop,2,2)).reshape(n,2)
    if args.library:
        with np.load(args.library) as library:
            outcome=library['outcomes'][args.batch*8:args.batch*8+8]
            for g,k in np.ndindex(score.shape):
                m=outcome[g,:,k]
                valid=(m[:,2:4]<=1.).all(1)&(m[:,4]==0)
                j=np.where(valid,np.maximum(m[:,0],m[:,1]),np.inf).argmin()
                best[g,k]=library['curves'][j,k]
    args.out.mkdir(parents=True,exist_ok=True)
    for it in range(args.iterations):
        samples=np.repeat(best[:,None],pop,axis=1)
        for j in range(1,pop):
            if it==0 and j<=len(original_curves):
                samples[:,j]=original_curves[j-1]
            else:
                magnitude=(.5,1.5,3.,6.)[j%4]
                noise=rng.normal(size=(len(starts),2,*shape))
                if j%3==0: noise[:,:,:,2:]=0.
                if j%3==1: noise[:,:,3:-1]=0.
                samples[:,j]+=magnitude*noise
        if args.trust:
            half=(pop-6)//2
            epsilon=(.035,.08,.16)[it%3]
            perturb=rng.normal(size=(len(starts),half,2,*shape))
            samples[:]=best[:,None]
            samples[:,1:1+half]+=epsilon*perturb
            samples[:,1+half:1+2*half]-=epsilon*perturb
            if proposals is not None:
                samples[:,-5:]=proposals
        if args.library and it==0:
            samples[:,-1]=0.
        samples=np.clip(samples,-16,16)
        study=imp.FitStudy(args.reference,samples.reshape(n,*shape),limits)
        replay(args.actor,args.out/'scratch',lanes,brake_study=study,plant=plant,policy=actor,
               left_only=True,reflect_left_warmup=reflected)
        m=study.metrics.reshape(len(starts),pop,2,5)
        centers=study.impulse.onset.reshape(len(starts),pop,2,-1)[:,0]
        if it==0 and not args.resume:
            bounds=m[:,-1 if args.library else 0,:,2:4].copy()
            limits[:,2:]=np.broadcast_to(bounds[:,None],m.shape[:3]+(2,)).reshape(n,2)
        excess=np.maximum(0,m[:,:,:,2:4]/bounds[:,None]-1).sum(-1)
        severity=np.maximum(m[:,:,:,0]/10.,m[:,:,:,1]/.25)
        cost=severity + (excess>0)*(2+8*excess) + (1-m[:,:,:,4])*6
        if args.library:
            cost=np.where((excess==0)&(m[:,:,:,4]>0),severity,np.inf)
        if args.trust:
            proposals=np.repeat(best[:,None],5,axis=1)
            response=study.response.reshape(len(starts),pop,2,-1)
        for g,k in np.ndindex(score.shape):
            if args.trust:
                y=response[g,:,k].copy()
                if args.library and it==0:
                    # The first study was constructed before the matched baseline
                    # distances were available. Renormalize its last two outputs.
                    y[:,-2:]=m[g,:,k,2:4]/bounds[g,k]
                step=imp.constrained_step(y[0],y[1:half+1],y[1+half:1+2*half],
                                          perturb[g,:,k],epsilon)
                for j,scale in enumerate((.12,.30,.65,1.,1.5)):
                    proposals[g,j,k]=best[g,k]+scale*step
            win=cost[g,:,k].argmin()
            if cost[g,win,k]<score[g,k]:
                best[g,k]=samples[g,win,k]
                score[g,k]=cost[g,win,k]
        np.savez_compressed(args.out/'augmentation.npz',centers=centers,coefficients=best[:,:,:-1],
                            geometry=best[:,:,-1],left_scores=score,limits=bounds)
        print('iteration',it+1,'left augmented passes',int((score<=1).sum()),'max',score.max(),flush=True)


if __name__=='__main__':
    main()
