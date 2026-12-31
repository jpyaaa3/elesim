"""Fit a mirror-canonical correction that varies continuously with the measured stop entry."""
import argparse
from pathlib import Path
import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_cluster_fit import score
from go2_diagonal_mirror import replay
from go2_diagonal_shared_step import shared_step


class EntryPulse(imp.CatchImpulse):
    def __init__(self,base,slope,center,axis):
        super().__init__(base.copy())
        self.slope=slope
        self.center=center
        self.axis=axis
        self.coordinate=np.zeros(len(base))

    def observe(self,time,q,dq,load,goal):
        super().observe(time,q,dq,load,goal)
        ids=np.flatnonzero(time==0)
        if len(ids):
            z=np.clip(np.sum((self.onset[ids]-self.center[ids])*self.axis[ids],axis=1),-1.5,1.5)
            self.coordinate[ids]=z
            self.coefficients[ids]=np.clip(self.coefficients[ids]+z[:,None,None,None]*self.slope[ids],-16,16)


def collect(args,plant,actor,groups,slots,base,slope,center,axis):
    g,pop=base.shape[:2];n=g*len(slots)*pop*2
    def expand(a):
        return np.repeat(a[:,None],len(slots),axis=1).reshape(n,*a.shape[3:])
    b=expand(base);s=expand(slope)
    def feature(a):
        return expand(np.repeat(a[:,None],pop,axis=1))
    pulse=EntryPulse(b,s,feature(center),feature(axis))
    study=imp.FitStudy(args.reference,b,np.tile([10.,.25,12.,12.],(n,1)))
    study.impulse=pulse
    starts=[(int(groups[i,j,0]),groups[i,j,1]) for i in range(g) for j in slots for _ in range(pop)]
    duration=np.array([int(groups[i,j,2]) for i in range(g) for j in slots for _ in range(pop)])
    replay(args.actor,args.out/'scratch',starts,brake_study=study,left_only=True,plant=plant,policy=actor,
           reflect_left_warmup=args.reflected,walk_ticks=duration)
    dims=(g,len(slots),pop,2)
    return (study.metrics.reshape(*dims,5),study.response.reshape(*dims,-1),
            pulse.coordinate.reshape(*dims)[:,:,0],pulse.onset.reshape(*dims,-1)[:,:,0])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','seed','donors','out'):parser.add_argument(name,type=Path)
    parser.add_argument('--reflected',action='store_true')
    parser.add_argument('--iterations',type=int,default=12)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as z:
        best=z['curves'].copy();groups=z['groups'];training=z['centers']
    gain=np.zeros_like(best);g=len(best);shape=best.shape[-3:]
    center=training.mean(1)
    axis=np.zeros_like(center)
    for i,d in np.ndindex(g,2):
        y=training[i,:,d]-center[i,d]
        _,_,v=np.linalg.svd(y,full_matrices=False)
        axis[i,d]=v[0]/max(1.e-4,np.max(np.abs(y@v[0])))
    with np.load(args.donors) as z:donors=z['curves']
    basis=[]
    for d in (0,1):
        flat=donors[:,d].reshape(len(donors),-1)
        _,_,v=np.linalg.svd(flat-flat.mean(0),full_matrices=False)
        basis.append(v[:12].reshape(12,*shape)*np.sqrt(flat.shape[1]))
    half=8;pop=23
    rng=np.random.default_rng(18909)
    plant=imp.Plant(g*3*pop);actor=imp.DiagonalPolicy(args.actor)
    prop=np.repeat(best[:,None],4,axis=1);prop_gain=np.repeat(gain[:,None],4,axis=1)
    for it in range(args.iterations):
        coef=np.repeat(best[:,None],pop,axis=1);slopes=np.repeat(gain[:,None],pop,axis=1)
        coef[:,0]=0.;slopes[:,0]=0.
        probe=rng.normal(size=(g,half,2,*shape))
        weights=rng.normal(size=(g,5,2,12))
        weights/=np.maximum(1.e-9,np.linalg.norm(weights,axis=3,keepdims=True))
        probe[:,:5]=np.einsum('ghdk,dkplj->ghdplj',weights,basis)
        eps=(.10,.28,.55)[it%3]
        coef[:,2:10]+=eps*probe;coef[:,10:18]-=eps*probe
        coef[:,18:22]=prop;slopes[:,18:22]=prop_gain
        slopes[:,22]+=rng.normal(size=gain.shape)*.8
        m,y,coord,x=collect(args,plant,actor,groups,range(3),coef,slopes,center,axis)
        passed,cost=score(m)
        for i,d in np.ndindex(g,2):
            count=passed[i,:,:,d].sum(0)
            win=np.lexsort((cost[i,:,:,d].mean(0),cost[i,:,:,d].max(0),-count))[0]
            best[i,d]=coef[i,win,d];gain[i,d]=slopes[i,win,d]
            target=y[i,:,:,d].copy()
            target[:,:,-2:]=m[i,:,:,d,2:4]/m[i,:,0:1,d,2:4]
            ref=target[:,1]
            def lift(samples):
                return np.concatenate((samples,ref[:,None]+coord[i,:,d,None,None]*(samples-ref[:,None])),axis=1)
            block=np.zeros((2*half,2,*shape))
            block[:half,0]=probe[i,:,d];block[half:,1]=probe[i,:,d]
            step=shared_step(ref,lift(target[:,2:10]),lift(target[:,10:18]),block,eps)
            for j,rate in enumerate((.3,.70,1.,1.5)):
                prop[i,j,d]=coef[i,1,d]+rate*step[0]
                prop_gain[i,j,d]=slopes[i,1,d]+rate*step[1]
        count=passed.sum(1).max(1)
        np.savez_compressed(args.out/'trajectory.npz',curves=best,gain=gain,feature_center=center,axis=axis,
                            training_count=count,centers=x,groups=groups)
        print('affine update',it+1,'individual',count.sum(),'/24, all-three',(count==3).sum(),'/8',flush=True)
    coef=np.repeat(best[:,None],3*pop,axis=1);slopes=np.repeat(gain[:,None],3*pop,axis=1)
    coef[:,0]=0.;slopes[:,0]=0.
    m,_,coordinate,x=collect(args,plant,actor,groups,[3],coef,slopes,center,axis)
    passed,_=score(m)
    np.savez_compressed(args.out/'holdout.npz',metrics=m[:,:,:2],passed=passed[:,:,:2],centers=x,coordinate=coordinate)
    print('affine fourth left',passed[:,0,1].sum(),'/8',flush=True)


if __name__=='__main__':
    main()
