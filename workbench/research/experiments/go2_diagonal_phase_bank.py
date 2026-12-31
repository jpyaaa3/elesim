"""Fit leftward braking over a complete cycle and replay the canonical policy."""
import argparse
import csv
from pathlib import Path
import numpy as np
import go2_diagonal_impulse as imp
from go2_diagonal_stop import BrakeStudy
from go2_diagonal_mirror import replay


def nearest(model, point, direction):
    gap=np.linalg.norm(model['centers'][:,direction]-point,axis=1)
    order=np.argsort(gap)[:3]
    weights=1./np.maximum(.0001,gap[order])**4
    curves=np.concatenate((model['coefficients'],model['geometry'][:,:,None]),axis=2)
    return np.average(curves[order,direction],axis=0,weights=weights),gap[order[0]]


def fit(args,old):
    rng=np.random.default_rng(1759)
    # Stagger phase independently of departure heading and wait time. Each
    # row is leftward, and the comparison brake starts at the same physical tick.
    starts=[(int(rng.integers(86,104)),rng.uniform(-.065,.065)) for _ in range(24)]
    pop=args.population
    lanes=[row for row in starts for _ in range(pop)]
    walk=np.repeat(288+np.arange(24),pop)
    dims=(9,4,3)
    plant=imp.Plant(len(lanes))
    actor=imp.DiagonalPolicy(args.actor)
    best=np.zeros((24,2,*dims))
    radius=np.ones((24,2))
    limits=np.tile([10.,.25,12.,12.],(24*pop*2,1))
    rank=np.full((24,2),np.inf)
    for generation in range(args.generations+1):
        curves=np.repeat(best[:,None],pop,axis=1)
        if generation:
            noise=rng.normal(size=curves.shape)
            for j in range(1,pop):
                if j%3==0:
                    noise[:,j,:,1:8]=noise[:,j,:,:7]*.6+noise[:,j,:,1:8]*.4
                if j%5==0:
                    noise[:,j,:,:-1]=0.
            curves+=noise*radius[:,None,:,None,None,None]*np.resize([.4,1.,2.,.8],pop)[None,:,None,None,None,None]
            curves[:,0]=best
            if generation<=3:
                curves[:,1]=0.
            curves=np.clip(curves,-12.,12.)
        study=imp.FitStudy(args.reference,curves.reshape(-1,*dims),limits)
        replay(args.actor,args.output/'scratch',lanes,brake_study=study,left_only=True,
               plant=plant,policy=actor,walk_ticks=walk)
        metrics=study.metrics.reshape(24,pop,2,5)
        centers=study.impulse.onset.reshape(24,pop,2,-1)[:,0].copy()
        if generation==0:
            baseline=metrics[:,0].copy()
            limits.reshape(24,pop,2,4)[:,:,:,2:]=baseline[:,None,:,2:4]
            for i,j in np.ndindex(rank.shape):
                best[i,j],_=nearest(old,centers[i,j],j)
            continue
        ratio=np.maximum(metrics[:,:,:,0]/10., metrics[:,:,:,1]/.25)
        over=np.maximum(0.,metrics[:,:,:,2:4]/baseline[:,None,:,2:4]-1.)
        loss=ratio+10.*over.sum(3)+5*(1-metrics[:,:,:,4])
        passed=np.zeros(rank.shape,bool)
        for i,j in np.ndindex(rank.shape):
            winner=loss[i,:,j].argmin()
            passed[i,j]=(ratio[i,winner,j]<=1. and not over[i,winner,j].any() and metrics[i,winner,j,4]>0)
            score=loss[i,winner,j]
            radius[i,j]=np.clip(radius[i,j]*(1.04 if score<rank[i,j] else .9),.2,1.6)
            rank[i,j]=score
            best[i,j]=curves[i,winner,j]
        np.savez_compressed(args.output/'phase.npz',centers=centers,coefficients=best[:,:,:-1],
            geometry=best[:,:,-1],training_rank=rank,starts=np.asarray(starts),walk_ticks=walk[::pop])
        print('generation',generation,'left calibrated',int(passed.sum()),'median',np.median(rank),flush=True)


class PhaseBank(imp.CatchImpulse):
    def __init__(self,n,old,phase,mode):
        curves=np.concatenate((old['coefficients'],old['geometry'][:,:,None]),axis=2)
        super().__init__(np.zeros((n,*curves.shape[-3:])),(old['centers'],curves),old['support_radius'])
        self.phase=phase
        self.mode=mode
        self.used=np.zeros(n,bool)

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        for i in np.flatnonzero(t==0.):
            j=int(goal[i,0]<0)
            if self.nearest_distance[i]<=self.support_radius[self.nearest_center[i],j]:
                continue
            curve,gap=nearest(self.phase,self.onset[i],j)
            scale,maximum=self.mode[i]
            if gap<=maximum:
                self.coefficients[i]=curve*scale
                self.used[i]=True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','output','seed'):p.add_argument(name,type=Path)
    p.add_argument('--generations',type=int,default=14)
    p.add_argument('--population',type=int,default=14)
    p.add_argument('--bank',type=Path)
    p.add_argument('--mode',type=Path)
    p.add_argument('--encoder')
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as src:old=dict(src)
    if not args.bank:
        fit(args,old)
        return
    with np.load(args.bank) as src:phase=dict(src)
    if args.mode:
        with np.load(args.mode) as src: modes=src['mode']
        starts=imp.STARTS
        mode=np.tile(modes[[0,0,1,1]],(len(starts),1))
        duration=None
    else:
        # Calibrate on different left starts and on/off nominal timing.
        modes=np.array([(0.,0.), *[(s,g) for s in (.65,1.,1.3) for g in (.035,.12,1.)]])
        starts=[(w+2,h-.017) for w,h in imp.STARTS for _ in modes]
        duration=np.repeat([300,296,304,300,293,300,307,300],len(modes))
        mode=np.tile(np.repeat(modes,2,axis=0),(8,1))
    policy=PhaseBank(len(mode),old,phase,mode)
    study=BrakeStudy(args.reference,True,load_brake=True,impulse=policy)
    replay(args.actor,args.output,starts,args.encoder,study,5,left_only=not args.mode,walk_ticks=duration)
    np.savetxt(args.output/'phase-use.csv',policy.used.astype(int),fmt='%d')
    if args.mode:return
    with (args.output/'braking.csv').open() as f:rows=np.array(list(csv.DictReader(f))).reshape(8,len(modes),2)
    selected=[]
    for j in range(2):
        risk=[];count=[]
        for k in range(len(modes)):
            vals=[]
            for a,b in zip(rows[:,k,j],rows[:,0,j]):
                over=max(float(a[field])/float(b[field])-1 for field in ('final_distance_cm','peak_distance_cm'))
                severity=max(float(a['slip_mm'])/10.,float(a['max_cycle_net_deg'])/.25)
                vals.append((severity+8*max(over,0.)+6*(1-int(a['stand_ok'])),severity<=1 and over<=0 and int(a['stand_ok'])))
            risk.append(np.mean([v[0] for v in vals]));count.append(sum(v[1] for v in vals))
        ix=np.lexsort((risk,-np.asarray(count)))[0]
        selected.append(modes[ix])
        print('left validation',j,modes[ix],count[ix],flush=True)
    np.savez(args.output/'mode.npz',mode=selected)


if __name__=='__main__':
    main()
