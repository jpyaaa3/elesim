"""Fit one braking trajectory jointly to three nearby leftward entries and replay it on a fourth."""
import argparse
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2

import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay


def neighborhoods(scan, direction=None):
    state=scan['state'].reshape(-1,2,len(scan['ticks']),48)
    # Cluster only leftward samples around the six-second command. Neighbor
    # selection may vary the request phase but must use four distinct walks.
    center_tick=np.flatnonzero(scan['ticks']==300).item()
    samples=state.transpose(0,2,1,3).reshape(len(state),-1,96) if direction is None else state[:,direction]
    anchors=samples[:,center_tick]
    centroids,labels=kmeans2(anchors,4,iter=30,minit='++',seed=541)
    groups=[]
    for k,center in enumerate(centroids):
        subset=np.flatnonzero(labels==k)
        medoid=subset[np.linalg.norm(anchors[subset]-center,axis=1).argmin()]
        gap=np.linalg.norm(samples-anchors[medoid],axis=2)
        lanes=np.argsort(gap.min(1))[:4]
        groups.append([(int(scan['wait'][2*j]),float(scan['heading'][2*j]),
                        int(scan['ticks'][np.argmin(gap[j])])) for j in lanes])
    return groups


def score(m):
    ratio=m[...,2:4]/m[:,:,:1,:,2:4]
    feasible=(ratio<=1.).all(-1)&(m[...,4]>0)
    severity=np.maximum(m[...,0]/10.,m[...,1]/.25)
    penalty=severity+12*np.maximum(0.,ratio-1.).sum(-1)+6.*(1.-m[...,4])
    return feasible&(severity<=1.),penalty


def collect(args,plant,actor,groups,slots,samples,reflected):
    g,pop=samples.shape[:2]
    starts=[(groups[i][j][0],groups[i][j][1]) for i in range(g) for j in slots for _ in range(pop)]
    duration=np.array([groups[i][j][2] for i in range(g) for j in slots for _ in range(pop)])
    coef=np.repeat(samples[:,None],len(slots),axis=1)
    n=len(starts)*2
    study=imp.FitStudy(args.reference,coef.reshape(n,*samples.shape[-3:]).copy(),
                       np.tile([10.,.25,12.,12.],(n,1)))
    replay(args.actor,args.out/'scratch',starts,brake_study=study,left_only=True,
           reflect_left_warmup=reflected,walk_ticks=duration,plant=plant,policy=actor)
    return (study.metrics.reshape(g,len(slots),pop,2,-1),
            study.response.reshape(g,len(slots),pop,2,-1),
            study.impulse.onset.reshape(g,len(slots),pop,2,-1)[:,:,0])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','library','scan','out'):p.add_argument(name,type=Path)
    p.add_argument('--reflected',action='store_true')
    p.add_argument('--neighbors-for',choices=('forward','backward'),help='Group by one direction of travel')
    p.add_argument('--left-donors',type=Path,help='Additional left-only fitted brake trajectories')
    p.add_argument('--resume',type=Path,help='Refine an existing trajectory for exactly the same left starts')
    p.add_argument('--joint-step',action='store_true',help='Fit a single minimax correction to all three starts')
    p.add_argument('--iterations',type=int,default=18)
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.scan) as z:
        scan=dict(z)
    direction={None:None,'forward':0,'backward':1}[args.neighbors_for]
    groups=neighborhoods(scan,direction)
    with np.load(args.library) as z:curves=z['curves']
    g=len(groups);pop=23;half=8;shape=curves.shape[-3:]
    rng=np.random.default_rng(90171)
    args.out.mkdir(parents=True,exist_ok=True)
    plant=imp.Plant(g*3*pop);actor=imp.DiagonalPolicy(args.actor)
    best=np.zeros((g,2,*shape))
    if args.resume:
        with np.load(args.resume) as previous:
            np.testing.assert_array_equal(previous['groups'],np.asarray(groups))
            best[:]=previous['curves']
    if args.joint_step:
        from go2_diagonal_shared_step import shared_step
        library=curves
        if args.left_donors:
            with np.load(args.left_donors) as donors:
                library=np.concatenate((library,donors['curves']))
        basis=[]
        for d in (0,1):
            flat=library[:,d].reshape(len(library),-1)
            _,_,v=np.linalg.svd(flat-flat.mean(0),full_matrices=False)
            basis.append(v[:12].reshape(12,*shape)*np.sqrt(flat.shape[1]))
        basis=np.array(basis)
    proposals=np.repeat(best[:,None],4,axis=1)
    for it in range(args.iterations):
        samples=np.repeat(best[:,None],pop,axis=1)
        samples[:,0]=0.
        optimizing=it>0 or args.resume is not None
        if not optimizing:
            samples[:,1:1+len(curves)]=curves
            if args.left_donors:
                with np.load(args.left_donors) as donors:
                    for i,group in enumerate(groups):
                        w,h,t=group[0]
                        lanes=np.flatnonzero((scan['wait']==w)&(scan['heading']==h))
                        for d,lane in enumerate(lanes):
                            state=scan['state'][lane,scan['ticks']==t,:28][0]
                            gap=np.linalg.norm(donors['centers'][:,d]-state,axis=1)
                            start=len(curves)+1
                            nearest=np.argsort(gap)[:pop-start]
                            samples[i,start:,d]=donors['curves'][nearest,d]
        else:
            perturb=rng.normal(size=(g,half,2,*shape))
            if args.joint_step:
                mixture=rng.normal(size=(g,5,2,12))
                mixture/=np.maximum(1.e-9,np.linalg.norm(mixture,axis=-1,keepdims=True))
                perturb[:,:5]=np.einsum('ghdk,dkplj->ghdplj',mixture,basis)
            scale=(.06,.22,.55)[(it-1)%3]
            samples[:,2:2+half]+=scale*perturb
            samples[:,2+half:2+2*half]-=scale*perturb
            samples[:,18:22]=proposals
            samples[:,22]+=rng.normal(size=best.shape)*1.5
        samples=np.clip(samples,-16.,16.)
        m,response,x=collect(args,plant,actor,groups,range(3),samples,args.reflected)
        passed,cost=score(m)
        for i,d in np.ndindex(g,2):
            count=passed[i,:,:,d].sum(0)
            worst=cost[i,:,:,d].max(0)
            mean=cost[i,:,:,d].mean(0)
            win=np.lexsort((mean,worst,-count))[0]
            best[i,d]=samples[i,win,d]
            if optimizing:
                # One action update must improve all three stops. Linearize
                # near the incumbent with common symmetric perturbations.
                y=response[i,:,:,d].copy()
                y[:,:,-2:]=m[i,:,:,d,2:4]/m[i,:,0:1,d,2:4]
                if args.joint_step:
                    action=shared_step(y[:,1],y[:,2:2+half],y[:,2+half:18],perturb[i,:,d],scale)
                    for j,rate in enumerate((.25,.65,1.,1.6)):
                        proposals[i,j,d]=samples[i,1,d]+rate*action
                    continue
                sides=[]
                for j in range(3):
                    sides.append(imp.constrained_step(y[j,1],y[j,2:2+half],y[j,2+half:18],
                                                     perturb[i,:,d],scale))
                hardest=np.argmax(cost[i,:,1,d])
                for j,step in enumerate((.25*sides[hardest],.7*sides[hardest],
                                         .35*np.mean(sides,axis=0),np.mean(sides,axis=0))):
                    proposals[i,j,d]=samples[i,1,d]+step
            else:proposals[i,:,d]=best[i,d]
        max_pass=passed.sum(1).max(1)
        print('joint left update',it+1,'individual',int(max_pass.sum()),'/24, all-three',int((max_pass==3).sum()),'/8',flush=True)
        np.savez_compressed(args.out/'trajectory.npz',curves=best,groups=np.array(groups),centers=x,
                            training_count=max_pass)
    # The fourth walk in each group was never used for choosing the trajectory.
    valplant=plant
    # Reuse the plant's lane count with repeated control/trajectory pairs.
    n=3*pop
    samples=np.repeat(best[:,None],n,axis=1)
    samples[:,0]=0.
    m,_,x=collect(args,valplant,actor,groups,[3],samples,args.reflected)
    passed,cost=score(m)
    np.savez_compressed(args.out/'holdout.npz',metrics=m[:,:,0:2],passed=passed[:,:,0:2],centers=x)
    print('fourth left entry',passed[:,0,1].sum(),'/8, base',passed[:,0,0].sum(),flush=True)


if __name__=='__main__':
    main()
