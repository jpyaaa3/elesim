"""Refine missed left braking states using the local response of each motor knot."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
import go2_diagonal_impulse as imp
from go2_diagonal_select_brake import read_left_limits


def projected_step(y, jac, bound):
    # Polyhedral approximation of per-foot displacement, signed yaw and travel.
    feet = y[:48].reshape(24,2)
    angles = np.arange(12) * np.pi/6
    unit = np.column_stack((np.cos(angles),np.sin(angles)))
    value = np.r_[(feet @ unit.T).ravel(), y[48:52], -y[48:52], y[52:]]
    slope = np.vstack((np.einsum('ad,fdp->fap',unit,jac[:48].reshape(24,2,-1)).reshape(288,-1),
                       jac[48:52],-jac[48:52],jac[52:]))
    # Leave margin on distance and yaw. Minimize the worst directional foot error.
    weights = np.r_[np.ones(288),np.ones(8)*.85,np.zeros(2)]
    limits = np.r_[np.zeros(296),[.993,.993]]
    result = linprog(np.r_[np.zeros(jac.shape[1]),1.], A_ub=np.column_stack((slope,-weights)),
                     b_ub=limits-value,bounds=[(-bound,bound)]*jac.shape[1]+[(0.,None)],method='highs')
    return result.x[:-1] if result.success else np.zeros(jac.shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','output','seed','baseline'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--iterations',type=int,default=8)
    parser.add_argument('--population-search', action='store_true')
    parser.add_argument('--exchange', action='store_true', help='Explore coherent limb impulses and transfer left landing patterns')
    parser.add_argument('--restore-distance', type=Path, help='Measured seed rows to restore a stricter previous stopping distance')
    args=parser.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as archive: model=dict(archive)
    starts=imp.STARTS[::2]+imp.STARTS[1::2]
    limits=read_left_limits(args.baseline)
    failed=np.flatnonzero(model['left_calibration_ratio'][:,0]>1.)
    if args.restore_distance:
        distances=read_left_limits(args.restore_distance)
        failed=np.array([g for g,(w,h) in enumerate(starts) if
                         np.any(np.array(distances[w,h,.8][2:])>limits[w,h,.8][2:])],dtype=int)
    if not len(failed):
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output/'policy.npz', **model)
        return
    params=np.concatenate((model['coefficients'],model['geometry'][:,:,None]),axis=2)
    best=params[failed,0].copy()
    dims=best[0].size
    # One-sided derivatives around the same physical contacts, plus full
    # nonlinear verification of several candidate descent lengths.
    pop=dims+12
    lanes=[starts[i] for i in failed for _ in range(pop)]
    bounds=np.array([limits[w,h,.8] for w,h in lanes])
    plant=imp.Plant(len(lanes)//2)
    actor=imp.DiagonalPolicy(args.actor)
    proposals=None
    rng=np.random.default_rng(1695)
    scale=np.full(len(failed),.85)
    args.output.mkdir(parents=True,exist_ok=True)
    rank=model['left_calibration_ratio'][failed,0].copy()
    if args.restore_distance: rank[:]=np.inf
    for k in range(args.iterations):
        curve=np.repeat(best[:,None],pop,axis=1)
        eps=(.045,.15,-.075,-.2)[k%4]
        curve[:,1:dims+1]+=eps*np.eye(dims).reshape(dims,*best.shape[1:])
        if proposals is not None: curve[:,-len(proposals[0]):]=proposals
        if args.population_search:
            # Explore coordinated changes and isolate the impact, first catch
            # and second catch. Re-evaluate the unchanged center every generation.
            noise=rng.normal(size=curve.shape)
            noise[:,1:32,3:8]=0
            noise[:,32:64,:3]=0
            noise[:,64:80,:-1]=0
            magnitude=np.resize([.12,.4,1.,2.],pop)[None,:,None,None,None]
            curve=np.clip(best[:,None]+scale[:,None,None,None,None]*magnitude*noise,-7.,7.)
            if args.exchange:
                # Neighboring torque knots describe a single mechanical impulse.
                # Explore a coherent push, or exchange a complete landing with
                # another leftward teacher, instead of changing every knot independently.
                for g in range(len(failed)):
                    for j in range(1,pop):
                        if j%3==0:
                            donor=params[rng.integers(len(params)),0]
                            a,b=sorted(rng.choice(np.arange(best.shape[1]+1),2,replace=False))
                            curve[g,j,a:b]=donor[a:b]
                        else:
                            a=rng.integers(0,7)
                            b=rng.integers(a+1,9)
                            leg=rng.integers(4)
                            change=rng.normal(size=3)*rng.choice((.6,2.,5.,9.))
                            curve[g,j]=best[g]
                            curve[g,j,a:b,leg]+=change
                            if j%4==0:
                                curve[g,j,a:b,(leg+2)%4]+=change*rng.choice((-1,1))
                curve=np.clip(curve,-16.,16.)
            curve[:,0]=best
        study=imp.FitStudy(args.reference,curve.reshape(-1,*best.shape[1:]),bounds)
        imp.replay(args.actor,args.output/'scratch',lanes,brake_study=study,left_only=True,
                   plant=plant,policy=actor,forward_only=True)
        response=study.response.reshape(len(failed),pop,-1)
        m=study.metrics.reshape(len(failed),pop,5)
        proposals=np.repeat(best[:,None],10,axis=1)
        for g,idx in enumerate(failed):
            y=response[g,0]
            jac=(response[g,1:dims+1]-y).T/eps
            for j,bound in enumerate(() if args.population_search else (.08,.25,.6,1.2,2.)):
                step=projected_step(y,jac,bound).reshape(best.shape[1:])
                proposals[g,2*j]=best[g]+step
                proposals[g,2*j+1]=best[g]+.45*step
            lim=bounds.reshape(len(failed),pop,4)[g,0]
            valid=(m[g,:,4]>0)&(m[g,:,2:4]<=lim[2:]).all(1)
            cost=np.where(valid,np.maximum(m[g,:,0]/10,m[g,:,1]/.25),np.inf)
            if args.restore_distance:
                severity=np.maximum(m[g,:,0]/10,m[g,:,1]/.25)
                excess=np.maximum(0.,m[g,:,2:4]/lim[2:]-1.).sum(1)
                cost=np.where(valid,severity,2.+np.maximum(0.,severity-1.)+7.*excess+5*(m[g,:,4]==0))
            winner=cost.argmin()
            if args.population_search:
                scale[g]=np.clip(scale[g]*(1.08 if cost[winner]<rank[g] else .91),.13,1.4)
            if cost[winner]<rank[g]:
                rank[g]=cost[winner]
                best[g]=curve[g,winner]
                params[idx,0]=best[g]
        proposals=np.clip(proposals,-7.,7.)
        model['coefficients']=params[:,:,:-1]
        model['geometry']=params[:,:,-1]
        model['left_calibration_ratio'][failed,0]=rank
        np.savez_compressed(args.output/'policy.npz',**model)
        print('iteration',k,'remaining ratios',rank,flush=True)
        if max(rank)<=1.: break


if __name__=='__main__':
    main()
