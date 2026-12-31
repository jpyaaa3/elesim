"""Measure the range of left entries served by previously successful brake trajectories."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import Policy,Residual,Rollout
from go2_diagonal_mirror import replay


def qualified(roots):
    curves=[[],[]]
    for root in roots:
        with np.load(root/'trajectory.npz') as a,np.load(root/'holdout.npz') as b:
            passed=(a['training_count']==3)&b['passed'][:,0,1]
            for g,d in zip(*np.where(passed)):
                curves[d].append(a['curves'][g,d])
    if not all(curves):
        raise ValueError('Need a validated left trajectory for both axes of travel')
    return curves


class Bank(Residual):
    def __init__(self,n,primary,policy,curves,labels,learned=None):
        super().__init__(n,primary,policy,0,0.,impact=True)
        self.curves=curves
        self.labels=labels.copy()
        self.learned=learned
        self.selected=np.full(n,-1)

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        entry=t==0
        native=entry&(self.labels==-2)
        self.coefficients[native]=0.
        reference=entry&(self.labels<=-2)
        self.selected[reference]=self.labels[reference]
        for i in np.flatnonzero(entry&self.enabled&~reference):
            d=int(goal[i,0]<0)
            if self.learned is None:
                label=self.labels[i]
            else:
                label=choose(self.onset[i],self.learned['states'][:,d],
                             self.learned['success'][:,:,d],self.learned['settings'][d])
            if label>=0:
                self.selected[i]=label
                self.coefficients[i]=self.curves[d][label]

    def __call__(self,t,first,goal):
        normal=super().__call__(t,first,goal)
        table=imp.CatchImpulse.__call__(self,t,first,goal)
        return np.where((self.selected!=-1)[:,None],table,normal)


def choose(x,states,success,settings):
    # Each radius ends at or before a measured failure of the same control.
    # Two or more neighboring successful demonstrations must agree to extend
    # coverage away from the four original starts.
    scale,count=settings
    best=(-1,1.)
    if scale<=0:return -1
    dist=np.linalg.norm(states-x,axis=1)
    for j in range(success.shape[1]):
        good=success[:,j]
        if good.sum()<count or not (~good).any():continue
        safe_radius=cdist(states[good],states[~good]).min(1)
        ratios=dist[good]/np.maximum(1.e-8,scale*safe_radius)
        risk=np.partition(ratios,int(count)-1)[int(count)-1]
        if risk<best[1]:best=(j,risk)
    return best[0]


def trial(args,primary,policy,curves):
    pop=3+max(map(len,curves))
    groups=16
    plant=imp.Plant(groups*pop)
    actor=imp.DiagonalPolicy(args.actor)
    rng=np.random.default_rng(73591)
    states=[];metrics=[];issued=[];reference_distances=[]
    for batch in range(10):
        starts=[(int(w),h) for w,h in zip(rng.integers(82,110,groups),rng.uniform(-.075,.075,groups))]
        labels=np.arange(pop)[None,:,None]+np.zeros((groups,1,2),int)-3
        for d in (0,1):labels[:,:,d][labels[:,:,d]>=len(curves[d])]=-1
        agent=Bank(groups*pop*2,primary,policy,curves,labels.ravel())
        study=Rollout(args.reference,True,load_brake=True,impulse=agent)
        out=args.out/'scratch'
        replay(args.actor,out,[s for s in starts for _ in range(pop)],brake_study=study,
               left_only=True,reflect_left_warmup=batch%2==1,plant=plant,policy=actor)
        with (out/'braking.csv').open() as f:rows=list(csv.DictReader(f))
        cols=('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')
        m=np.array([[float(row[col]) for col in cols] for row in rows]).reshape(groups,pop,2,5)
        x=agent.onset.reshape(groups,pop,2,28)
        np.testing.assert_array_equal(x,np.broadcast_to(x[:,:1],x.shape))
        states.extend(x[:,0]);metrics.extend(m[:,2:])
        reference_distances.extend(m[:,:2,:,2:4])
        issued.extend(agent.selected.reshape(groups,pop,2)[:,2:])
        print('left range batch',batch+1,flush=True)
    x=np.asarray(states);m=np.asarray(metrics)
    bound=np.min(reference_distances,axis=1)
    passed=(m[:,:,:,0]<=10)&(m[:,:,:,1]<=.25)&(m[:,:,:,4]>0)&(m[:,:,:,2:4]<=bound[:,None]).all(3)
    success=passed[:,1:]&(np.asarray(issued)[:,1:]>=0)
    for d in (0,1):success[:,len(curves[d]):,d]=False
    settings=[]
    for d in (0,1):
        # Eight fitting batches, then two untouched batches for reporting.
        end=8*groups
        best=None
        for scale in (.0,.6,1.,1.5):
            for count in (2,3):
                picks=[]
                for i in range(end):
                    train=np.arange(end)//groups!=i//groups
                    picks.append(choose(x[i,d],x[:end,d][train],success[:end,:,d][train],(scale,count)))
                picks=np.asarray(picks)+1
                ix=np.arange(end)
                ok=passed[ix,picks,d];s=m[ix,picks,d]
                rank=(ok.sum(),((s[:,2:4]<=bound[:end,d]).all(1)&(s[:,4]>0)).sum(),
                      -np.maximum(s[:,0]/10,s[:,1]/.25).mean())
                if best is None or rank>best[0]:best=(rank,scale,count)
        settings.append(best[1:])
        ids=np.arange(end,len(x))
        picks=[choose(x[i,d],x[:end,d],success[:end,:,d],best[1:])+1 for i in ids]
        print('unseen left direction',d,'selected',passed[ids,picks,d].sum(),'base',passed[ids,0,d].sum(),
              'oracle',passed[ids,:,d].any(1).sum(),'/32',flush=True)
    np.savez_compressed(args.out/'regions.npz',states=x[:8*groups],success=success[:8*groups],settings=settings,
                        all_states=x,metrics=m,passed=passed,issued=np.asarray(issued),references=reference_distances)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('actor','reference','seed','policy','out'):p.add_argument(k,type=Path)
    p.add_argument('clusters',nargs='+',type=Path)
    p.add_argument('--regions',type=Path)
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as z:primary=dict(z)
    policy=Policy()
    with np.load(args.policy) as z:policy.load_state_dict({k:torch.from_numpy(z[k]) for k in policy.state_dict()})
    curves=qualified(args.clusters)
    if args.regions:
        with np.load(args.regions) as z:learned=dict(z)
        agent=Bank(32,primary,policy,curves,np.full(32,-1),learned)
        study=Rollout(args.reference,True,load_brake=True,impulse=agent)
        replay(args.actor,args.out,imp.STARTS,brake_study=study)
        np.savetxt(args.out/'source.csv',agent.selected,fmt='%d',header='left_trajectory',comments='')
    else:trial(args,primary,policy,curves)


if __name__=='__main__':
    main()
