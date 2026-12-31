"""Refine a mirrored brake with two paired distance references and a frozen policy control."""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import AdamStep, Policy, Residual, learn, rewards
from go2_diagonal_mirror import replay
from go2_diagonal_paired_receive import DirectionalBrake, choose


class MatchedResidual(Residual):
    def __init__(self,n,primary,policy,pop,std,baseline):
        super().__init__(n,primary,policy,pop,std,impact=True,reference_policy=baseline)
        self.variant=(np.arange(n)//2)%pop
        self.control=self.variant<=1
        self.reference_lanes=self.variant==2

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        self.coefficients[(t==0)&(self.variant==1)]=0.


def load_policy(path):
    actor=Policy()
    with np.load(path) as z:
        actor.load_state_dict({k:torch.from_numpy(z[k]) for k in actor.state_dict()})
    return actor


def validation(args,models,primary,selected,folder):
    count=len(models)+2
    rng=np.random.default_rng(19082)
    starts=[(w+int(rng.choice([-2,-1,1,2])),h+rng.uniform(-.016,.016)) for w,h in imp.STARTS]
    plant=imp.Plant(len(starts)*count)
    actor=imp.DiagonalPolicy(args.actor)
    passed=[];cost=[]
    class Validation(MatchedResidual):
        def observe(self,t,q,dq,load,goal):
            # Batched actors share exactly the same starts. Each actor owns
            # full consecutive copies of the lanes and deterministic decisions.
            super().observe(t,q,dq,load,goal)
            tick=np.rint(t*100).astype(int)
            for j,model in enumerate(models):
                ids=np.flatnonzero(self.enabled&(self.variant==j+2)&np.isin(tick,self.decisions))
                if len(ids):
                    k=np.searchsorted(self.decisions,tick[ids])
                    with torch.no_grad():
                        self.torque[ids]=12.*torch.tanh(model.actor(torch.from_numpy(self.obs[ids,k]))).numpy()
    for mirrored in (False,True):
        res=Validation(len(starts)*2*count,primary,models[0],count,0.,models[0])
        study=DirectionalBrake(args.reference,res,selected)
        tmp=folder/('reflected' if mirrored else 'original')
        replay(args.actor,tmp,[s for s in starts for _ in range(count)],brake_study=study,
               left_only=True,reflect_left_warmup=mirrored,plant=plant,policy=actor)
        with (tmp/'braking.csv').open() as f:
            m=np.array([[float(row[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm',
                                                  'peak_distance_cm','stand_ok')] for row in csv.DictReader(f)])
        m=m.reshape(len(starts),count,2,5)
        ratio=m[:,2:,:,2:4]/m[:,:2,:,2:4].min(1,keepdims=True)
        sev=np.maximum(m[:,2:,:,0]/10.,m[:,2:,:,1]/.25)
        eligible=(ratio<=1.).all(3)&(m[:,2:,:,4]>0)
        passed.extend(eligible&(sev<=1.))
        cost.extend(sev+2.*~eligible)
    counts=np.array(passed).sum((0,2));loss=np.array(cost).mean((0,2))
    return int(np.lexsort((loss,-counts))[0]),counts,loss


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','primary','base_policy','root','out'):p.add_argument(name,type=Path)
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--population',type=int,default=12)
    p.add_argument('--evaluate',type=Path)
    p.add_argument('--select-only',action='store_true',help='Evaluate the saved checkpoints in a fresh Genesis process')
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,choices=range(8),default=4)
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    torch.set_num_threads(1);torch.manual_seed(78911)
    rng=np.random.default_rng(78911)
    selected=choose(args.root)
    with np.load(args.primary) as z:primary=dict(z)
    policy=load_policy(args.evaluate or args.base_policy)
    if args.evaluate:
        res=Residual(32,primary,policy,0,0.,impact=True)
        replay(args.actor,args.out,imp.STARTS,args.encoder,DirectionalBrake(args.reference,res,selected),args.video_start)
        return
    if args.select_only:
        steps=sorted({*range(8,args.epochs+1,8),args.epochs})
        checkpoints=[args.base_policy,*[args.out/f'policy-{k:03}.npz' for k in steps]]
        idx,counts,loss=validation(args,[load_policy(c) for c in checkpoints],primary,selected,args.out/'validation')
        np.savez_compressed(args.out/'selection.npz',checkpoints=[c.name for c in checkpoints],counts=counts,loss=loss,selected=idx)
        with np.load(checkpoints[idx]) as z:np.savez_compressed(args.out/'policy.npz',**dict(z))
        print('held-out left',counts.tolist(),'selected',checkpoints[idx].name,flush=True)
        return
    pop=args.population
    if pop<5 or args.epochs<1:p.error('Need three controls, at least two training lanes, and at least one epoch')
    baseline=load_policy(args.base_policy)
    optimizer=AdamStep(policy,lr=.00035)
    plant=imp.Plant(8*pop);actor=imp.DiagonalPolicy(args.actor)
    args.out.mkdir(parents=True,exist_ok=True)
    for epoch in range(args.epochs):
        starts=[(w+int(rng.choice([-2,-1,0,1,2])),h+rng.uniform(-.018,.018)) for w,h in imp.STARTS]
        res=MatchedResidual(16*pop,primary,policy,pop,.135-.055*epoch/max(1,args.epochs-1),baseline)
        study=DirectionalBrake(args.reference,res,selected)
        replay(args.actor,args.out/'scratch',[s for s in starts for _ in range(pop)],brake_study=study,
               left_only=True,reflect_left_warmup=epoch%2==0,plant=plant,policy=actor)
        returns,passed=rewards(study,pop,args.out/'scratch',distance_controls=(0,1),return_control=2)
        learn(policy,optimizer,res,returns)
        if (epoch+1)%8==0 or epoch+1==args.epochs:
            ck=args.out/f'policy-{epoch+1:03}.npz'
            np.savez_compressed(ck,**{k:v.numpy() for k,v in policy.state_dict().items()})
        active=res.enabled.reshape(8,pop,2)[:,3:]
        print('left epoch',epoch+1,'active passes',(passed[:,3:]&active).sum(),'/',active.sum(),
              'frozen',passed[:,2].sum(),'/16',flush=True)
    # Genesis is initialized once per process. The held-out batch has a
    # different number of lanes, so release the training scene before it starts.
    os.execv(sys.executable,[sys.executable,*sys.argv,'--select-only'])



if __name__=='__main__':
    main()
