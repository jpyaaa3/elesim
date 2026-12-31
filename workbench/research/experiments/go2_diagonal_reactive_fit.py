"""Learn a shared contact-feedback policy by matched left-only rollout comparisons."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn

import go2_diagonal_impulse as imp
from go2_diagonal_phase_bank import PhaseBank
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy

DECISIONS = 9
OBS = 12 + 12 + 4 + 8 + 8 + 1 + 1 + 2


def network():
    model=nn.Sequential(nn.Linear(OBS,64),nn.Tanh(),nn.Linear(64,48),nn.Tanh(),nn.Linear(48,12))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


class Feedback(PhaseBank):
    def __init__(self,n,old,phase,actor,*,pop=0,noise=None):
        super().__init__(n,old,phase,np.tile([.75,10.],(n,1)))
        self.actor=actor
        self.population=pop
        self.noise=np.zeros((n,DECISIONS,12)) if noise is None else noise
        self.current=np.zeros((n,12))
        self.obs=np.zeros((n,DECISIONS,OBS),dtype=np.float32)
        self.actions=np.zeros((n,DECISIONS,12),dtype=np.float32)
        self.peak=np.zeros((n,DECISIONS))
        self.control=np.zeros(n,bool) if not pop else (np.arange(n)//2)%pop==0

    def observe_contact(self,slip,speed):
        self.slip=slip
        self.speed=speed

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        tick=np.rint(t*100).astype(int)
        start=np.flatnonzero((tick==0)&self.control)
        self.coefficients[start]=0.
        rows=np.flatnonzero((tick>=0)&(tick<5*DECISIONS))
        if not len(rows):return
        interval=tick[rows]//5
        self.peak[rows,interval]=np.maximum(self.peak[rows,interval],
            np.linalg.norm(self.slip[rows],axis=2).max(1)*100.)
        rows=rows[tick[rows]%5==0]
        if not len(rows):return
        k=tick[rows]//5
        obs=np.column_stack((q[rows]-np.tile([0.,.9,-1.6],(4,1)).T.ravel(),
            np.clip(dq[rows]*.06,-2.,2.),np.clip(load[rows]/100,0,3),
            np.clip(self.slip[rows].reshape(-1,8)*75.,-3.,3.),
            np.clip(self.speed[rows].reshape(-1,8)*.65,-2.,2.),np.sign(goal[rows,0]),
            k/8.,np.sin(k*np.pi/4),np.cos(k*np.pi/4))).astype('f')
        with torch.no_grad():
            action=self.actor(torch.from_numpy(obs)).numpy()+self.noise[rows,k]
        action=np.clip(action,-8.,8.)
        self.current[rows]=np.where((self.used[rows]&~self.control[rows])[:,None],action,0.)
        self.obs[rows,k]=obs
        self.actions[rows,k]=action

    def __call__(self,t,first,goal):
        tau=super().__call__(t,first,goal)
        return tau+self.current*((t>=0)*np.clip((.48-t)/.04,0,1))[:,None]


def collect(args,plant,cts,old,phase,actor,starts,duration,pop,rng,scale):
    lanes=[start for start in starts for _ in range(pop)]
    n=len(lanes)*2
    noise=rng.normal(size=(len(starts),pop,2,DECISIONS,12))*scale
    for k in range(1,DECISIONS):
        noise[:,:,:,k]=.6*noise[:,:,:,k-1]+.8*noise[:,:,:,k]
    noise[:,:2]=0.
    noise=noise.reshape(n,DECISIONS,12)
    impulse=Feedback(n,old,phase,actor,pop=pop,noise=noise)
    limits=np.tile([10.,.25,12.,12.],(n,1))
    study=imp.FitStudy(args.reference,np.zeros((n,9,4,3)),limits)
    study.impulse=impulse
    replay(args.actor,args.out/'scratch',lanes,brake_study=study,left_only=True,
           plant=plant,policy=cts,walk_ticks=np.repeat(duration,pop))
    m=study.metrics.reshape(len(starts),pop,2,5)
    norm=m[:,:,:,2:4]/m[:,:1,:,2:4]
    distance=np.maximum(0.,norm-1.).sum(3)
    slip=m[:,:,:,0]/10.
    yaw=m[:,:,:,1]/.25
    score=np.maximum(slip,yaw)+7*distance+6*(1-m[:,:,:,4])
    passed=(slip<=1)&(yaw<=1)&(distance<=0)&(m[:,:,:,4]>0)
    return impulse,score,passed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','out','seed','bank'):p.add_argument(key,type=Path)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--population',type=int,default=16)
    p.add_argument('--policy',type=Path)
    p.add_argument('--encoder')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7113)
    rng=np.random.default_rng(2261)
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as src:old=dict(src)
    with np.load(args.bank) as src:phase=dict(src)
    actor=network()
    if args.policy:
        with np.load(args.policy) as src:
            actor.load_state_dict({k:torch.from_numpy(src[k]) for k in actor.state_dict()})
        impulse=Feedback(32,old,phase,actor)
        replay(args.actor,args.out,imp.STARTS,args.encoder,BrakeStudy(
            args.reference,True,load_brake=True,impulse=impulse),5)
        return
    pop=args.population
    groups=12
    plant=imp.Plant(groups*pop)
    cts=imp.DiagonalPolicy(args.actor)
    parameters=list(actor.parameters())
    first=[torch.zeros_like(v) for v in parameters]
    second=[torch.zeros_like(v) for v in parameters]
    steps=0
    best=(-1,-np.inf)
    for epoch in range(args.epochs+1):
        validation=epoch%4==0 or epoch==args.epochs
        if validation:
            sample=np.random.default_rng(11991)
        else:
            sample=rng
        starts=list(zip(sample.integers(85,105,groups).tolist(),sample.uniform(-.065,.065,groups).tolist()))
        duration=sample.choice(np.arange(288,312),size=groups)
        data,score,passed=collect(args,plant,cts,old,phase,actor,starts,duration,pop,rng,
                                  max(.5,2.5*(.92**epoch)))
        if validation:
            value=(int(passed[:,1].sum()),-float(score[:,1].mean()))
            print('left held out',epoch,value,'original',passed[:,0].sum(),score[:,0].mean(),flush=True)
            if value>best:
                best=value
                np.savez_compressed(args.out/'policy.npz',**{k:v.numpy() for k,v in actor.state_dict().items()})
            continue
        obs=torch.from_numpy(data.obs.reshape(groups,pop,2,DECISIONS,OBS)[:,1:].copy())
        acts=torch.from_numpy(data.actions.reshape(groups,pop,2,DECISIONS,12)[:,1:].copy())
        peak=data.peak.reshape(groups,pop,2,DECISIONS)[:,1:]
        lookahead=np.maximum(peak,np.concatenate((peak[:,:,:,1:],peak[:,:,:,-1:]),axis=3))
        cost=.45*score[:,1:,:,None]+lookahead
        advantage=cost.min(axis=1,keepdims=True)-cost
        weight=torch.from_numpy(np.exp(np.clip(advantage/.28,-12,0)).astype('f'))
        weight=weight/weight.sum(1,keepdim=True).clamp_min(1e-7)
        # Fit the sampled action conditional on the observed contact in its own
        # rollout. Equalize starts and signs before combining their gradients.
        for _ in range(12):
            with torch.enable_grad():
                pred=actor(obs)
                loss=((pred-acts).square().mean(-1)*weight).sum(1).mean()+.002*pred.square().mean()
            for param in parameters:
                param.grad=None
            loss.backward()
            steps+=1
            with torch.no_grad():
                for param,m,v in zip(parameters,first,second):
                    grad=param.grad.clamp(-2.,2.)
                    m.mul_(.9).add_(grad,alpha=.1)
                    v.mul_(.999).addcmul_(grad,grad,value=.001)
                    param.addcdiv_(m,v.sqrt().add_(1.e-8),
                                   value=-.002*np.sqrt(1.-.999**steps)/(1.-.9**steps))
        print('update',epoch,'mean severity',score[:,1].mean(),flush=True)


if __name__=='__main__':
    main()
