"""Train a mirror-canonical residual brake on dense contact costs in left-only simulation."""
import argparse
from pathlib import Path
import csv

import numpy as np
import torch
from torch import nn

import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy


NSTEP=15
PERIOD=4
IMPACT_TICKS=np.array([0,1,2,3,4,6,8,10,13,16,20,25,31,39,49])
NOBS=12+12+4+8+8+8+3


def network(out):
    return nn.Sequential(nn.Linear(NOBS,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,out))


class Policy(nn.Module):
    def __init__(self, touchdown=False, shared=False):
        super().__init__()
        self.width=24 if touchdown else 12
        self.actor=network(self.width)
        self.critic=network(1)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        if shared:
            from go2_diagonal_leg_policy import SharedLegActor
            self.actor=SharedLegActor()

    def distribution(self,obs,std):
        return torch.distributions.Normal(self.actor(obs),std)


class Residual(imp.CatchImpulse):
    def __init__(self,n,primary,policy,pop,std,teacher=None,impact=False,reference_policy=None):
        curves=np.concatenate((primary['coefficients'],primary['geometry'][:,:,None]),axis=2)
        super().__init__(np.zeros((n,*curves.shape[-3:])),(primary['centers'],curves),primary['support_radius'])
        self.policy=policy
        self.teacher=teacher
        self.source=np.full(n,-1)
        self.shift=np.zeros(n,int)
        self.std=std
        self.impact=impact
        self.reference_policy=reference_policy
        self.continuation=None
        self.reference_lanes=(np.arange(n)//2)%pop==1 if pop and reference_policy else np.zeros(n,bool)
        self.decisions=IMPACT_TICKS if impact else np.arange(NSTEP)*PERIOD
        self.enabled=np.zeros(n,bool)
        self.control=np.zeros(n,bool) if not pop else (np.arange(n)//2)%pop==0
        self.torque=np.zeros((n,12))
        self.obs=np.zeros((n,NSTEP,NOBS),np.float32)
        self.actions=np.zeros((n,NSTEP,policy.width),np.float32)
        self.logp=np.zeros((n,NSTEP),np.float32)
        self.values=np.zeros((n,NSTEP),np.float32)
        self.body=np.zeros((n,8))

    def observe_contact(self,drift,velocity):
        self.drift=drift
        self.foot_v=velocity

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        tick=np.rint(t*100).astype(int)
        for i in np.flatnonzero(tick==0):
            self.enabled[i]=self.nearest_distance[i]>self.support_radius[self.nearest_center[i],int(goal[i,0]<0)]
            if self.enabled[i] and self.continuation is not None and self.continuation[i].any():
                # Outside a demonstrated entry, retain the PPO feedback and
                # transfer feedforward effort and landing shape independently.
                centers,curves=self.bank
                direction=int(goal[i,0]<0)
                gap=np.linalg.norm(centers[:,direction]-self.onset[i],axis=1)
                near=np.argsort(gap)[:3]
                curve=np.average(curves[near,direction],axis=0,weights=1./np.maximum(1.e-6,gap[near])**4)
                self.coefficients[i,:-1]=self.continuation[i,0]*curve[:-1]
                self.coefficients[i,-1]=self.continuation[i,1]*curve[-1]
        rows=np.flatnonzero(self.enabled&~self.control&np.isin(tick,self.decisions))
        if not len(rows):return
        k=np.searchsorted(self.decisions,tick[rows])
        time=tick[rows]/(NSTEP*PERIOD)
        obs=np.column_stack((q[rows]-np.repeat([0.,.9,-1.6],4),
            .07*dq[rows],load[rows]/100.,self.drift[rows].reshape(-1,8)*80.,
            self.foot_v[rows].reshape(-1,8),self.body[rows],np.sign(goal[rows,0]),
            np.sin(np.pi*time),time)).clip(-4,4).astype(np.float32)
        with torch.no_grad():
            x=torch.from_numpy(obs)
            dist=self.policy.distribution(x,max(.01,self.std))
            action=dist.sample() if self.std else dist.mean
            if self.reference_policy is not None and self.reference_lanes[rows].any():
                mask=self.reference_lanes[rows]
                action[mask]=self.reference_policy.actor(x[mask])
            terms=dist.log_prob(action)
            if self.policy.width>12:
                terms[:,12:]*=torch.from_numpy((k==0)[:,None])
            self.logp[rows,k]=terms.sum(1).numpy()
            self.values[rows,k]=self.policy.critic(x)[:,0].numpy()
        self.obs[rows,k]=obs
        self.actions[rows,k]=action.numpy()
        self.torque[rows]=12.*torch.tanh(action[:,:12]).numpy()
        if self.teacher is not None:
            from go2_diagonal_contact_teacher import contact_features
            a=self.teacher
            for j in np.flatnonzero(k==0):
                i=rows[j]
                d=int(goal[i,0]<0)
                valid=np.flatnonzero((a['direction']==d)&(a['severity']<=1.))
                if len(valid):
                    point=contact_features(q[i:i+1],dq[i:i+1],load[i:i+1],self.drift[i:i+1],self.foot_v[i:i+1])
                    gap=np.linalg.norm(a['x'][valid,:3]-point,axis=2)+np.arange(3)*.015
                    g,phase=np.unravel_index(gap.argmin(),gap.shape)
                    self.source[i]=valid[g];self.shift[i]=phase
                    self.coefficients[i,-1]=a['geometry'][valid[g]]
        if self.policy.width>12:
            for j in np.flatnonzero(k==0):
                self.coefficients[rows[j],-1]+=5.*torch.tanh(action[j,12:]).numpy().reshape(4,3)

    def __call__(self,t,first,goal):
        tau=super().__call__(t,first,goal)+self.torque*((t>=0)*np.clip((.60-t)/.06,0,1))[:,None]
        if self.teacher is not None:
            ids=np.flatnonzero((self.source>=0)&(t>=0)&(t<=.52))
            tick=np.minimum(self.teacher['tau'].shape[1]-1,np.rint(t[ids]*100).astype(int)+self.shift[ids])
            tau[ids]+=self.teacher['tau'][self.source[ids],tick]
        return tau


class Rollout(BrakeStudy):
    def finish(self,plant,t,q,dq,pos,inv,feet,load,vel,heading,demand):
        side=np.sign(self.goal[:,1])
        rpy=inv.inv().as_euler('xyz')
        if not hasattr(self,'yaw0'):self.yaw0=np.zeros(len(q))
        entry=t==0
        self.yaw0[entry]=rpy[entry,2]
        yaw=np.arctan2(np.sin(rpy[:,2]-self.yaw0),np.cos(rpy[:,2]-self.yaw0))
        self.impulse.body=np.column_stack((vel[:,0],side*vel[:,1],vel[:,2],side*rpy[:,0]*5.,
                        rpy[:,1]*5.,side*yaw*20.,(pos[:,2]-.30)*10.,
                        side*plant.robot.get_ang()[:,2].cpu().numpy()))
        super().finish(plant,t,q,dq,pos,inv,feet,load,vel,heading,demand)


def rewards(study,pop,folder,*,distance_controls=(0,),return_control=None):
    ages=np.asarray(study.log['age'])
    n=ages.shape[1]
    indices=np.argmax(ages==0,axis=0)[None,:]+np.arange(221)[:,None]
    get=lambda k:np.asarray(study.log[k])[indices,np.arange(n)]
    feet=get('feet')[...,:2]; loaded=get('load')>1
    anchor=feet[0].copy()
    drift=np.zeros((221,n))
    for j in range(1,221):
        renew=~(loaded[j]&loaded[j-1])
        anchor[renew]=feet[j,renew]
        drift[j]=(np.linalg.norm(feet[j]-anchor,axis=2)*loaded[j]).max(1)*100.
    peak=np.maximum.accumulate(drift,axis=0)
    with (folder/'braking.csv').open() as f:rows=list(csv.DictReader(f))
    keys=('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')
    m=np.array([[float(r[k]) for k in keys] for r in rows]).reshape(-1,pop,2,5)
    bounds=m[:,distance_controls,:,2:4].min(axis=1,keepdims=True)
    ratio=m[:,:,:,2:4]/bounds
    passed=(m[:,:,:,0]<=10)&(m[:,:,:,1]<=.25)&(ratio<=1.).all(-1)&(m[:,:,:,4]>0)
    objective=(np.maximum(0,m[:,:,:,0]/10.-.92)+.8*np.maximum(0,m[:,:,:,1]/.25-.85)
               +9.*np.maximum(0,ratio-.99).sum(-1)+4.*(1.-m[:,:,:,4])-1.2*passed)
    target=-objective.reshape(n)
    # Give credit for when a contact actually crosses the slip bound.
    cost=.35*peak+np.maximum(0.,peak-.92)
    ends=np.r_[study.impulse.decisions[1:],220]
    if study.impulse.impact:
        # Charge slip on each pad before the single worst pad reaches 10 mm.
        # Penalize horizontal velocity immediately before confirmed touchdown.
        pad_cost=np.zeros((221,n))
        contact_anchor=feet[0].copy()
        for tick in range(1,221):
            renew=~(loaded[tick-1]&loaded[tick])
            contact_anchor[renew]=feet[tick,renew]
            error=np.linalg.norm(feet[tick]-contact_anchor,axis=2)*100*loaded[tick]
            touchdown=loaded[tick]&~loaded[tick-1]
            previous=max(0,tick-2)
            impact_v=np.linalg.norm(feet[tick-1]-feet[previous],axis=2)*100.
            pad_cost[tick]=(.055*np.maximum(error-.45,0.)**2).sum(1)+.16*(
                np.clip(impact_v-.20,0.,3.)*touchdown).sum(1)
        cost=.5*peak+2.4*np.maximum(0.,peak-.75)+np.cumsum(pad_cost,axis=0)
        target-=.9*(np.maximum(0.,m[:,:,:,0]/10.-.8)**2).reshape(n)
        target-=.65*pad_cost.sum(0)
    delta=np.diff(np.vstack((np.zeros(n),cost[ends])),axis=0)
    r=-delta.T
    r[:,-1]+=target-r.sum(1)
    # Subtract matched no-residual returns to remove start-state difficulty.
    baseline=int(study.impulse.reference_policy is not None) if return_control is None else return_control
    control=r.reshape(-1,pop,2,NSTEP)[:,baseline:baseline+1].copy()
    r-=np.broadcast_to(control,(len(control),pop,2,NSTEP)).reshape(n,NSTEP)
    return r.astype(np.float32),passed


class AdamStep:
    # The Genesis attachment already loads native robotics libraries. Keep the
    # offline CPU optimizer independent of Torch's optional compiler backends.
    def __init__(self,policy,lr):
        self.params=list(policy.parameters())
        self.m=[torch.zeros_like(p) for p in self.params]
        self.v=[torch.zeros_like(p) for p in self.params]
        self.steps=0
        self.lr=lr

    def zero_grad(self):
        for p in self.params:p.grad=None

    @torch.no_grad()
    def step(self):
        self.steps+=1
        rate=self.lr*np.sqrt(1.-.999**self.steps)/(1.-.9**self.steps)
        for p,m,v in zip(self.params,self.m,self.v):
            m.mul_(.9).add_(p.grad,alpha=.1)
            v.mul_(.999).addcmul_(p.grad,p.grad,value=.001)
            p.addcdiv_(m,v.sqrt().add_(1.e-8),value=-rate)


@torch.enable_grad()
def learn(policy,optimizer,residual,r):
    keep=residual.enabled&~residual.control&~residual.reference_lanes
    if not keep.any():return
    v=residual.values[keep]
    adv=np.zeros_like(v)
    next_adv=np.zeros(len(v))
    for k in reversed(range(NSTEP)):
        future=v[:,k+1] if k+1<NSTEP else 0.
        next_adv=r[keep,k]+future-v[:,k]+.97*next_adv
        adv[:,k]=next_adv
    ret=torch.from_numpy((adv+v).ravel())
    advantage=torch.from_numpy(adv.ravel())
    advantage=(advantage-advantage.mean())/(advantage.std()+1.e-6)
    x=torch.from_numpy(residual.obs[keep].reshape(-1,NOBS))
    action=torch.from_numpy(residual.actions[keep].reshape(-1,policy.width))
    first=torch.from_numpy(np.tile(np.arange(NSTEP)==0,int(keep.sum())))
    old=torch.from_numpy(residual.logp[keep].ravel())
    for _ in range(4):
        for ids in torch.randperm(len(ret)).split(256):
            dist=policy.distribution(x[ids],residual.std)
            terms=dist.log_prob(action[ids])
            if policy.width>12:
                terms=torch.cat((terms[:,:12],terms[:,12:]*first[ids,None]),dim=1)
            ratio=(terms.sum(1)-old[ids]).exp()
            gain=torch.minimum(ratio*advantage[ids],ratio.clamp(.85,1.15)*advantage[ids]).mean()
            value=policy.critic(x[ids])[:,0]
            loss=-gain+.20*nn.functional.smooth_l1_loss(value,ret[ids])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(),.65)
            optimizer.step()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','primary','out'):p.add_argument(name,type=Path)
    p.add_argument('--policy',type=Path)
    p.add_argument('--impact',action='store_true',help='Use 100 Hz decisions on initial impact and per-pad losses')
    p.add_argument('--reference-policy',type=Path,help='Paired control for refinement returns under the same schedule')
    p.add_argument('--teacher',type=Path,help='Successful left contacts for feedforward torque and touchdown residuals')
    p.add_argument('--resume',type=Path,help='Initialize training with a matching policy checkpoint')
    p.add_argument('--shared',action='store_true',help='Share actor weights across legs in the local outward frame')
    p.add_argument('--bootstrap',type=Path,help='Initialize the shared actor from successful left contacts')
    p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--population',type=int,default=12)
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,default=5)
    p.add_argument('--left-transfer',action='store_true',
                   help='Pair deterministic policy and base brake on new left-only starts')
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    torch.set_num_threads(1)
    torch.manual_seed(1991)
    rng=np.random.default_rng(1991)
    with np.load(args.primary) as data:primary=dict(data)
    teacher=None
    if args.teacher:
        with np.load(args.teacher) as data:teacher=dict(data)
    policy=Policy(teacher is not None or args.shared,args.shared)
    with torch.no_grad():
        if args.policy or args.resume:
            with np.load(args.policy or args.resume) as data:policy.load_state_dict({k:torch.from_numpy(data[k]) for k in policy.state_dict()})
    reference_policy=None
    if args.reference_policy:
        reference_policy=Policy(teacher is not None or args.shared,args.shared)
        with np.load(args.reference_policy) as data:
            reference_policy.load_state_dict({k:torch.from_numpy(data[k]) for k in reference_policy.state_dict()})
    if args.bootstrap:
        if not args.shared or args.policy or args.resume:
            p.error('bootstrap initializes a new shared actor')
        from go2_diagonal_leg_policy import initialize
        initialize(policy,args.bootstrap,AdamStep(policy,lr=.001))
        args.out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.out/'bootstrap.npz',**{k:v.numpy() for k,v in policy.state_dict().items()})
        if args.epochs==0:return
    if args.policy:
        if args.left_transfer:
            if args.encoder:
                p.error('left transfer uses paired brake variants in place of right-hand lanes')
            random=np.random.default_rng(94017)
            starts=[(w+int(random.choice([-2,-1,1,2])),h+random.uniform(-.012,.012))
                    for w,h in imp.STARTS]
            plant=imp.Plant(16)
            actor=imp.DiagonalPolicy(args.actor)
            # Same plant and command on both lanes. The first pair in each
            # group receives the original residual, the second the new actor.
            for reflected in (False,True):
                residual=Residual(32,primary,policy,2,0.,teacher,args.impact)
                study=Rollout(args.reference,True,load_brake=True,impulse=residual)
                out=args.out/('reflected' if reflected else 'original')
                replay(args.actor,out,[start for start in starts for _ in range(2)],
                       brake_study=study,left_only=True,reflect_left_warmup=reflected,
                       plant=plant,policy=actor)
            return
        study=Rollout(args.reference,True,load_brake=True,impulse=Residual(32,primary,policy,0,0.,teacher,args.impact))
        replay(args.actor,args.out,imp.STARTS,args.encoder,study,args.video_start)
        return
    pop=args.population
    plant=imp.Plant(8*pop)
    actor=imp.DiagonalPolicy(args.actor)
    optimizer=AdamStep(policy,lr=.0005)
    args.out.mkdir(parents=True,exist_ok=True)
    for epoch in range(args.epochs):
        starts=[(w+int(rng.choice([-2,-1,0,0,1,2])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
        std=.24-.10*epoch/max(1,args.epochs-1)
        if args.impact:std*=.65
        residual=Residual(16*pop,primary,policy,pop,std,teacher,args.impact,reference_policy)
        study=Rollout(args.reference,True,load_brake=True,impulse=residual)
        replay(args.actor,args.out/'scratch',[v for v in starts for _ in range(pop)],
               brake_study=study,left_only=True,reflect_left_warmup=epoch%2==0,plant=plant,policy=actor)
        r,passed=rewards(study,pop,args.out/'scratch')
        learn(policy,optimizer,residual,r)
        np.savez_compressed(args.out/'policy.npz',**{k:v.numpy() for k,v in policy.state_dict().items()})
        if (epoch+1)%8==0:
            np.savez_compressed(args.out/f'policy-{epoch+1:03}.npz',**{k:v.numpy() for k,v in policy.state_dict().items()})
        changed=residual.enabled.reshape(8,pop,2)[:,1:]
        print('epoch',epoch+1,'active passes',int((passed[:,1:]&changed).sum()),'/',int(changed.sum()),'sample passes',int(passed[:,1:].sum()),'/',passed[:,1:].size,
              'baseline',int(passed[:,0].sum()),'/16',flush=True)


if __name__=='__main__':
    main()
