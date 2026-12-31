"""Identify per-tick brake sensitivities with actual +/- motor pulses at identical left states."""
import argparse
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import Residual
from go2_diagonal_mirror import replay
from go2_diagonal_paired_receive import DirectionalBrake, choose
from go2_diagonal_receive_ppo import load_policy
from go2_diagonal_stop import mirror_joints


def horizontal(v,yaw,side):
    c=np.cos(yaw)[:,None];s=np.sin(yaw)[:,None]
    return np.stack((c*v[:,:,0]+s*v[:,:,1],side[:,None]*(-s*v[:,:,0]+c*v[:,:,1])),axis=2)


class ContactProbe(DirectionalBrake):
    def __init__(self,reference,res,selected,ticks,perturb):
        super().__init__(reference,res,selected)
        self.ticks=ticks;self.perturb=perturb
        n=len(ticks);self.features=np.full((n,55),np.nan)
        self.anchor=np.zeros((n,4,2));self.loaded=np.zeros((n,4),bool)
        self.last_yaw=np.zeros(n);self.start_yaw=np.zeros(n)

    def sample(self,plant,t,ids,q,dq):
        feet=self.log['feet'][-1][ids]
        load=self.log['load'][-1][ids];pos=self.log['pos'][-1][ids]
        rpy=self.log['rpy'][-1][ids]
        vel=self.log['vel'][-1][ids]
        contact=load>1.;entry=t[ids]==0.
        self.start_yaw[ids[entry]]=rpy[entry,2]
        renew=~self.loaded[ids]|~contact|entry[:,None]
        self.anchor[ids]=np.where(renew[:,:,None],feet[:,:,:2],self.anchor[ids])
        self.loaded[ids]=contact
        side=np.sign(self.goal[ids,1]);right=side<0
        order=np.where(right[:,None],[1,0,3,2],[0,1,2,3])
        row=np.arange(len(ids))[:,None]
        speed=plant.robot.get_links_vel()[:,self.foot_links].cpu().numpy()[ids]
        drift=horizontal(feet[:,:,:2]-self.anchor[ids],self.start_yaw[ids],side)[row,order]
        pv=horizontal(speed[:,:,:2],self.start_yaw[ids],side)[row,order]
        qcan=np.where(right[:,None],mirror_joints(q[ids]),q[ids])
        dqcan=np.where(right[:,None],mirror_joints(dq[ids]),dq[ids])
        x=np.column_stack((qcan,.025*dqcan,.11*np.clip(load[row,order]/120.,0.,1.5),
                          .08*pv.reshape(len(ids),8),7.*drift.reshape(len(ids),8),
                          2.*(feet[:,:,2]-.022)[row,order],.15*vel[:,0],.15*side*vel[:,1],
                          .15*vel[:,2],.4*rpy[:,0]*side,.4*rpy[:,1],pos[:,2],.8*t[ids]))
        return x,drift,side

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        nominal=super().filter_motor_effort(plant,t,lanes,tau,q,dq)
        ids=lanes[(t[lanes]>=0.)&(t[lanes]<=.25)]
        if not len(ids):return nominal
        x,_,side=self.sample(plant,t,ids,q,dq)
        event=np.rint(100*t[ids]).astype(int)==self.ticks[ids]
        self.features[ids[event]]=x[event]
        perturb=self.perturb[ids[event]]
        if len(perturb):
            nominal[ids[event]]+=np.where(side[event,None]<0,mirror_joints(perturb),perturb)
        return nominal

    def summarize(self):
        age=np.array(self.log['age']);n=len(self.ticks);lanes=np.arange(n)
        ix=np.argmax(age==0,axis=0)+np.arange(221)[:,None]
        np.testing.assert_array_equal(age[ix,lanes],np.broadcast_to(np.arange(221)[:,None],ix.shape))
        feet=np.array(self.log['feet'])[ix,lanes,:,:2]
        load=np.array(self.log['load'])[ix,lanes]>1
        anchors=np.maximum.accumulate(np.where(load&np.roll(load,1,axis=0),0,np.arange(221)[:,None,None]),axis=0)
        drift=feet-feet[anchors,lanes[None,:,None],np.arange(4)[None,None,:]]
        drift*=load[:,:,:,None]
        assert np.all(self.goal[:,1]>0)
        yaw=np.array(self.log['rpy'])[ix,lanes,2]
        v=[]
        for lo,hi in ((1,5),(5,11),(11,22)):
            segment=drift[self.ticks[None,:]+np.arange(lo,hi)[:,None],lanes]
            peak=np.argmax(np.linalg.norm(segment,axis=3),axis=0)
            value=segment[peak,lanes[:,None],np.arange(4)]
            v.append(horizontal(value,yaw[0],np.ones(n)).reshape(n,8)*100.)
        v.append(np.rad2deg(np.diff(np.unwrap(yaw,axis=0)[::48],axis=0)).T/.25)
        pos=np.array(self.log['pos'])[ix,lanes,:2];d=np.linalg.norm(pos-pos[0],axis=2)
        v.append(np.column_stack((d[-1],d.max(0)))*10.)
        return np.column_stack(v)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('actor','reference','primary','policy','root','out'):p.add_argument(k,type=Path)
    p.add_argument('--batches',type=int,default=16)
    args=p.parse_args();imp.KNOTS=imp.FINE_KNOTS
    selected=choose(args.root);policy=load_policy(args.policy)
    with np.load(args.primary) as z:primary=dict(z)
    rng=np.random.default_rng(83218)
    pop=25;eps=1.5
    controls=np.r_[np.zeros((1,12)),eps*np.eye(12),-eps*np.eye(12)]
    probe=np.tile(np.repeat(controls,2,axis=0),(8,1))
    plant=imp.Plant(8*pop);actor=imp.DiagonalPolicy(args.actor);args.out.mkdir(parents=True,exist_ok=True)
    xx=[];yy=[];jac=[];curvature=[];times=[]
    for batch in range(args.batches):
        starts=[(w+int(rng.choice([-2,-1,0,1,2])),h+rng.uniform(-.02,.02)) for w,h in imp.STARTS]
        ticks=rng.permutation([0,2,4,6,8,10,13,17])+batch%2
        event=np.repeat(ticks,pop*2)
        res=Residual(len(event),primary,policy,0,0.,impact=True)
        study=ContactProbe(args.reference,res,selected,event,probe)
        replay(args.actor,args.out/'scratch',[s for s in starts for _ in controls],brake_study=study,
               left_only=True,reflect_left_warmup=batch%2==0,plant=plant,policy=actor)
        features=study.features.reshape(8,pop,2,-1)
        if not np.isfinite(features).all():raise ValueError('Missing intervention state')
        np.testing.assert_array_equal(features,np.broadcast_to(features[:,:1],features.shape))
        y=study.summarize().reshape(8,pop,2,-1)
        xx.extend(features[:,0]);yy.extend(y[:,0]);times.extend(ticks)
        jac.extend(((y[:,1:13]-y[:,13:])/(2.*eps)).transpose(0,2,3,1))
        curvature.extend(np.abs(.5*(y[:,1:13]+y[:,13:])-y[:,:1]).mean(1))
        np.savez_compressed(args.out/'responses.npz',x=xx,base=yy,derivative=jac,curvature=curvature,ticks=times)
        print('paired contact derivatives',batch+1,'of',args.batches,flush=True)


if __name__=='__main__':
    main()
