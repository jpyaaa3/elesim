"""Identify the effect of final-pair placement on native-Stand yaw, using only left walks."""
import argparse
import csv
from pathlib import Path
import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import Residual
from go2_diagonal_footprint_yaw import FootprintBrake,registration
from go2_diagonal_mirror import replay
from go2_diagonal_paired_receive import choose
from go2_diagonal_receive_ppo import load_policy


def wrap(x):
    return np.arctan2(np.sin(x),np.cos(x))


class TerminalPair(FootprintBrake):
    def __init__(self,reference,residual,selected,angle,model=None,model_mask=None):
        super().__init__(reference,residual,selected,np.zeros((len(angle),2)))
        self.angle=angle.copy()
        self.model=model
        self.model_mask=np.ones(len(angle),bool) if model_mask is None else model_mask
        self.measured=np.zeros(len(angle),bool)
        self.feature=np.zeros((len(angle),13))
        self.fixed=np.zeros((len(angle),4),bool)
        self.fixed_offset=np.zeros((len(angle),4,2))

    def correct_final_placement(self,world,end,phase,u,feet,load):
        second=~self.first
        progress=(phase*second).sum(1)/2.
        trigger=~self.measured&(u>=0)&(progress>=.20)
        expected=feet[:,:,:2]+second[:,:,None]*(end[:,:,:2]-world[:,:,:2])
        angle,lever=registration(self.neutral,expected)
        if trigger.any():
            yaw0=self.heading_at_stop
            sign=np.sign(self.goal[:,1])
            rpy=self.log['rpy'][-1]
            yaw=sign*rpy[:,2]
            previous=self.log['rpy'][-2][:,2] if len(self.log['rpy'])>1 else rpy[:,2]
            speed=self.log['vel'][-1]
            a=expected[:,0]-expected[:,3];b=expected[:,1]-expected[:,2]
            angles=[wrap(np.arctan2(pair[:,1],pair[:,0])-np.arctan2(ref[1],ref[0])-yaw0)
                    for pair,ref in ((a,self.neutral[0]-self.neutral[3]),(b,self.neutral[1]-self.neutral[2]))]
            x=np.column_stack((np.rad2deg(wrap(yaw-yaw0)),np.rad2deg(wrap(angle-yaw)),
                np.rad2deg(angles[0]),np.rad2deg(angles[1]),np.rad2deg(wrap(yaw-previous*sign)),
                rpy[:,0]*sign,rpy[:,1],speed[:,0],speed[:,1]*sign,load/100.))
            self.feature[trigger]=x[trigger]
            self.measured[trigger]=True
            if self.model is not None:
                for d in (0,1):
                    ids=np.flatnonzero(trigger&self.model_mask&((self.goal[:,0]<0)==d))
                    if len(ids):
                        self.angle[ids]=command(x[ids],self.model,d)
        travel=np.clip((progress-.20)/.48,0.,1.)
        travel=travel**2*(3.-2.*travel)
        denominator=np.maximum(.01,((lever**2).sum(2)*second).sum(1))
        gain=(lever**2).sum((1,2))/denominator
        offset=np.deg2rad(self.angle*gain*travel)[:,None,None]*lever[:,:,[1,0]]*[-1.,1.]
        offset*=second[:,:,None]*self.impulse.enabled[:,None,None]
        landed=(progress[:,None]>.45)&second&(load>15.)&~self.fixed
        self.fixed_offset[landed]=self.offset[landed]
        self.fixed|=landed
        self.offset=np.where(self.fixed[:,:,None],self.fixed_offset,offset)
        result=world.copy();result[:,:,:2]+=self.offset
        return result


def command(x,model,d):
    center=model['center'][d];scale=model['scale'][d]
    return np.clip(((x-center)/scale).clip(-3,3)@model['weights'][d]+model['intercept'][d],-2.,2.)


def fit(x,cycles,degrees,ids):
    centers=[];scales=[];weights=[];intercepts=[]
    for d in (0,1):
        # Estimate signed sensitivity around the unmodified landing. The
        # other yaw windows constrain a change to the release interval.
        v=cycles[ids,:,d]
        deriv=(v[:,2]-v[:,1])/(degrees[2]-degrees[1])
        baseline=v[:,0]
        trial=np.linspace(-2.,2.,81)
        predicted=baseline[:,None]+trial[None,:,None]*deriv[:,None]
        ideal=trial[(abs(predicted).max(2)+.015*abs(trial)).argmin(1)]
        xx=x[ids,d];center=xx.mean(0);scale=np.maximum(xx.std(0),.001)
        design=((xx-center)/scale).clip(-3,3)
        # Ridge shrinkage limits extrapolation on newly encountered foot layouts.
        target=ideal.mean();w=np.linalg.solve(design.T@design+len(xx)*.25*np.eye(xx.shape[1]),design.T@(ideal-target))
        centers.append(center);scales.append(scale);weights.append(w);intercepts.append(target)
    return dict(center=np.array(centers),scale=np.array(scales),weights=np.array(weights),intercept=np.array(intercepts))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('actor','reference','primary','policy','root','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,choices=range(8),default=4)
    args=p.parse_args();imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.primary) as z:primary=dict(z)
    selected=choose(args.root);policy=load_policy(args.policy)
    if args.model:
        with np.load(args.model) as z:model=dict(z)
        res=Residual(32,primary,policy,0,0.,impact=True)
        study=TerminalPair(args.reference,res,selected,np.zeros(32),model)
        replay(args.actor,args.out,imp.STARTS,args.encoder,study,args.video_start)
        np.savetxt(args.out/'landing-degrees.csv',study.angle,delimiter=',')
        return
    degrees=np.array([0.,-.5,.5,-1.5,1.5,-3.,3.])
    pop=len(degrees);rng=np.random.default_rng(93481)
    actor=imp.DiagonalPolicy(args.actor);plant=imp.Plant(8*pop)
    points=[];metrics=[];cycles=[];prediction=[]
    for batch in range(6):
        starts=[(w+int(rng.choice([-2,-1,0,1,2])),h+rng.uniform(-.018,.018)) for w,h in imp.STARTS]
        out=args.out/'scratch'
        res=Residual(16*pop,primary,policy,0,0.,impact=True)
        model=None
        if batch==4:
            model=fit(np.array(points),np.array(cycles),degrees,np.arange(32))
            np.savez_compressed(args.out/'model.npz',**model)
        elif batch==5:
            with np.load(args.out/'model.npz') as z:model=dict(z)
        angle=np.tile(np.repeat(degrees,2),8)
        predicted_lanes=(np.arange(len(angle))//2)%pop==pop-1
        if model is not None:
            angle[predicted_lanes]=0.
        study=TerminalPair(args.reference,res,selected,angle,model,predicted_lanes)
        replay(args.actor,out,[s for s in starts for _ in range(pop)],brake_study=study,left_only=True,
               reflect_left_warmup=batch%2==0,plant=plant,policy=actor)
        with (out/'braking.csv').open() as f:
            m=np.array([[float(r[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')]
                        for r in csv.DictReader(f)]).reshape(8,pop,2,5)
        age=np.array(study.log['age']);rpy=np.array(study.log['rpy'])
        ix=np.argmax(age==0,axis=0)+np.arange(0,193,48)[:,None]
        yaw=np.rad2deg(np.diff(np.unwrap(rpy[ix,np.arange(16*pop),2],axis=0),axis=0)).T.reshape(8,pop,2,4)
        np.testing.assert_allclose(abs(yaw).max(3),m[...,1],atol=1.e-6)
        x=study.feature.reshape(8,pop,2,-1)
        np.testing.assert_array_equal(x,np.broadcast_to(x[:,:1],x.shape))
        points.extend(x[:,0]);metrics.extend(m);cycles.extend(yaw);prediction.extend(study.angle.reshape(8,pop,2))
        np.savez_compressed(args.out/'trials.npz',points=points,metrics=metrics,cycles=cycles,degrees=degrees,prediction=prediction)
        print('left footprint batch',batch+1,'base yaw',int((m[:,0,:,1]<=.25).sum()),
              'last lane yaw',int((m[:,-1,:,1]<=.25).sum()),'/16',flush=True)


if __name__=='__main__':
    main()
