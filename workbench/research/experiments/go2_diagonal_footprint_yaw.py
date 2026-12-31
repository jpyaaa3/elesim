"""Correct nominal Stand footprint rotation while the final diagonal is still swinging."""
import argparse
import csv
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import Residual
from go2_diagonal_mirror import replay
from go2_diagonal_paired_receive import DirectionalBrake, choose
from go2_diagonal_receive_ppo import load_policy


def registration(reference,points):
    centered=points-points.mean(axis=1,keepdims=True)
    sine=(reference[:,0]*centered[:,:,1]-reference[:,1]*centered[:,:,0]).sum(1)
    cosine=(reference*centered).sum((1,2))
    return np.arctan2(sine,cosine),centered


class FootprintBrake(DirectionalBrake):
    def __init__(self,reference,residual,selected,settings):
        super().__init__(reference,residual,selected)
        nominal=self.ref['feet'][:,:2]
        neutral=.5*(nominal+nominal[[1,0,3,2]]*[1.,-1.])
        self.neutral=neutral-neutral.mean(0)
        self.settings=settings
        self.offset=np.zeros((len(settings),4,2))

    def correct_final_placement(self,world,end,phase,u,feet,load):
        gain,limit=self.settings.T
        second=~self.first
        swing=second&(phase>.10)&(phase<.97)&(load<8.)
        active=self.impulse.enabled&(gain>0.)&(u>=0.)
        # Predict final locations by adding each swinging foot's remaining
        # commanded travel to its actual position. Planted feet stay measured.
        expected=feet[:,:,:2]+second[:,:,None]*(end[:,:,:2]-world[:,:,:2])
        angle,lever=registration(self.neutral,expected)
        error=np.arctan2(np.sin(angle-self.heading_at_stop),np.cos(angle-self.heading_at_stop))
        radius=(lever*lever).sum(2)
        ratio=radius.sum(1)/np.maximum(.01,(radius*second).sum(1))
        tangent=lever[:,:,[1,0]]*[-1.,1.]
        # Each update integrates a correction to the landing pad targets.
        # Already-landed pads keep their last target through the native blend.
        change=-(gain*error*ratio)[:,None,None]*tangent
        self.offset+=change*(swing&active[:,None])[:,:,None]
        cap=limit[:,None]/np.maximum(1.e-8,np.linalg.norm(self.offset,axis=2))
        self.offset*=np.minimum(1.,cap)[:,:,None]
        result=world.copy()
        result[:,:,:2]+=self.offset
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','primary','policy','root','out'):parser.add_argument(name,type=Path)
    parser.add_argument('--settings',type=Path)
    parser.add_argument('--encoder')
    parser.add_argument('--video-start',type=int,choices=range(8),default=4)
    args=parser.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    policy=load_policy(args.policy)
    with np.load(args.primary) as z:primary=dict(z)
    selected=choose(args.root)
    if args.settings:
        with np.load(args.settings) as z:cfg=np.tile(np.repeat(z['settings'],2,axis=0),(8,1))
        res=Residual(32,primary,policy,0,0.,impact=True)
        replay(args.actor,args.out,imp.STARTS,args.encoder,FootprintBrake(args.reference,res,selected,cfg),args.video_start)
        return
    profiles=np.array([(0.,.001),*[(g,c) for g in (.02,.07,.18) for c in (.005,.014)]])
    pop=len(profiles)
    settings=np.tile(np.repeat(profiles,2,axis=0),(8,1))
    rng=np.random.default_rng(2721)
    starts=[(w+int(rng.choice([-1,1])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
    plant=imp.Plant(8*pop);actor=imp.DiagonalPolicy(args.actor)
    metrics=[]
    for reflected in (False,True):
        res=Residual(len(settings),primary,policy,0,0.,impact=True)
        study=FootprintBrake(args.reference,res,selected,settings)
        out=args.out/('reflected' if reflected else 'original')
        replay(args.actor,out,[s for s in starts for _ in profiles],brake_study=study,
               left_only=True,reflect_left_warmup=reflected,plant=plant,policy=actor)
        with (out/'braking.csv').open() as f:
            y=np.array([[float(r[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm',
                        'peak_distance_cm','stand_ok')] for r in csv.DictReader(f)])
        metrics.extend(y.reshape(8,pop,2,5))
    m=np.array(metrics)
    with np.load(args.root/'references/references.npz') as z:bound=z['metrics'][:,:2,:,2:4].min(1)
    feasible=(m[...,2:4]<=bound[:,None]).all(3)&(m[...,4]>0)
    best=[]
    for d in (0,1):
        def rank(j):
            slip=m[:,j,d,0];yaw=m[:,j,d,1]
            return ((feasible[:,j,d]&(slip<=10)&(yaw<=.25)).sum(),
                    (feasible[:,j,d]&(yaw<=.25)).sum(),-np.maximum(slip/10,yaw/.25).mean())
        best.append(max(range(pop),key=rank))
    np.savez_compressed(args.out/'settings.npz',settings=profiles[best],profiles=profiles,metrics=m)
    print('left final footprint choices',best,flush=True)


if __name__=='__main__':
    main()
