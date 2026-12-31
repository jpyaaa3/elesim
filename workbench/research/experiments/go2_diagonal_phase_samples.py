"""Measure leftward brake-entry coverage over uninterrupted gait phases."""
import argparse
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as imp
from go2_cts_batch import foot_sample
from go2_diagonal_capture_bank import pulse
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy,mirror_joints


class Sampler(BrakeStudy):
    def __init__(self,reference,primary,lanes,lookback):
        super().__init__(reference,True,load_brake=True,impulse=pulse(primary,lanes))
        self.lookback=lookback
        self.state=np.full((lanes,lookback+1,48),np.nan)
        self.duration=300+lookback//2

    def cts_brake_command(self,cmd,age,vel,omega,yaw_error,plant):
        ids=np.flatnonzero((age>=-self.lookback)&(age<=0))
        if not len(ids):return
        q,dq=plant.joints()
        feet,load=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
        pos,_,inv,_,_=plant.state()
        right=self.goal[ids,1]<0
        order=np.where(right[:,None],[1,0,3,2],[0,1,2,3])
        def sort(values):return values[ids][np.arange(len(ids))[:,None],order]
        sign=np.where(right,-1,1)
        # Align foot speeds to the horizontal heading, retaining vertical speed.
        rot=inv[ids].inv()
        yaw=rot.as_euler('xyz')[:,2]
        c,s=np.cos(yaw),np.sin(yaw)
        v=sort(plant.robot.get_links_vel()[:,self.foot_links].cpu().numpy())
        v=np.stack((c[:,None]*v[:,:,0]+s[:,None]*v[:,:,1],
                    sign[:,None]*(-s[:,None]*v[:,:,0]+c[:,None]*v[:,:,1]),v[:,:,2]),axis=2)
        x=np.column_stack((np.where(right[:,None],mirror_joints(q[ids]),q[ids]),
                           .022*np.where(right[:,None],mirror_joints(dq[ids]),dq[ids]),
                           .05*np.clip(sort(load)/120.,0,1),sort(feet)[:,:,2]*3.,
                           .065*v.reshape(-1,12),pos[ids,2]*3.,vel[ids,0],
                           sign*vel[ids,1],vel[ids,2]))
        self.state[ids,age[ids]+self.lookback]=x

    def save(self,out):
        if not np.isfinite(self.state).all():raise ValueError('incomplete phase sample')
        np.savez_compressed(out/'entries.npz',state=self.state,goal=self.goal,wait=self.wait,heading=self.heading,
                            ticks=np.arange(self.duration-self.lookback,self.duration+1))
        if self.lookback==0:
            super().save(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','seed','out'):p.add_argument(key,type=Path)
    p.add_argument('--fixed',action='store_true')
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as z:primary=dict(z)
    if args.fixed:
        replay(args.actor,args.out,imp.STARTS,brake_study=Sampler(args.reference,primary,32,0))
        return
    rng=np.random.default_rng(98211)
    starts=[(int(w),h) for w,h in zip(rng.integers(82,110,64),rng.uniform(-.075,.075,64))]
    plant=imp.Plant(64);actor=imp.DiagonalPolicy(args.actor)
    for reflected in (False,True):
        study=Sampler(args.reference,primary,128,40)
        replay(args.actor,args.out/('reflected' if reflected else 'original'),starts,
               left_only=True,reflect_left_warmup=reflected,brake_study=study,plant=plant,policy=actor,
               walk_ticks=np.full(len(starts),study.duration))


if __name__=='__main__':
    main()
