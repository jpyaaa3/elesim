"""Replay left-trained multi-entry trajectories only inside their verified neighborhoods."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import Policy,Residual,Rollout
from go2_diagonal_mirror import replay


@dataclass
class LeftTrajectory:
    direction: int
    center: np.ndarray
    radius: float
    curve: np.ndarray
    gain: np.ndarray | None = None
    feature_center: np.ndarray | None = None
    axis: np.ndarray | None = None

    def at(self,entry):
        if self.gain is None:
            return self.curve
        weight=np.clip((entry-self.feature_center)@self.axis,-1.5,1.5)
        return np.clip(self.curve+weight*self.gain,-16.,16.)


class ClusterBrake(Residual):
    def __init__(self,primary,policy,models):
        super().__init__(32,primary,policy,0,0.,impact=True)
        self.models=models
        self.selected=np.full(32,-1,int)

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        for i in np.flatnonzero((t==0)&self.enabled):
            d=int(goal[i,0]<0)
            match=[]
            for k,model in enumerate(self.models):
                if model.direction!=d:continue
                distance=np.linalg.norm(self.onset[i]-model.center)
                if distance<=model.radius:match.append((distance,k))
            if match:
                _,k=min(match)
                self.coefficients[i]=self.models[k].at(self.onset[i])
                self.selected[i]=k

    def __call__(self,t,first,goal):
        original=super().__call__(t,first,goal)
        robust=imp.CatchImpulse.__call__(self,t,first,goal)
        return np.where((self.selected>=0)[:,None],robust,original)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','seed','policy','out'):p.add_argument(name,type=Path)
    p.add_argument('clusters',nargs='+',type=Path)
    p.add_argument('--encoder',type=Path)
    p.add_argument('--video-start',type=int,choices=range(len(imp.STARTS)),default=0)
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as z:primary=dict(z)
    policy=Policy()
    with np.load(args.policy) as z:policy.load_state_dict({k:torch.from_numpy(z[k]) for k in policy.state_dict()})
    models=[]
    for root in args.clusters:
        with np.load(root/'trajectory.npz') as learn,np.load(root/'holdout.npz') as test:
            certified=(learn['training_count']==3)&test['passed'][:,0,1]
            for g,d in zip(*np.where(certified)):
                points=np.concatenate((learn['centers'][g,:,d],test['centers'][g,:,d]))
                center=points.mean(0)
                radius=np.linalg.norm(points-center,axis=1).max()+1.e-8
                optional={k:learn[k][g,d] for k in ('gain','feature_center','axis') if k in learn}
                models.append(LeftTrajectory(d,center,radius,learn['curves'][g,d],**optional))
    brake=ClusterBrake(primary,policy,models)
    replay(args.actor,args.out,imp.STARTS,args.encoder,video_start=args.video_start,
           brake_study=Rollout(args.reference,True,load_brake=True,impulse=brake))
    np.savetxt(args.out/'source.csv',brake.selected,fmt='%d',header='validated_left_neighborhood',comments='')
    print('four-entry left certificates',len(models),'activated',sum(brake.selected>=0),flush=True)


if __name__=='__main__':
    main()
