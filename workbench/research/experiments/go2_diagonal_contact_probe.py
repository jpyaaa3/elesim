"""Measure the horizontal and vertical ground reaction at each pad during the frozen brake."""
import argparse
from pathlib import Path

import numpy as np
import torch

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import Policy, Residual, Rollout
from go2_diagonal_mirror import replay


def pad_reaction(plant):
    raw=plant.robot.get_contacts(with_entity=plant.scene.entities[0],is_padded=True)
    f=raw['force_a']
    upward=torch.where(f[...,2:]<0,-f,f)
    return torch.stack([(upward*((raw['link_a']==foot.idx)|(raw['link_b']==foot.idx))[:,:,None]
                         *raw['valid_mask'][:,:,None]).sum(1) for foot in plant.feet],1).cpu().numpy()


class Probe(Rollout):
    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        self.forces=[]

    def finish(self,plant,t,q,dq,pos,inv,feet,load,vel,heading,demand):
        reaction=pad_reaction(plant)
        np.testing.assert_allclose(reaction[:,:,2],load,rtol=1.e-5,atol=1.e-4)
        self.forces.append(reaction)
        super().finish(plant,t,q,dq,pos,inv,feet,load,vel,heading,demand)

    def save(self,out):
        super().save(out)
        np.savez_compressed(out/'forces.npz',forces=np.asarray(self.forces),age=np.asarray(self.log['age']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','seed','policy','out'):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as s:primary=dict(s)
    policy=Policy()
    with np.load(args.policy) as s:policy.load_state_dict({k:torch.from_numpy(s[k]) for k in policy.state_dict()})
    res=Residual(32,primary,policy,0,0.,impact=True)
    replay(args.actor,args.out,imp.STARTS,brake_study=Probe(args.reference,True,load_brake=True,impulse=res))


if __name__=='__main__':
    main()
