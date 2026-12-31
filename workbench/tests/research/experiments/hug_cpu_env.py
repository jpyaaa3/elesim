"""Four deterministic CPU lanes for the reverse, Home and pipeline adapters."""
from types import SimpleNamespace

import numpy as np


def reverse_env():
    import torch
    from tensordict import TensorDict
    from workbench.research.experiments.hug_reverse_rl.environment import CurriculumEnv
    from workbench.research.experiments.hug_reverse_rl.schedule import Curriculum
    from workbench.research.experiments.hug_c.configure import DEFAULTS
    n=4
    class Core:
        num_envs=n;device='cpu';num_actions=4;cfg={};s=dict(DEFAULTS)
        experiment={'settings':s};max_episode_length=200
        def __init__(self):
            self.pose=torch.zeros((n,4));self.velocity=torch.zeros((n,4));self.object_pos=torch.zeros((n,3))
            self.goal=torch.zeros(4);self.dofs=list(range(4));self.mapper=SimpleNamespace(waypoint=torch.zeros((n,4)),joint_targets=lambda:self.pose)
            self.success=torch.zeros(n,dtype=torch.bool);self.fault=torch.zeros_like(self.success);self.macro_wrong=torch.zeros(n)
            self.last_touch=torch.zeros((n,2));self.last_floor=torch.zeros_like(self.success);self.last_wrong_face=torch.zeros_like(self.success)
            self.episode_length_buf=torch.zeros(n,dtype=torch.long)
            self.scene=SimpleNamespace(robot=SimpleNamespace(control_dofs_position=lambda *a,**k:None))
            self.ledger=SimpleNamespace(reset=lambda ids,actual,goal:setattr(self,'ledger_pose',actual.clone()))
        def actual(self):return self.pose
        def reset(self,ids):
            self.pose[ids]=0;self.velocity[ids]=0;self.object_pos[ids]=0
            self.success[ids]=False;self.fault[ids]=False;self.macro_wrong[ids]=0
        def get_observations(self):
            return TensorDict({'policy':torch.zeros((n,20)),'privileged':torch.zeros((n,8))},batch_size=[n])
        def step(self,actions):
            self.success[:]=True
            return self.get_observations(),torch.ones(n),torch.ones(n,dtype=torch.bool),{'log':{}}
    core=Core();env=object.__new__(CurriculumEnv);env.core=core
    env.auto_reset=True;env.mode='curriculum';env.fixed_bin=0
    env.plan={'pool_ticks':[0,25,50]};env.schedule=Curriculum(3,dict(window=4,cooldown_steps=1))
    env.bins=np.zeros(n,int);env.epochs=np.zeros(n,int)
    env.episode_wrong=torch.zeros(n,dtype=torch.bool)
    class Bank:
        entries={k:{'sample':dict(touch=np.ones((n,2)),floor=np.ones(n,bool),wrong=np.zeros(n,bool))} for k in (-1,0,1,2)}
        def restore(self,bins,ids):
            for b,i in zip(bins,ids):
                core.pose[i]=float(b)+.25;core.velocity[i]=float(b)+.75;core.object_pos[i]=float(b)+.5
    env.bank=Bank();return env


def home_env():
    import torch
    from workbench.research.experiments.hug_home_rl.environment import HomeEnv
    from workbench.research.experiments.hug_home_rl.schedule import WindowCurriculum
    from workbench.research.experiments.hug_home_rl.smoothness import Smoothness
    old=reverse_env();env=object.__new__(HomeEnv);env.__dict__.update(old.__dict__)
    env.plan={'pool_ticks':[110,50,0]};env.schedule=WindowCurriculum(3,dict(window=4,cooldown_steps=1))
    env.smooth=Smoothness(4,np.ones(4),.1,xp=torch,device='cpu')
    env.lift_seen=torch.zeros(4,dtype=torch.bool);env.core.ledger.finished=torch.zeros(4,dtype=torch.bool)
    return env
