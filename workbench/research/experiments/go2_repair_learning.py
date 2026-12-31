"""Small on-policy adjustments to measured useful swing, load and brake terms.

The gait and motor loops continue at 50/100 Hz. A single sampled decision
persists for up to 200 ms, or until the next observed command change.
"""
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal

if __package__:
    from .go2_compound_residual import Episode, ResidualPPO, _mirror
    from .go2_repair_reward import returns
else:
    from go2_compound_residual import Episode, ResidualPPO, _mirror
    from go2_repair_reward import returns


SCHEMA='go2-cts-physical-response-v1'
# Real arm, after mapping joint space back to the four generalized coordinates.
ARM_SCALE=np.array([.2,1.,1.,1.,.2,1.,1.,1.])
LIMIT=np.array([1.5,2.,1.2])


def measured_arm(q,dq):
    values=np.stack((q,dq)).reshape(2,12)
    return np.column_stack([values[:,:2],values[:,2:7].mean(1),
                            values[:,7:12].mean(1)]).ravel()


class CorrectionPPO(ResidualPPO):
    """Reuse the version, optimizer and checkpoint protocol, with physical outputs."""
    def __init__(self,seed,branch='command',*,arm=True):
        if branch!='command' or not arm:
            raise ValueError('Expected three correction channels and arm measurements')
        super().__init__(seed,branch,arm=True)
        self.metadata=dict(schema=SCHEMA,arm_scale=ARM_SCALE.tolist(),limits=LIMIT.tolist())
        with torch.no_grad():
            self.log_std.fill_(np.log(.38))
            # Restore arm features before the first update. The final layer
            # still starts at zero so deterministic output is exactly fixed.
            rng=torch.Generator().manual_seed(seed+1)
            for network in (self.actor,self.critic):
                network[0].weight[:,-8:].uniform_(-.1,.1,generator=rng)
        for group in self.optimizer.param_groups:
            group['lr']=.0025

    @classmethod
    def load(cls,path,*,resume=True):
        agent=super().load(path,resume=resume)
        if (agent.metadata.get('schema')!=SCHEMA or agent.metadata['arm_scale']!=ARM_SCALE.tolist()
                or agent.metadata['limits']!=LIMIT.tolist()):
            raise ValueError('Mismatched Go2 correction checkpoint')
        return agent


class OnlineCorrection:
    def __init__(self,case):
        cfg=case['correction']
        self.explore=cfg.get('explore',False)
        self.agent=(CorrectionPPO.load(Path(cfg['weights']),resume=False) if cfg.get('weights')
                    else CorrectionPPO(cfg['seed']))
        if int(cfg.get('version',self.agent.version))!=self.agent.version:
            raise ValueError('Stale correction weights')
        self.reflect=case.get('reflect',False)
        self.history=deque(maxlen=case.get('delay',0)+1)
        self.cmd=None
        self.prev=np.zeros(3)
        self.records=[]
        self.generator=torch.Generator().manual_seed(int(cfg.get('draw',0)))
        self.power=case['event_stop']['power']

    def observe(self,robot,ids,array):
        q=array(robot.get_dofs_position(dofs_idx_local=ids))
        dq=array(robot.get_dofs_velocity(dofs_idx_local=ids))
        self.observe_sample(q,dq)

    def observe_sample(self,q,dq):
        self.history.append(measured_arm(q,dq))

    @torch.inference_mode()
    def step(self,k,s,gait,cmd,response,finish):
        if self.cmd is not None and np.array_equal(self.cmd,cmd) and k-self.records[-1][0]<20:
            return
        self.cmd=cmd.copy()
        h=gait.frames.copy()
        body=s.rot.apply(s.world_velocity)[0,:2].copy()
        loads=np.maximum(0.,s.loads[0])
        loads/=max(loads.sum(),1.)
        if self.reflect:
            h[:,:,:9]*=[-1,1,-1,1,-1,1,1,-1,-1]
            for i in (9,21,33):
                h[:,:,i:i+12]=_mirror(h[:,:,i:i+12].reshape(-1,12)).reshape(1,5,12)
            loads=loads[[1,0,3,2]]
            body[1]*=-1
        latent=gait.diagonal_actor.student_encoder(torch.from_numpy(h).flatten(1))[0].numpy()
        # Keep actual asymmetric arm kinematics in their own frame.
        obs=np.r_[latent,h[0,-1],body,loads,self.prev,self.history[0]/ARM_SCALE].astype(np.float32)
        if obs.shape!=(94,) or not np.isfinite(obs).all():
            raise ValueError('Invalid correction observation')
        x=torch.from_numpy(obs)[None]
        mean=self.agent.actor(x)
        if self.explore:
            std=self.agent.log_std.exp()
            z=mean+std*torch.randn(mean.shape,generator=self.generator)
            logp=Normal(mean,std).log_prob(z).sum().item()
            value=self.agent.critic(x).item()
        else:
            z=mean
            logp=value=0.
        applied=np.array([bool(cmd[1]),bool(cmd[1]),bool(cmd[0]>0 and hasattr(finish,'power'))])
        self.prev=z[0].tanh().numpy()*applied
        change=self.prev*LIMIT
        response.adjust=change[:2]
        if hasattr(finish,'power'):
            finish.power=self.power+change[2]
        self.records.append((k,obs,z[0].numpy(),logp,value,self.prev.copy()))

    def export(self):
        if not self.records:
            raise ValueError('No physical correction steps')
        names=('draw_tick','draw_obs','draw_z','draw_logp','draw_value','draw_action')
        return dict(draw_version=self.agent.version,draw_explore=self.explore,
                    **{k:np.asarray(v) for k,v in zip(names,zip(*self.records))})


def rollout(raw,n,teacher):
    if not bool(raw['draw_explore']):
        raise ValueError('Evaluation trials cannot train the policy')
    values,guide=returns(raw['rows'],raw['draw_tick'],raw['draw_action'],n,bool(str(raw['fault'])),teacher)
    return (Episode(raw['draw_obs'],raw['draw_z'],raw['draw_logp'].astype(np.float32),
                    raw['draw_value'].astype(np.float32),values.astype(np.float32),
                    int(raw['draw_version'])),guide)
