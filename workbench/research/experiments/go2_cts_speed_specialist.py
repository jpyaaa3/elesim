"""Refine one failed command without modifying the already accepted speeds or idle warmup."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_lateral_curriculum import SPEEDS, SpeedCalibration
from go2_cts_pilot_scores import analyze
from go2_cts_ppo import Agent, optimize
from go2_cts_rollout import Plant, collect
from go2_left_start_speed import landing_returns, summarize


def restore(file,cfg):
    ck=torch.load(file,map_location='cpu',weights_only=False)
    agent=Agent(cfg)
    agent.actor=SpeedCalibration(agent.actor,ck['direction'],0.,ck['feedback_gain'],ck.get('travel_mode',1))
    agent.actor.swing_rad=ck.get('swing_rad',0.)
    agent.actor.posture_clock=ck.get('posture_clock',False)
    agent.load_state_dict(ck['model'])
    return agent.actor,ck


class ConditionalActor(torch.nn.Module):
    def __init__(self,base,expert,speed):
        super().__init__()
        self.base=base.requires_grad_(False)
        self.expert=expert
        self.speed=speed

    def forward(self,history,context,command_scale=None):
        selected=(context[:,6:7]-self.speed).abs()<1.e-5
        task=context[:,:6]
        return torch.where(selected,self.expert(history,task,command_scale),self.base(history,task,command_scale))


class ConditionalAgent(Agent):
    def value(self,h,context):
        return super().value(h,context[:,:6])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',required=True,type=Path)
    parser.add_argument('--expert',required=True,type=Path)
    parser.add_argument('--speed',required=True,type=float)
    parser.add_argument('--blocks',type=int,default=4)
    args=parser.parse_args()
    root=Path(__file__).parent
    cfg=json.loads((root/'go2_cts_pilot.json').read_text())
    p=Plant(len(SPEEDS))
    torch.manual_seed(cfg['training_seed'])
    base,ck=restore(args.base,cfg)
    expert,ex=restore(args.expert,cfg)
    direction=ck['direction']
    if args.speed*direction<=0 or abs(args.speed) not in SPEEDS:
        raise ValueError('Expected the signed failed speed from the curriculum')
    for key in ('direction','feedback_gain','swing_rad','posture_clock','cross_track_gain'):
        if ck.get(key,0)!=ex.get(key,0):
            raise ValueError(f'Candidate observation contract differs at {key}')
    a=ConditionalAgent(cfg)
    a.critic.load_state_dict({k[7:]:v for k,v in ex['model'].items() if k.startswith('critic.')})
    a.log_std.data.copy_(ex['model']['log_std'])
    a.actor=ConditionalActor(base,expert,args.speed)
    opt=torch.optim.Adam([{'params':list(expert.parameters())+[a.log_std],'lr':cfg['actor_lr']},
                          {'params':a.critic.parameters(),'lr':cfg['critic_lr']}])
    kwargs=dict(lateral_feedback=direction if base.feedback_gain else 0,
                step_clock=direction if base.swing_rad else 0,posture_clock=base.posture_clock,
                cross_track_gain=ck.get('cross_track_gain',0.))
    cases=[(1,direction*s,0.) for s in SPEEDS]
    # Measure the protected traces using the exact same lane layout and initial conditions.
    ref=Agent(cfg)
    ref.actor=base
    original,_=collect(p,ref,cases,300,150,100,evaluation=True,**kwargs)
    mask=original['cases'][:,1]!=args.speed
    for block in range(args.blocks+1):
        data,_=collect(p,a,cases,300,150,100,evaluation=True,command_context=True,**kwargs)
        for key in ('state','loads','feet'):
            np.testing.assert_array_equal(data[key][:,mask],original[key][:,mask])
        np.savez_compressed(f'block-{block}.npz',**data)
        rows=[]
        for i,(_,v,_) in enumerate(data['cases']):
            r=summarize(data['state'][:,i],data['feet'][:,i],data['loads'][:,i],direction=direction)
            ok=r['passed'] and abs(r['total_mm']-abs(v)*6000)<=abs(v)*1200
            if abs(v)==.025:
                ok=ok and abs(r['late_mm_s']-25)<=5
            rows.append(dict(pose='home' if i<len(SPEEDS) else 'capture',speed=v,qualified=bool(ok),**r))
        with Path(f'block-{block}.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        flags=[all(r['qualified'] for r in rows if abs(r['speed'])==v) for v in SPEEDS]
        torch.save(dict(model=a.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                        direction=direction,speed=args.speed,flags=flags,updates=block*4,command_context=True,
                        feedback_gain=base.feedback_gain,swing_rad=base.swing_rad,posture_clock=base.posture_clock,
                        cross_track_gain=ck.get('cross_track_gain',0.)),f'block-{block}.pt')
        print(block,flags,'protected lane parity exact',flush=True)
        if all(flags):
            torch.jit.trace(a.actor.eval(),(torch.zeros(1,5,45),torch.zeros(1,7))).save('actor.pt')
            break
        if block==args.blocks:
            break
        for _ in range(4):
            data,records=collect(p,a,[(1,args.speed,0.)]*len(SPEEDS),300,150,100,evaluation=False,
                                 command_context=True,**kwargs)
            reward,rows=analyze(data,cfg['gamma'])
            if any(r['fall'] for r in rows):
                raise RuntimeError('Fall during sampled rollout')
            print(optimize(a,opt,records,reward+landing_returns(data,cfg['gamma']),cfg),flush=True)


if __name__=='__main__':
    main()
