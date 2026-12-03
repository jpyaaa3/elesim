"""Fit a local MPC kinematic teacher once, then train planted-body references with PPO."""
import argparse
import faulthandler
import json
from pathlib import Path

import numpy as np
import torch

from elesim_sim.robot.go2.foot_workspace import foot_position_body, foot_angles_body
import go2_flat_ab as ab
from go2_cts_ppo import Agent, optimize
from go2_cts_rollout import EVAL_CASES, Plant, collect
from go2_cts_pilot_scores import analyze
from go2_cts_primitive_ppo import assess


CASES = EVAL_CASES[6:]


# Contact loss was observed after 5.7 s. Sample the entire evaluated hold in PPO.
MOTION_TICKS = 300
HOLD_TICKS = 150
WARMUP_TICKS = 100


def teacher_weights():
    q = ab.REF[ab.LEG_ORDER].reshape(4,3)
    feet = np.stack([foot_position_body(i,leg) for i,leg in enumerate(q)])
    offsets = np.array([(x,y) for x in (-.025,-.01,0.,.01) for y in (-.025,0.,.025)])
    actions = []
    for xy in offsets:
        angles = np.stack([foot_angles_body(i,f-np.r_[xy,0.]) for i,f in enumerate(feet)])
        actions.append(((angles-q)/.25).flatten())
    weights = np.linalg.lstsq(offsets,actions,rcond=None)[0].T
    return torch.as_tensor(weights,dtype=torch.float32)


class PlantedActor(torch.nn.Module):
    def __init__(self,base,support_feedback=False,joint_anchor=False):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.support_feedback = support_feedback
        self.joint_anchor = joint_anchor
        self.stiffness = torch.nn.Parameter(torch.zeros(1))
        self.support_gain = torch.nn.Parameter(torch.ones(1))
        q = ab.REF[ab.LEG_ORDER].reshape(4,3)
        feet = np.stack([foot_position_body(i,v) for i,v in enumerate(q)])
        up = np.stack([foot_angles_body(i,f-[0.,0.,.005]) for i,f in enumerate(feet)])
        down = np.stack([foot_angles_body(i,f+[0.,0.,.005]) for i,f in enumerate(feet)])
        self.vertical = torch.nn.Parameter(torch.as_tensor(((up-down)/.0025).flatten(),dtype=torch.float32))
        self.displacement = torch.nn.Linear(2,12,bias=False)
        self.displacement.weight.data.copy_(teacher_weights())
        self.gain = torch.nn.Parameter(torch.ones(1))
        self.register_parameter('forward_scale',None)

    def forward(self,frames,context):
        task = context[:,:6]
        base = self.base(frames,task)
        anchor = context[:,7:19]
        command = context[:,19:21]
        fraction = context[:,21:22]
        remaining = task[:,4:6] - (1-fraction)*command
        feedforward=fraction*command
        if self.forward_scale is not None:
            forward=context[:,43:44]>0
            feedforward=torch.where(forward,feedforward*self.forward_scale.clamp(0.,1.5),feedforward)
        shift = feedforward + self.gain.clamp(0.,3.)*remaining
        mean = anchor + self.displacement(shift.clamp(-.05,.05))
        if self.support_feedback:
            slip = context[:,22:30].reshape(-1,4,2)
            correction = (self.support_gain.clamp(0.,16.)*slip).clamp(-.06,.06)
            per_leg = self.displacement.weight.reshape(4,3,2)
            mean = mean + torch.einsum('lqx,blx->blq',per_leg,correction).flatten(1)
            mean = mean + self.vertical*context[:,30:31].clamp(-.03,.03)
        if self.joint_anchor:
            # Maintain the original loaded torque at transition. The physical PD
            # loop and torque-speed envelope remain identical across candidates.
            relative = (context[:,31:43]-frames[:,-1,9:21])/.25
            k = self.stiffness.clamp(0.,5.)
            mean = mean + k*(relative+mean-anchor) - 2.*k*frames[:,-1,21:33]
        return torch.where(context[:,6:7]>0,mean,base)


class PlantedAgent(Agent):
    def value(self,frames,task):
        return super().value(frames,task[:,:6])


def evaluate(plant,agent,cfg,label,planted,export=None):
    data,_=collect(plant,agent,CASES,MOTION_TICKS,HOLD_TICKS,WARMUP_TICKS,evaluation=True,planted_context=planted,
                   support_feedback=getattr(agent.actor,'support_feedback',False),
                   joint_anchor=getattr(agent.actor,'joint_anchor',False),
                   actor_probe_ticks=(-1,0,19,49,70,299,300,449) if export else ())
    _,rows=analyze(data,cfg['gamma'])
    for j,row in enumerate(rows):
        # Preserve the pilot ramp+hold endpoint and also audit the complete hold.
        row['final_error_m']=float(np.linalg.norm(data['state'][-1,j,:2]-data['target'][j]))
        row['full_lost_ticks']=int(np.any(data['loads'][:,j]<=1,axis=1).sum())
        row['full_max_foot_m']=float(np.linalg.norm(data['feet'][:,j]-data['anchor'][j],axis=-1).max())
    np.savez_compressed(label+'.npz',**data)
    Path(label+'.json').write_text(json.dumps(rows,indent=2))
    if export:
        model=torch.jit.load(str(export),map_location='cpu').eval()
        errors=[]
        for histories,tasks,expected in zip(data['probe_history'],data['probe_task'],data['probe_mean']):
            for h,t,y in zip(histories,tasks,expected):
                actual=model(torch.from_numpy(h[None]),torch.from_numpy(t[None]))[0].detach()
                torch.testing.assert_close(actual,torch.from_numpy(y),rtol=0.,atol=1e-6)
                errors.append(float((actual-torch.from_numpy(y)).abs().max()))
        Path('export-parity.json').write_text(json.dumps(dict(inputs=len(errors),max_error=max(errors),
                task_width=int(data['probe_task'].shape[-1])),indent=2))
    return rows


def report(baseline,rows,cfg):
    flags=[]
    for i in range(len(CASES)):
        indices=(i,i+len(CASES))
        checks=assess([baseline[j] for j in indices],[rows[j] for j in indices],cfg['acceptance'])
        checks['full_contact']=all(rows[j]['full_lost_ticks']==0 for j in indices)
        flags.append(all(checks.values()))
    return flags


def main():
    faulthandler.enable()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial-actor',type=Path,default=Path(__file__).with_name('actor-init.pt'))
    parser.add_argument('--blocks',type=int,default=4)
    parser.add_argument('--support-feedback',action='store_true')
    parser.add_argument('--joint-anchor',action='store_true')
    parser.add_argument('--initial-gains', type=float,nargs=3,
                        metavar=('TRACK','FOOT','JOINT'),
                        help='Start PPO from one measured feedback candidate')
    parser.add_argument('--verify-heading',type=float,help='Replay the saved candidate at this yaw')
    parser.add_argument('--checkpoint',type=Path,help='Candidate state for independent replay')
    parser.add_argument('--refine-forward',type=Path,
                        help='Freeze a planted checkpoint and fit the forward displacement scale')
    args=parser.parse_args()
    if args.checkpoint and args.verify_heading is None:
        parser.error('--checkpoint is for independent heading verification')
    if args.initial_gains and not args.joint_anchor:
        parser.error('--initial-gains requires --joint-anchor')
    if args.initial_gains and not all(0<=v<=hi for v,hi in zip(args.initial_gains,(3.,16.,5.))):
        parser.error('Initial gains exceed the actor bounds')
    if args.joint_anchor and not args.support_feedback:
        parser.error('--joint-anchor requires --support-feedback')
    if args.refine_forward and (not args.joint_anchor or args.checkpoint or args.initial_gains):
        parser.error('Forward refinement requires a joint-anchor actor and a single initializer')
    root=Path(__file__).parent
    cfg=json.loads((root/'go2_cts_pilot.json').read_text())
    torch.manual_seed(cfg['training_seed'])
    agent=PlantedAgent(cfg)
    agent.actor.load_state_dict(torch.load(args.initial_actor,map_location='cpu')['actor'])
    initial_actor=agent.actor
    agent.actor=PlantedActor(initial_actor,args.support_feedback,args.joint_anchor)
    parameters=[agent.actor.gain,agent.actor.displacement.weight,agent.actor.vertical,
                agent.actor.support_gain,agent.actor.stiffness,agent.log_std]
    if args.refine_forward:
        prior=torch.load(args.refine_forward,map_location='cpu',weights_only=False)
        agent.load_state_dict(prior['model'])
        agent.actor.requires_grad_(False)
        agent.actor.forward_scale=torch.nn.Parameter(torch.ones(1))
        with torch.no_grad():
            agent.log_std.fill_(np.log(.02))
        parameters=[agent.actor.forward_scale,agent.log_std]
        torch.set_rng_state(prior['rng'])
    opt=torch.optim.Adam([{'params':parameters,'lr':1.e-3},
                          {'params':agent.critic.parameters(),'lr':cfg['critic_lr']}])
    print('initialized planted optimizer',flush=True)
    plant=Plant(4,physics_seed=83 if args.verify_heading is not None else cfg['physics_seed'])
    if args.verify_heading is not None:
        plant.set_heading(args.verify_heading)
    candidate_actor=agent.actor
    agent.actor=initial_actor
    baseline=evaluate(plant,agent,cfg,'baseline',False)
    agent.actor=candidate_actor
    fits=[]
    gains = ((2.,1.),(2.,3.),(2.,6.),(2.,12.)) if args.support_feedback else ((0.,0.),(.5,0.),(1.,0.),(2.,0.))
    trials = ([(2.,support,k) for support in (1.,3.) for k in (1.,2.,3.,5.)] if args.joint_anchor else
              [(gain,support,0.) for gain,support in gains])
    if args.checkpoint:
        saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if 'actor.forward_scale' in saved['model']:
            agent.actor.forward_scale=torch.nn.Parameter(torch.ones(1))
        agent.load_state_dict(saved['model'])
        export=args.checkpoint.with_name('actor.pt')
        rows=evaluate(plant,agent,cfg,'verify',True,export if args.checkpoint.name=='accepted.pt' and export.exists() else None)
        print('verify',args.verify_heading,report(baseline,rows,cfg),flush=True)
        return
    if args.refine_forward:
        gain=float(agent.actor.gain.detach())
        support=float(agent.actor.support_gain.detach())
        k=float(agent.actor.stiffness.detach())
        candidates=[]
        for scale in (1.,.75,.5,.25,0.):
            agent.actor.forward_scale.data.fill_(scale)
            rows=evaluate(plant,agent,cfg,f'forward-scale-{scale:g}',True)
            checks=report(baseline,rows,cfg)
            forward_rows=[rows[i] for i in (0,len(CASES))]
            candidates.append((sum(checks),-max(r['endpoint_error_m'] for r in forward_rows),scale))
            if scale==.75:
                with np.load('forward-scale-1.npz') as prior,np.load('forward-scale-0.75.npz') as current:
                    forward=(prior['cases'][:,1]>0)&(prior['cases'][:,2]==0)
                    for key in ('state','feet','loads'):
                        np.testing.assert_array_equal(prior[key][:,~forward],current[key][:,~forward])
                    if np.array_equal(prior['state'][:,forward],current['state'][:,forward]):
                        raise RuntimeError('Forward feedforward scale did not change the physical response')
        chosen=max(candidates)[2]
        agent.actor.forward_scale.data.fill_(chosen)
        print('forward scale comparison',candidates,'selected',chosen,flush=True)
        trials=[(gain,support,k)]
    elif args.initial_gains:
        trials=[tuple(args.initial_gains)]
    for gain,support,k in trials:
        agent.actor.stiffness.data.fill_(k)
        agent.actor.gain.data.fill_(gain)
        agent.actor.support_gain.data.fill_(support)
        rows=evaluate(plant,agent,cfg,f'gain-{gain:g}-support-{support:g}-joint-{k:g}',True)
        flags=report(baseline,rows,cfg)
        fits.append((sum(flags),-max(r['endpoint_error_m']+r['foot_m'] for r in rows),gain,support,k,flags))
    _,_,gain,support,k,flags=max(fits,key=lambda item:item[:2])
    agent.actor.support_gain.data.fill_(support)
    agent.actor.stiffness.data.fill_(k)
    agent.actor.gain.data.fill_(gain)
    print('teacher initialization',fits,'selected',gain,flush=True)
    torch.save(dict(model=agent.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                    flags=flags,updates=0), 'initial.pt')
    if args.verify_heading is not None:
        return
    for block in range(1,args.blocks+1):
        stage=0 if args.refine_forward else next((i for i in (1,2,3,0) if not flags[i]),1)
        before=flags.copy()
        torch.save(dict(model=agent.state_dict(),optimizer=opt.state_dict()),'before.pt')
        for _ in range(4):
            data,records=collect(plant,agent,[CASES[stage]]*4,MOTION_TICKS,HOLD_TICKS,WARMUP_TICKS,evaluation=False,planted_context=True,support_feedback=args.support_feedback,joint_anchor=args.joint_anchor)
            rew,rows=analyze(data,cfg['gamma'])
            if any(r['fall'] for r in rows):
                np.savez_compressed('training-fall.npz',**data)
                raise RuntimeError('Fall during planted PPO')
            print(block,stage,optimize(agent,opt,records,rew,cfg),flush=True)
        rows=evaluate(plant,agent,cfg,f'block-{block}',True)
        flags=report(baseline,rows,cfg)
        state=dict(model=agent.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                   flags=flags,updates=4*block)
        torch.save(state,f'block-{block}.pt')
        print('block',block,'flags',flags,flush=True)
        if all(new or not old for old,new in zip(before,flags)):
            torch.save(state,'accepted.pt')
            if all(flags):
                width=44 if args.refine_forward else 43 if args.joint_anchor else 31 if args.support_feedback else 22
                torch.jit.trace(agent.actor.eval(),(torch.zeros(1,5,45),torch.zeros(1,width))).save('actor.pt')
                break
        else:
            state=torch.load('before.pt',map_location='cpu',weights_only=False)
            agent.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            flags=before


if __name__=='__main__':
    main()
