"""Single-decision PPO over gait parameters, evaluated by full contact/trajectory episodes."""
import argparse
import csv
import faulthandler
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch
from torch.distributions import Categorical

from go2_reward_audit import FORWARD_HEADING_RAD, FORWARD_SIDE_M_S, k
from go2_cts_actor import CTSActor
from go2_cts_ppo import Agent
from go2_cts_rollout import Plant,collect
from go2_cts_speed_specialist import ConditionalActor,restore
from go2_left_start_speed import summarize, travel_axis

# Orthogonal position feedback (1/s), knee flexion and hip excursion (rad), cadence (Hz).
LEVELS=((1.,2.5,5.),(.035,.07,.13),(0.,.025,.065),(1.25,1.6,2.))
SPEEDS=(.025,.05)


class GaitActor(torch.nn.Module):
    def __init__(self,base,routed,travel_mode=1):
        super().__init__()
        self.base=base
        self.routed=routed
        self.travel_mode=travel_mode

    def forward(self,history,context):
        task=context[:,:6]
        speed=context[:,10:11]
        inputs=torch.cat((task,speed),dim=1) if self.routed else task
        mean=(self.base(history,inputs,context[:,11:16]) if context.shape[1]==16
              else self.base(history,inputs))
        return apply_gait(mean, speed, context[:,6:10], self.travel_mode)


def apply_gait(mean, speed, gait, travel_mode=1):
    diagonal = mean.new_tensor([1., -1., -1., 1.])
    flex = (gait[:,0:1]*diagonal).clamp_min(0.)*gait[:,2:3]
    hip = -torch.sign(speed)*gait[:,1:2]*diagonal*gait[:,3:4]
    if travel_mode == 0:
        # Sagittal swing uses the thigh joint; the hip abduction angle stays at the CTS target.
        residual = torch.stack((torch.zeros_like(hip), .5*flex+hip, -flex), dim=2)
    else:
        residual = torch.stack((hip, .5*flex, -flex), dim=2)
    return mean+residual.flatten(1)/.25


def statistics(data,direction):
    rows=[]
    motion=int(data['motion'])
    for j,(mode,v,_) in enumerate(data['cases']):
        r=summarize(data['state'][:,j],data['feet'][:,j],data['loads'][:,j],direction=direction,mode=int(mode),motion=motion)
        target=abs(v)*(motion*20)
        distance=abs(r['total_mm']-target)/target
        pace=abs(r['late_mm_s']-abs(v)*1000)/(abs(v)*1000)
        path=r['cross_track_mm']/target
        counts=sorted([r[k] for k in ('FL','FR','RL','RR')])
        gait_credit=sum(min(n,2)/2 for n in counts[-2:])
        score=(gait_credit+2*int(r['alternating'])+2*np.exp(-3*distance)
               +np.exp(-2*pace)+2*np.exp(-5*path)+np.exp(-r['stop_mm']/42))
        if 'forward_aligned' in r:
            score *= (k(np.deg2rad(r['max_heading_error_deg']), FORWARD_HEADING_RAD)
                      * k(r['max_body_side_m_s'], FORWARD_SIDE_M_S))
        if not np.isfinite(score) or data['state'][:,j,2].min()<.15:
            score=-10.
        ok=bool(r['passed'] and distance<=.2 and (abs(v)!=.025 or pace<=.2) and path<=.2)
        rows.append(dict(speed=v,**r,qualified=ok,score=score))
    return rows


def update_parameters(logits, optimizer, contexts, action, old, scores):
    reward=torch.tensor(scores,dtype=torch.float32)
    centered=reward.clone()
    for i in torch.unique(contexts):
        values=reward[contexts==i]
        centered[contexts==i]=(values-values.mean())/values.std().clamp_min(.1)
    with torch.enable_grad():
        for _ in range(3):
            policy=Categorical(logits=logits[contexts])
            ratio=(policy.log_prob(action).sum(-1)-old).exp()
            loss=-torch.minimum(ratio*centered,ratio.clamp(.8,1.2)*centered).mean()-.005*policy.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def main():
    faulthandler.enable()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('--routed',type=Path)
    parser.add_argument('--generations',type=int,default=8)
    parser.add_argument('--idle-actor',type=Path,help='Original CTS at warmup, as in integrated replay')
    parser.add_argument('--warm-start',type=Path,help='Initialize logits for a new training condition')
    parser.add_argument('--resume',type=Path,help='Restore optimizer and RNG at the next generation')
    parser.add_argument('--fit-context',type=int,nargs='+',choices=range(4),help='Only update the chosen roll/speed contexts')
    parser.add_argument('--lead-gain',type=float,default=0.,help='Scale the calibrated crawl command by measured distance lead')
    parser.add_argument('--crawl-stop-gain',type=float,default=0.,help='Use longitudinal stop-position feedback at 25 mm/s only')
    parser.add_argument('--motion-ticks',nargs='+',type=int,default=[300],help='Cycle training durations; evaluate at six seconds')
    parser.add_argument('--phase-paced-crawl', action='store_true',
                        help='Credit sustained segment pace and allow limited corrective reverse input when ahead')
    args=parser.parse_args()
    if args.resume and args.warm_start:
        parser.error('Choose resume or warm-start')
    if min(args.motion_ticks)<=150 or args.lead_gain<0:
        parser.error('Motion must exceed the three-second landing window and lead gain must be nonnegative')
    if args.fit_context is not None and not (args.warm_start or args.resume):
        parser.error('A protected context experiment needs its original gait selection')
    cfg=json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    repeats=12
    logits=torch.nn.Parameter(torch.zeros(4,4,3))
    optimizer=torch.optim.Adam([logits],lr=.12) if args.generations or args.resume else None
    print('preparing gait physics',flush=True)
    plant=Plant(len(SPEEDS)*repeats)
    torch.manual_seed(cfg['training_seed']+13)
    agent=Agent(cfg)
    actor,ck=restore(args.base,cfg)
    direction=ck['direction']
    mode=ck.get('travel_mode',1)
    if args.crawl_stop_gain<0 or args.crawl_stop_gain and mode!=0:
        parser.error('Crawl stop-position feedback requires a longitudinal gait and nonnegative gain')
    if args.phase_paced_crawl and (mode!=0 or direction!=1 or set(args.fit_context or [])!={0,2} or not args.lead_gain):
        parser.error('Phase-paced training requires the two forward crawl contexts with lead feedback')
    targets=SPEEDS if mode==1 else (.025,.08)
    levels=LEVELS if mode==1 else (LEVELS[0],LEVELS[1],(-.06,0.,.06),LEVELS[3])
    actor.swing_rad=0.
    if args.routed:
        import copy
        route=torch.load(args.routed,map_location='cpu',weights_only=False)
        actor=ConditionalActor(actor,copy.deepcopy(actor),route['speed'])
        actor.load_state_dict({k[6:]:v for k,v in route['model'].items() if k.startswith('actor.')})
    agent.actor=GaitActor(actor,args.routed is not None,mode)
    idle = None
    if args.idle_actor:
        idle = CTSActor().eval()
        idle.load_state_dict(torch.load(args.idle_actor,map_location='cpu')['actor'])
    speeds=np.repeat(targets,repeats)
    cases=[(mode,direction*v,0.) for v in speeds]
    plant.reset()
    roll=plant.robot.get_dofs_position(dofs_idx_local=[plant.arm_roll]).cpu().numpy().ravel()
    contexts=torch.from_numpy(((roll<-.75).astype(int)*2+np.tile(speeds==targets[1],2)).astype('int64'))
    stop_gains=(0.,0.,np.tile((speeds==.025)*args.crawl_stop_gain,2)) if args.crawl_stop_gain else None
    assert all((contexts==i).sum()==repeats for i in range(4))
    identity = {name: sha256(file.read_bytes()).hexdigest() if file else None
                for name,file in [('base',args.base),('routed',args.routed),('idle',args.idle_actor)]}
    if args.fit_context is not None or args.lead_gain or args.motion_ticks!=[300]:
        identity.update(fit_context=args.fit_context,lead_gain=args.lead_gain,motion_ticks=args.motion_ticks)
    if args.crawl_stop_gain:
        identity['crawl_stop_gain']=args.crawl_stop_gain
    if args.phase_paced_crawl:
        identity['lead_scale_min']=-.5
        identity['phase_pace_weight']=3.
    if args.warm_start or args.resume:
        saved = torch.load(args.warm_start or args.resume,map_location='cpu',weights_only=False)
        if tuple(saved['levels']) != levels or saved.get('travel_mode',1)!=mode:
            raise ValueError('Gait parameter levels differ from the initializer')
        if saved.get('direction',direction)!=direction:
            raise ValueError('Gait checkpoint direction differs')
        if args.resume and 'identity' in saved and saved['identity']!=identity:
            raise ValueError('Resume requires the original base, route and idle policies')
        with torch.no_grad():
            logits.copy_(saved['logits'])
    rng=np.random.default_rng(731)
    best=None
    first=0
    if args.resume:
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        rng.bit_generator.state=saved['numpy_rng']
        first=saved['generation']+1
        if first>args.generations:
            raise ValueError('Requested final generation precedes the checkpoint')
    for generation in range(first,args.generations+1):
        testing=generation==args.generations
        distribution=Categorical(logits=logits[contexts])
        action=logits[contexts].argmax(-1) if testing else distribution.sample()
        train_mask=(torch.ones_like(contexts,dtype=torch.bool) if args.fit_context is None
                    else torch.isin(contexts,torch.tensor(args.fit_context)))
        action[~train_mask]=logits[contexts[~train_mask]].argmax(-1)
        old=distribution.log_prob(action).sum(-1).detach()
        params=np.stack([np.take(level,action[:,k].numpy()) for k,level in enumerate(levels)],axis=-1)
        headings=np.tile(np.resize([0.,.05,-.05] if testing else [0.,.02,-.04,.08,-.08,.04],repeats),4)
        if not testing:
            headings=np.concatenate([rng.permutation(group) for group in headings.reshape(4,repeats)])
        plant.set_heading(headings)
        motion=300 if testing else args.motion_ticks[generation%len(args.motion_ticks)]
        data,_=collect(plant,agent,cases,motion,150,100,evaluation=True,lateral_feedback=direction,
                       cross_track_gain=params[:,0],gait_parameters=params[:,1:],idle_actor=idle,travel_mode=mode,
                       along_lead_gains=args.lead_gain or None,straight_gains=stop_gains,
                       lead_scale_min=-.5 if args.phase_paced_crawl else 0.)
        rows=statistics(data,direction)
        for j,r in enumerate(rows):
            if args.phase_paced_crawl and train_mask[j]:
                # Include the last fractional second when fitting variable-duration commands.
                edges=np.unique(np.r_[np.arange(0,motion,50),motion])
                state=data['state'][edges,j]
                w,x,y,z=state[0,3:7]
                yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                pace=np.diff(state[:,:2],axis=0)@travel_axis(yaw,mode,direction)/(.02*np.diff(edges))
                credit=np.exp(-2*np.abs(pace/.025-1)).dot(np.diff(edges))/motion
                if r['score']>=0:
                    r['score']+=3*credit
            r.update(context=int(contexts[j]),yaw=headings[j],gain=params[j,0],knee=params[j,1],
                     hip=params[j,2],frequency=params[j,3])
        label=f'gen-{generation}'
        with Path(label+'.csv').open('x',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        quality=(sum(r['qualified'] for r in rows),float(np.mean([r['score'] for r in rows])))
        if best is None or quality>best or testing:
            np.savez_compressed(label+'.npz',**data,params=params,headings=headings)
            best=quality if best is None else max(best,quality)
        print(label,'deterministic' if testing else 'sampled',quality,flush=True)
        if testing:
            break
        scores=[r['score'] for idx,r in enumerate(rows) if train_mask[idx]]
        update_parameters(logits,optimizer,contexts[train_mask],action[train_mask],old[train_mask],scores)
        torch.save(dict(logits=logits.detach(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),
                        numpy_rng=rng.bit_generator.state,generation=generation,levels=levels,travel_mode=mode,direction=direction,identity=identity),label+'.pt')


if __name__=='__main__':
    main()
