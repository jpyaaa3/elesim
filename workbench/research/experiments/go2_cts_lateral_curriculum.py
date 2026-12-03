"""Evaluate every trained lateral speed after each PPO block; retain passing checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_ppo import Agent, optimize
from go2_cts_rollout import Plant, collect
from go2_cts_pilot_scores import analyze
from go2_left_start_speed import landing_returns, summarize

SPEEDS = (.20,.16,.12,.08,.05,.025)


class SpeedCalibration(torch.nn.Module):
    """Learn the lateral command presented to the CTS prior. External targets stay physical."""
    def __init__(self, actor, direction, offset, feedback_gain=0.,mode=1):
        super().__init__()
        self.actor = actor
        self.direction = direction
        self.mode = mode
        self.feedback_gain = feedback_gain
        self.swing_rad = 0.
        self.posture_clock = False
        self.offset = torch.nn.Parameter(torch.tensor(float(offset)))

    def forward(self, history, task, command_scale=None):
        # CTS observations encode m/s with a factor of two in every history frame.
        command = history[:, :, 6+self.mode]
        active = (command * self.direction > 0) & (task[:, self.mode:self.mode+1] == 1)
        frames = history.clone()
        correction = self.offset.clamp(0, .2)
        if self.feedback_gain:
            # Smaller requested speeds cross the CTS gait threshold later.
            correction = correction + .03 * (1 - command.abs() / .16).clamp(0, 1)
            correction = (correction + self.direction * self.feedback_gain * task[:,5:6]).clamp(-.015,.2)
        frames[:, :, 6+self.mode] = command + active * (2 * self.direction * correction)
        if command_scale is not None:
            frames[:,:,6+self.mode] = frames[:,:,6+self.mode]*command_scale
        if not self.swing_rad:
            return self.actor(frames, task)
        slow = (command[:,-1:] * self.direction > 0) & (command[:,-1:].abs() <= .052) & (task[:,self.mode:self.mode+1] == 1)
        # Only lateral task slot 4 carries the step clock. Preserve trim offsets.
        phase = task[:,4:5] * slow
        base_task = task.clone()
        base_task[:,4:5] = torch.where(slow,torch.zeros_like(phase),task[:,4:5])
        mean = self.actor(frames,base_task)
        diagonal = torch.cat((phase,-phase,-phase,phase),dim=1).clamp_min(0.)
        flexion = diagonal * (self.swing_rad / .25)
        residual = torch.stack((torch.zeros_like(flexion), .5*flexion, -flexion),dim=2)
        return mean + residual.flatten(1)


def evaluate(plant,agent,cfg,direction,label,*,distance_gate=False):
    groups = []
    headings = cfg.get('validation_headings',[cfg.get('heading_offset',0.)])
    for i,heading in enumerate(headings):
        plant.set_heading(heading)
        name = label if i == 0 else f'{label}-heading-{heading:+.3f}'
        groups.append(evaluate_heading(plant,agent,cfg,direction,name,distance_gate=distance_gate))
    return [all(items) for items in zip(*groups)]


def evaluate_heading(plant,agent,cfg,direction,label,*,distance_gate=False):
    mode = cfg.get('travel_mode',1)
    cases=[(mode,direction*v,0.) for v in SPEEDS]
    data,_=collect(plant,agent,cases,300,150,cfg['warmup_ticks'],evaluation=True,
                   lateral_feedback=(agent.actor.direction if getattr(agent.actor,'feedback_gain',0) else 0),
                   step_clock=agent.actor.direction if getattr(agent.actor,'swing_rad',0.) else 0,
                   posture_clock=getattr(agent.actor,'posture_clock',False),travel_mode=mode,
                   cross_track_gain=cfg.get('cross_track_gain',0.))
    rows=[]
    for lane,(_,speed,_) in enumerate(data['cases']):
        result=summarize(data['state'][:,lane],data['feet'][:,lane],data['loads'][:,lane],direction=direction,mode=mode)
        magnitude = abs(speed)
        distance_ok = abs(result['total_mm'] - 6000*magnitude) <= 1200*magnitude
        late_speed_ok = abs(result['late_mm_s'] - 1000*magnitude) <= 200*magnitude
        rows.append(dict(pose='home' if lane<len(cases) else 'capture',speed=magnitude,
                         distance_ok=bool(distance_ok),late_speed_ok=bool(late_speed_ok),**result))
    np.savez_compressed(f'{label}.npz',**data)
    with Path(f'{label}.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    flags = []
    for v in SPEEDS:
        pair = [r for r in rows if r['speed'] == v]
        assert len(pair) == 2
        # Predeclared 20% tracking tolerance for the calibrated-speed experiment.
        flags.append(all(r['passed'] and (not distance_gate or
                         (r['distance_ok'] and (v != .025 or r['late_speed_ok']))) for r in pair))
    return flags


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direction',type=int,choices=(-1,1),default=1)
    parser.add_argument('--candidate',type=Path,help='Resume a checkpoint; default starts from the original CTS')
    parser.add_argument('--blocks',type=int,default=4)
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--feedback-gain',type=float,default=0.,
                        help='Lateral tracking error gain (1/s) using simulated displacement')
    parser.add_argument('--reward-landings',action='store_true')
    parser.add_argument('--verify-seed',type=int,help='Evaluate the frozen checkpoint using this physics seed')
    parser.add_argument('--fit-step-clock',action='store_true',help='Compare diagonal knee flexion amplitudes at 25 mm/s')
    parser.add_argument('--posture-clock',action='store_true',help='Scale slow swing phase using measured arm roll')
    parser.add_argument('--clock-amplitudes',type=float,nargs='+',default=[0.,.035,.07,.11,.16,.22])
    parser.add_argument('--heading-offset',type=float,default=0.,help='Initial held-out yaw in radians')
    parser.add_argument('--travel-mode',type=int,choices=(0,1),default=1,help='0 longitudinal, 1 lateral')
    parser.add_argument('--vary-heading',action='store_true',
                        help='Train across starting headings and require paired evaluation at 0 and +/-0.04 rad')
    parser.add_argument('--cross-track-gains',nargs='+',type=float,help='Compare physical path feedback gains (1/s)')
    args=parser.parse_args()
    if args.verify_seed is not None and args.vary_heading:
        parser.error('Specify a single held-out heading for verification')
    if args.heading_offset and args.verify_seed is None:
        parser.error('Heading perturbation requires --verify-seed')
    if any(a < 0 or a > .22 for a in args.clock_amplitudes):
        parser.error('Expected flexion in [0, .22] rad')
    if args.feedback_gain and not args.calibrate:
        parser.error('--feedback-gain requires --calibrate')
    root=Path(__file__).parent
    cfg=json.loads((root/'go2_cts_pilot.json').read_text())
    cfg['travel_mode'] = args.travel_mode
    cfg['heading_offset'] = args.heading_offset
    if args.vary_heading:
        cfg['validation_headings'] = [0.,-.04,.04]
    plant=Plant(len(SPEEDS),physics_seed=cfg['physics_seed'] if args.verify_seed is None else args.verify_seed,
                heading_offset=args.heading_offset)
    torch.manual_seed(cfg['training_seed'])
    agent=Agent(cfg)
    agent.actor.load_state_dict(torch.load(root/'actor-init.pt',map_location='cpu')['actor'])
    original={k:v.clone() for k,v in agent.state_dict().items()}
    base=evaluate(plant,agent,cfg,args.direction,'original')
    ck=torch.load(args.candidate,map_location='cpu',weights_only=False) if args.candidate else {}
    resumed_calibration = ck.get('calibrated', False)
    cfg['cross_track_gain'] = ck.get('cross_track_gain',0.)
    if resumed_calibration:
        if ck.get('travel_mode',1) != args.travel_mode or not args.calibrate or ck['direction'] != args.direction or ck.get('feedback_gain',0.) != args.feedback_gain:
            raise ValueError('Resume calibrated checkpoint with the same direction and --calibrate')
        agent.actor = SpeedCalibration(agent.actor,args.direction,0.,args.feedback_gain,args.travel_mode)
        agent.actor.swing_rad = ck.get('swing_rad',0.)
        agent.actor.posture_clock = ck.get('posture_clock',False)
    if ck:
        agent.load_state_dict(ck['model'])
    if args.verify_seed is not None:
        results = {str(d):evaluate(plant,agent,cfg,d,f'verify-{d}',distance_gate=True)
                   for d in (1,-1)}
        Path('verification.json').write_text(json.dumps(dict(seed=args.verify_seed,heading_offset=args.heading_offset,results=results),indent=2))
        return
    opt=torch.optim.Adam([{'params':list(agent.actor.parameters())+[agent.log_std],'lr':cfg['actor_lr']},
                          {'params':agent.critic.parameters(),'lr':cfg['critic_lr']}])
    candidate=evaluate(plant,agent,cfg,args.direction,'candidate') if ck else base
    if resumed_calibration:
        flags=candidate
    elif ck and candidate[0]:
        flags=candidate
        opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['rng'])
    else:
        flags=base
        agent.load_state_dict(original)
    if args.calibrate:
        # Keep the same base model and sweep only the initial command correction.
        if not resumed_calibration:
            agent.actor = SpeedCalibration(agent.actor,args.direction,0.,args.feedback_gain,args.travel_mode)
        def assess(label):
            return evaluate(plant,agent,cfg,args.direction,label,distance_gate=True)
        fits = []
        offsets = (agent.actor.offset.item(),) if resumed_calibration else (.06,.08,.10,.12)
        for offset in offsets:
            agent.actor.offset.data.fill_(offset)
            result = assess(f'offset-{round(offset*1000)}')
            prefix = next((i for i,v in enumerate(result) if not v),len(result))
            fits.append((prefix,sum(result),offset,result))
        _,_,offset,flags = max(fits,key=lambda x:x[:2])
        agent.actor.offset.data.fill_(offset)
        opt = torch.optim.Adam([{'params':list(agent.actor.actor.parameters())+[agent.log_std], 'lr':cfg['actor_lr']},
                                {'params':[agent.actor.offset], 'lr':.0001},
                                {'params':agent.critic.parameters(), 'lr':cfg['critic_lr']}])
        if resumed_calibration:
            opt.load_state_dict(ck['optimizer'])
            torch.set_rng_state(ck['rng'])
        print('calibration',fits,'selected',offset,flush=True)
    if args.fit_step_clock:
        if not args.calibrate:
            raise ValueError('Step clock requires a calibrated lateral policy')
        fits = []
        agent.actor.posture_clock = args.posture_clock or agent.actor.posture_clock
        for amplitude in args.clock_amplitudes:
            agent.actor.swing_rad = amplitude
            label = f'swing-{round(amplitude*1000)}'
            result = assess(label)
            with Path(label+'.csv').open() as source:
                slow = [r for r in csv.DictReader(source) if float(r['speed']) == .025]
            individual = sum(all(r[k]=='True' for k in ('passed','distance_ok','late_speed_ok')) for r in slow)
            error = max(abs(float(r['total_mm'])-150) for r in slow)
            prefix = next((i for i,passed in enumerate(result) if not passed),len(result))
            fits.append((prefix,sum(result),individual,-error,amplitude,result))
        _,_,_,_,agent.actor.swing_rad,flags = max(fits,key=lambda item:item[:4])
        print('step clock',fits,'selected',agent.actor.swing_rad,flush=True)
    if args.cross_track_gains:
        if args.vary_heading or not args.calibrate:
            raise ValueError('Compare cross-track gains in calibrated fixed-heading episodes')
        fits = []
        for gain in args.cross_track_gains:
            cfg['cross_track_gain'] = gain
            label = f'cross-{gain:g}'
            result = assess(label)
            with Path(label+'.csv').open() as source:
                rows = list(csv.DictReader(source))
            qualified = sum(float(r['cross_track_mm']) <= 1200*float(r['speed']) for r in rows)
            slow = [r for r in rows if float(r['speed']) == .025]
            worst = max(float(r['cross_track_mm']) for r in slow)
            fits.append((sum(result),qualified,-worst,gain,result))
        _,_,_,cfg['cross_track_gain'],flags = max(fits,key=lambda item:item[:3])
        print('cross track',fits,flush=True)
    print('initial',base,candidate,'selected',flags,flush=True)
    def checkpoint(stage,block):
        return dict(model=agent.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                    stage=stage,flags=flags,cross_track_gain=cfg.get('cross_track_gain',0.),vary_heading=args.vary_heading,travel_mode=args.travel_mode,direction=args.direction,calibrated=args.calibrate,
                    feedback_gain=args.feedback_gain,swing_rad=getattr(agent.actor,'swing_rad',0.),
                    posture_clock=getattr(agent.actor,'posture_clock',False),reward_landings=args.reward_landings,block=block)

    accepted = Path('accepted.pt')
    torch.save(checkpoint(None,0),accepted)
    for block in range(1,args.blocks+1):
        if all(flags):
            break
        previously_passed = flags.copy()
        stage=flags.index(False)
        speed=SPEEDS[stage]*args.direction
        for step in range(4):
            if args.vary_heading:
                # Same distribution for both arm poses, disjoint from held-out +0.05.
                angles = np.array([-.08,-.04,-.02,.02,.04,.08])
                plant.set_heading(np.tile(np.roll(angles,step+block),2))
            data,records=collect(plant,agent,[(args.travel_mode,speed,0.)]*len(SPEEDS),300,150,100,evaluation=False,
                                 lateral_feedback=args.direction if args.feedback_gain else 0,
                                 step_clock=args.direction if getattr(agent.actor,'swing_rad',0.) else 0,
                                 posture_clock=getattr(agent.actor,'posture_clock',False),travel_mode=args.travel_mode,
                                 cross_track_gain=cfg.get('cross_track_gain',0.))
            rew,metrics=analyze(data,cfg['gamma'])
            if args.reward_landings:
                rew += landing_returns(data,cfg['gamma'])
            if any(r['fall'] for r in metrics):
                raise RuntimeError('Fall during sampled training')
            print(block,step,speed,optimize(agent,opt,records,rew,cfg),flush=True)
        label=f'block-{block}'
        flags=evaluate(plant,agent,cfg,args.direction,label,distance_gate=args.calibrate)
        state = checkpoint(stage,block)
        torch.save(state,label+'.pt')
        if all(new or not old for old,new in zip(previously_passed,flags)):
            torch.save(state,accepted)
        else:
            print('regressed',stage,flags,'restore prior block',flush=True)
            state = torch.load(accepted,map_location='cpu',weights_only=False)
            agent.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            flags = state['flags']
            # Resume from fresh samples even if the last attempted update was rejected.
            state['rng'] = torch.get_rng_state()
            torch.save(state,accepted)
        print(label,flags,flush=True)

    saved = torch.load(accepted,map_location='cpu',weights_only=False)
    agent.load_state_dict(saved['model'])
    with torch.no_grad():
        agent.eval()
        example = (torch.zeros(1,5,45), torch.zeros(1,6))
        exported = torch.jit.trace(agent.actor, example)
        exported.save('accepted-actor.pt')
        loaded = torch.jit.load('accepted-actor.pt')
        for sign in (-1,1):
            for v in SPEEDS:
                frames = torch.randn(1,5,45)
                frames[:,:,6+args.travel_mode] = sign * 2 * v
                task = torch.zeros(1,6)
                task[0,args.travel_mode] = 1.
                task[0,5] = .015
                torch.testing.assert_close(loaded(frames,task),agent.actor(frames,task),rtol=0,atol=0)
    opposite = evaluate(plant,agent,cfg,-args.direction,'opposite',distance_gate=True)
    print('opposite direction gait and distance',opposite,flush=True)


if __name__=='__main__':
    main()
