"""Home forward gait with one mirrored half-table, speed feedback and a signed stop."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

import go2_flat_ab as ab
from go2_cts_half_stride_ppo import PERIOD, REF, features, feasible, tables, mirror
from go2_cts_forward_rhythm import support_at_stop
from go2_knee_entry import build_knee_trial
from go2_path28_wrench import PlanarTracking
from go2_path28_gate import walking_metrics
from go2_loop_gait_metrics import cycle_yaw
from go2_stop28 import (EVIDENCE, SHEAR_CAPS, SUPPORTED_DEFAULT, Samples, SupportedStop,
                        foot_offsets, leg_angles, save_trace, score)


class FinalGoals:
    """Operate on the exact motor-order PD goal shared by both physics substeps."""
    cruise=2*PERIOD
    half=PERIOD//2

    def __init__(self,onsets,half_tables=None):
        self.onsets=onsets
        self.targets=None if half_tables is None else np.concatenate((half_tables,mirror(half_tables)),axis=1)
        self.entry_anchor=None
        self.entry_duration=None
        self.final_entry_offsets=None
        self.entry_reach=None
        self.entry_enabled=np.ones(len(onsets),bool)
        self.tracker=None
        self.entry_placement=None
        self.base_log=[]
        self.mirror_error=np.zeros(len(onsets))
        self.log=[]
        self.checked=np.zeros(len(onsets),int)

    def __call__(self,goal):
        tick=len(self.log)
        if self.targets is not None:
            if self.entry_anchor is not None and tick<self.cruise-self.half:
                # Engage each diagonal from its supported idle posture at its
                # own rate, then join the exact periodic command in phase.
                u=np.clip((tick+1)/self.entry_duration,0.,1.)
                blend=u*u*(3.-2.*u)
                target=self.targets[:,tick%PERIOD]
                entry=self.entry_enabled
                joint=self.entry_anchor+blend*(target-self.entry_anchor)
                if self.entry_reach is not None:
                    reach=self.entry_reach[:,tick//self.half]
                    extra=None
                    if self.final_entry_offsets is not None and tick>=2*self.half:
                        phase=(tick%self.half)/(self.half-1)
                        early,late=self.final_entry_offsets.transpose(1,0,2,3)
                        extra=(early*(1-phase)+late*phase)*np.sin(np.pi*phase)**2
                    moved=np.any(reach!=0,axis=1)
                    if extra is not None:
                        moved|=np.any(extra!=0,axis=(1,2))
                    if moved.any():
                        # One smooth fore/aft placement pulse per half-stride,
                        # zero at either end. Legs are FL, FR, RL, RR.
                        feet=foot_offsets(joint[moved].reshape(-1,4,3))
                        pulse=np.sin(np.pi*(tick%self.half)/(self.half-1))**2
                        feet[:,:,0]+=reach[moved]*pulse
                        if extra is not None:
                            feet+=extra[moved]
                        joint[moved]=np.clip(leg_angles(feet).reshape(-1,12),*self.entry_limits)
                goal[entry]=joint[entry][:,ab.JOINT_ORDER]
            active=(tick>=self.cruise-self.half)&(tick<self.onsets)
            goal[active]=self.targets[active,tick%PERIOD][:,ab.JOINT_ORDER]
            if tick>=self.cruise and active.any():
                history=self.base_log if self.tracker is not None else self.log
                previous=history[tick-self.half][active][:,ab.LEG_ORDER]
                expected=mirror(previous)[:,ab.JOINT_ORDER]
                if not np.isfinite(goal[active]).all() or not np.array_equal(goal[active],expected):
                    raise AssertionError(f'Gait table target differs from its mirrored predecessor at tick {tick}')
                self.checked+=active
        if self.tracker is not None:
            import torch
            self.base_log.append(goal.copy())
            tracking=(tick<self.onsets)&self.tracker.active
            if tracking.any():
                trial=self.tracker.trial
                quat=trial.plant.robot.get_quat().cpu().numpy()
                command=torch.from_numpy(((goal[:,ab.LEG_ORDER]-REF)/.25).astype('f'))
                corrected=self.tracker(tick,quat,trial.h,command)
                if tick:
                    corrected_goal=(REF+.25*corrected.numpy()[tracking])[:,ab.JOINT_ORDER]
                    if not np.isfinite(corrected_goal).all():
                        raise ValueError(f'Nonfinite #28 motor target at tick {tick}')
                    goal[tracking]=corrected_goal
            if self.entry_placement is not None and tracking.any():
                self.entry_placement.apply(tick,goal,quat)
            if getattr(self,"motor_feedforward",None) is None and tick>=self.cruise and active.any():
                previous=self.log[tick-self.half][active][:,ab.LEG_ORDER]
                error=abs(goal[active]-mirror(previous)[:,ab.JOINT_ORDER]).max(1)
                self.mirror_error[active]=np.maximum(self.mirror_error[active],error)
        if getattr(self,'motor_feedforward',None) is not None:
            # The motor interface has separate position and feedforward torque
            # channels. Preserve the support controller's bounded effort without
            # writing it into the periodic joint position reference.
            base=self.base_log[-1]
            self.motor_feedforward.set_target(tick,goal-base,tracking)
            goal[tracking]=base[tracking]
            if tick>=self.cruise and active.any():
                expected=mirror(self.log[tick-self.half][active][:,ab.LEG_ORDER])[:,ab.JOINT_ORDER]
                np.testing.assert_array_equal(goal[active],expected)
        self.log.append(goal.copy())
        return goal


class TaperedStopGoals(FinalGoals):
    """Remove the cyclic foot excursion in the same body frame as the cruise table."""

    def __init__(self,onsets,half_tables,stop,reach=.10):
        super().__init__(onsets,half_tables)
        self.stop=stop
        self.feet=foot_offsets(self.targets.reshape(len(onsets),PERIOD,4,3))
        self.stand=np.tile(foot_offsets(REF.reshape(4,3)),(len(onsets),1,1))
        # Place the catching feet ahead of the moving body; front legs carry
        # the nose-down braking moment on the loaded Home assembly.
        self.stand[:,:,0]+=np.broadcast_to(reach,(len(onsets),))[:,None]
        self.stand[:,:2,2]-=.025
        self.stand[:,:,2]-=.020

    def __call__(self,goal):
        tick=len(self.log)
        age=tick-self.onsets
        braking=age>=0
        if braking.any():
            # 0.12 s coast and a 0.72 s symmetric taper integrate to 0.48*v.
            u=np.clip((age[braking]-6)/36,0.,1.)[:,None,None]
            blend=u*u*(3.-2.*u)
            feet=self.feet[braking,tick%PERIOD]
            q=leg_angles(feet+blend*(self.stand[braking]-feet)).reshape(-1,12)
            goal[braking]=np.clip(q,self.stop.lo,self.stop.hi)[:,ab.JOINT_ORDER]
            # The fixed stance takes control at the end of the taper. The
            # independent scorer still requires a measured one-second hold.
            self.stop.handoff[braking]=np.where(age[braking]>=42,42,-1)
        return super().__call__(goal)


class CTSStopGoals(FinalGoals):
    """Hand off to the closed-loop CTS actor with its observed command history."""
    def __init__(self,onsets,half_tables,stop,actor_path):
        super().__init__(onsets,half_tables)
        import torch
        from go2_cts_actor import CTSActor, CTSHistory
        with torch.device('cpu'):
            self.actor=CTSActor.from_export(actor_path).eval()
        self.history=CTSHistory(len(onsets))
        self.task=torch.zeros(len(onsets),6,device='cpu')
        self.stop=stop
        self.held=np.zeros(len(onsets),bool)
        self.anchor=np.zeros((len(onsets),12))
        self.capture=np.full(len(onsets),-1)

    def gains_at(self,tick,kp,kd):
        blend=np.clip((tick-self.onsets+1)/6,0.,1.)[:,None]
        return np.where(self.held[:,None],50.,kp+(20.-kp)*blend),np.where(self.held[:,None],1.,kd+(.5-kd)*blend)

    def __call__(self,goal):
        import torch
        tick=len(self.log)
        age=tick-self.onsets
        if age.max()>=-5:
            plant=self.stop.trial.plant
            _,_,rotation,velocity,omega=plant.state()
            q,dq=plant.joints()
            speed=.8*np.clip(1.-np.maximum(age,0)/38.,0.,1.)
            cmd=np.zeros_like(velocity)
            cmd[:,0]=speed
            sensors=np.column_stack((omega*.25,rotation.apply([0,0,-1]),cmd*[2,2,.25],
                                     (q-ab.REF)[:,ab.LEG_ORDER],dq[:,ab.LEG_ORDER]*.05))
            if self.log:
                previous=((self.log[-1]-ab.REF)/.25)[:,ab.LEG_ORDER]
                self.history.applied(torch.from_numpy(previous.astype('f')))
            frames=self.history.append(torch.from_numpy(sensors.astype('f')))
            braking=age>=0
            if braking.any():
                with torch.no_grad():
                    target=ab.REF+.25*self.actor(frames,self.task).numpy()[:,ab.JOINT_ORDER]
                blend=np.clip((age[braking]+1)/6,0.,1.)[:,None]
                cruise=self.targets[braking,tick%PERIOD][:,ab.JOINT_ORDER]
                goal[braking]=cruise+blend*(np.clip(target[braking],self.stop.lo[ab.JOINT_ORDER],
                                                     self.stop.hi[ab.JOINT_ORDER])-cruise)
                if getattr(self,'settling',None) is not None:
                    begin,reach,brake_time=self.settling.T
                    settle=(age>=begin)&~self.held
                    if settle.any():
                        idx=np.flatnonzero(settle)
                        load=self.stop.samples.loads[-1][idx]
                        feet=foot_offsets(goal[idx][:,ab.LEG_ORDER].reshape(-1,4,3))
                        blend=np.clip((age[idx]-begin[idx]+1)/5.,0,1)
                        # Press the lightly loaded foot down. Push the loaded
                        # feet in the direction of residual slip to brake the torso.
                        weak=np.clip(1-load/16.,0,1)
                        feet[:,:,2]-=(blend*reach[idx])[:,None]*weak
                        offset=np.clip(velocity[idx,:2]*brake_time[idx,None],-.02,.02)
                        feet[:,:,:2]+=offset[:,None,:]*blend[:,None,None]*np.clip(load/25.,0,1)[:,:,None]
                        angles=np.clip(leg_angles(feet).reshape(-1,12),self.stop.lo,self.stop.hi)
                        goal[idx]=angles[:,ab.JOINT_ORDER]
                # Capture the loaded equilibrium after the last touchdown.
                # gains_at already ran for this tick; change stiffness next tick.
                goal[self.held]=self.anchor[self.held]
                ready=(age>=38)&~self.held&(np.linalg.norm(velocity[:,:2],axis=1)<.03)
                ready&=(self.stop.samples.loads[-1]>1.).all(1)
                self.anchor[ready]=q[ready]+(20.*(goal[ready]-q[ready])+.5*dq[ready])/50.
                self.capture[ready]=age[ready]
                self.held|=ready
                self.stop.handoff[braking]=self.capture[braking]
        return super().__call__(goal)


class ForwardStop(SupportedStop):
    travel_sign=1.

    def update(self,tick,heading,pos,command,vref,ref,rate,initial,memory,ki,stiffness):
        command,vref,ref,rate,force=super().update(tick,heading,pos,command,vref,ref,rate,initial,memory,ki,stiffness)
        if tick:
            axis=np.column_stack((np.cos(heading),np.sin(heading)))
            velocity=(self.samples.body[-1][:,7:9]*axis).sum(1)
            if not hasattr(self,'speed_trim'):
                self.speed_trim=np.zeros_like(velocity)
            cruising=tick<self.onsets
            if tick>=PERIOD:
                self.speed_trim=np.clip(self.speed_trim+.02*55*(.8-velocity)*cruising,-self.trim_limit,self.trim_limit)
            force+=(self.speed_trim+self.drive*min(tick/PERIOD,1))*cruising
        return command,vref,ref,rate,force


def coefficients(cfg,params):
    # Reverse the sagittal excursion of the measured rearward template about
    # each leg's cycle mean, or build a forward stance/swing arc directly.
    template=foot_offsets(tables(np.array(cfg['coeff'])[None])[0].reshape(-1,4,3))
    phase=np.arange(PERIOD)/PERIOD
    values=[]
    for kind,scale,shift,height,offset in params:
        feet=template.copy()
        if kind=='reverse':
            mean=feet[:,:,0].mean(0)
            feet[:,:,0]=mean-scale*(feet[:,:,0]-mean)+shift
            feet[:,:,2]+=height
        else:
            for leg in range(4):
                t=(phase+(.5 if leg in (1,2) else 0))%1
                u=np.clip((t-.55)/.45,0,1)
                excursion=np.where(t<.55,.5-t/.55,-.5+u-np.sin(2*np.pi*u)/(2*np.pi))
                feet[:,leg,0]=(.1934 if leg<2 else -.1934)+shift+.8*.48*.55*scale*excursion
                feet[:,leg,1]=(.14 if leg%2==0 else -.14)
                feet[:,leg,2]=-.33+height+.075*np.sin(np.pi*u)**2
        q=leg_angles(np.roll(feet,int(offset),axis=0))[:,[0,2]].reshape(PERIOD,6)
        values.append(np.linalg.lstsq(features(phase),q,rcond=None)[0])
    return feasible(np.array(values))


def diagonal_load_fraction(loads):
    """Fraction of measured normal load that can be paired on opposite corners."""
    paired=np.minimum(loads[...,0],loads[...,3])+np.minimum(loads[...,1],loads[...,2])
    return 2*paired/np.maximum(loads.sum(-1),1.)


def load_wave(loads):
    # Normalization per foot preserves loading order despite fore/hind weight differences.
    return loads/np.maximum(loads.mean(axis=1,keepdims=True),1.)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--screen',action='store_true')
    group.add_argument('--policy',type=Path,default=EVIDENCE/'curated/planning/go2_home_forward_80.json')
    group.add_argument('--candidates',type=Path,help='Evaluate a batch of complete forward controller candidates')
    cli.add_argument('--entry-placement-model',type=Path)
    cli.add_argument('--entry-excitation-mm',type=float,default=0.)
    cli.add_argument('--entry-excitation-seed',type=int,default=28)
    cli.add_argument('--window-phase',type=int,choices=range(12,24))
    cli.add_argument('--window-model',type=Path)
    cli.add_argument('--stride-identification',action='store_true')
    cli.add_argument('--stride-regulator',type=Path)
    cli.add_argument('--entry-wave',type=Path)
    cli.add_argument('--entry-residual',type=Path)
    cli.add_argument('--entry-lateral-ratio',type=float,default=0.)
    cli.add_argument('--entry-feedback-gain',type=float,default=1.)
    cli.add_argument('--refine',type=Path,help='Screen forward templates and loaded front-leg offsets from this coefficient file')
    brake=cli.add_mutually_exclusive_group()
    brake.add_argument('--cts-stop',type=Path,help='CTS actor for a closed-loop stop after strict cruise')
    brake.add_argument('--taper-stop',action='store_true',help='Brake from the fixed final foot trajectory into a four-foot stance')
    cli.add_argument('--record-final-goals',action='store_true')
    cli.add_argument('--teacher-trace',type=Path,help='Score normalized four-foot loads against a #28 recording')
    group.add_argument('--backward-reference',action='store_true')
    cli.add_argument('--cycles',type=int,default=6)
    cli.add_argument('--two-catch',action='store_true')
    cli.add_argument('--compact-replay',action='store_true',help='Keep full metrics for every start and meshes for two selected starts')
    cli.add_argument('--record-brake-reference',action='store_true')
    cli.add_argument('--brake-reference',type=Path)
    cli.add_argument('--identify-brake-response',action='store_true')
    cli.add_argument('--brake-response-ticks',type=int,choices=(1,2,4),default=4)
    cli.add_argument('--brake-response',type=Path)
    cli.add_argument('--brake-parent-response',type=Path)
    cli.add_argument('--fit-brake-impulse',action='store_true')
    cli.add_argument('--fit-front-brake',action='store_true')
    cli.add_argument('--fit-brake-bank',action='store_true')
    cli.add_argument('--fit-transfer-rule',action='store_true')
    cli.add_argument('--fit-short-front',action='store_true')
    cli.add_argument('--fit-short-torques',action='store_true')
    cli.add_argument('--fit-slip-servo',action='store_true')
    cli.add_argument('--brake-transfer-rule',type=Path)
    cli.add_argument('--brake-curve',type=Path)
    cli.add_argument('--brake-adapter',type=Path)
    cli.add_argument('--brake-reference-map',type=Path)
    cli.add_argument('--fit-brake-adapter',action='store_true')
    cli.add_argument('--brake-policy',type=Path,help='Apply a frozen two-landing brake to the selected walking policy')
    cli.add_argument('--brake-normal-profile',action='store_true')
    cli.add_argument('--brake-slip-feedback',action='store_true')
    cli.add_argument('--brake-force-profile',action='store_true')
    cli.add_argument('--refine-two-catch',action='store_true')
    cli.add_argument('--fit-two-catch',type=int,default=0)
    cli.add_argument('--midpoint-tail-banks',type=int,default=0,help='Use a 10ms physical offset for the final start-bank pairs in each candidate')
    cli.add_argument('--idle-midpoint',action='store_true',help='Restore the actual idle state 10 ms into the specified CTS tick')
    split=cli.add_mutually_exclusive_group()
    split.add_argument('--start-banks',type=int,nargs='+',help='Idle tick pairs, evaluated on the same frozen policies')
    split.add_argument('--idle-ticks',type=int,nargs=2,metavar=('A','B'))
    split.add_argument('--independent',action='store_true',help='Replay idle ticks 87 and 96')
    split.add_argument('--holdout',action='store_true',help='Replay reserved idle ticks 92 and 99')
    cli.add_argument('--record-stand-teacher',action='store_true')
    cli.add_argument('--stand-trajectory',type=Path)
    cli.add_argument('--stand-reference',type=Path,help='Finish the brake in the measured loaded Home Stand')
    cli.add_argument('--original-stop',action='store_true',help='Use the policy braking profile without the bundled Stand return')
    args=cli.parse_args()
    single_policy=None
    if not (args.screen or args.backward_reference or args.candidates):
        single_policy=json.loads(args.policy.read_text())
        bundle=single_policy.get('stand_finish')
        if (bundle and args.cts_stop and not args.record_stand_teacher and not args.stand_reference
                and not args.stand_trajectory and not args.brake_policy and not args.two_catch):
            args.brake_policy=args.policy.parent/bundle['profile']
            if not args.original_stop:
                args.stand_reference=args.policy.parent/bundle['reference']
                args.stand_trajectory=args.brake_policy
    if args.stand_trajectory and not args.stand_reference:cli.error('A Stand trajectory requires the loaded reference')
    if args.brake_policy:
        if args.candidates or args.screen or args.fit_two_catch:
            cli.error('A frozen brake overlay requires a single walking policy')
        args.two_catch=True
    if args.two_catch and not args.cts_stop:
        cli.error('The two-landing brake needs the CTS stop observer')
    if args.fit_two_catch and not (args.two_catch and args.candidates):
        cli.error('Brake fitting requires --two-catch and --candidates')
    if args.brake_slip_feedback and not args.brake_force_profile:
        cli.error('Slip fitting requires the phase-force profile')
    if args.cycles<3:
        cli.error('At least three walking cycles are needed to measure cruise speed')
    args.out.mkdir(exist_ok=True,parents=True)
    with np.load(EVIDENCE/'curated/planning/go2_home_backward_28_idle.npz') as d:
        source=dict(d)
    if args.backward_reference:
        cfg=json.loads((EVIDENCE/'curated/planning/go2_home_backward_28_centered.json').read_text())
        cfgs=[dict(cfg,stop_phase=6,stop_gains=[*SUPPORTED_DEFAULT,.12,900,25,18,1.6])]
        coeff=np.asarray([cfg['coeff']])
        settings=np.asarray([cfg['parameters']])
    elif args.screen:
        cfg=json.loads((EVIDENCE/'curated/planning/go2_home_backward_28_centered.json').read_text())
        params=list(itertools.product(('arc','reverse'),(.85,1.1,1.35),(-.045,.005),(-.012,.014),(0,)))
        if args.refine:
            src=json.loads(args.refine.read_text())
            rows=[]
            params=[]
            for style in ('cts','time-reverse','reverse'):
                if style=='cts':
                    base=np.asarray(src)
                elif style=='time-reverse':
                    base=np.array(cfg['coeff'])
                    base[[1,3]]*=-1
                else:
                    base=coefficients(cfg,[('reverse',1.1,.005,.014,0)])[0]
                for calf,thigh in ((0.,0.),(.14,.08),(.27,.14),(.36,.20)):
                    for feed in (12.,25.):
                        c=base.copy()
                        c[0,2]+=calf
                        c[0,1]+=thigh
                        rows.append(c)
                        params.append((style,calf,thigh,feed))
            coeff=feasible(np.array(rows))
        else:
            coeff=coefficients(cfg,params)
        settings=np.tile([700,30,130,30,170,-.8,0,0,0,0,0,55],(len(coeff),1)).astype(float)
        cfgs=[dict(coeff=c.tolist(),parameters=v.tolist(),seed=list(seed),drive_n=seed[-1] if args.refine else 0.,stop_phase=12) for c,v,seed in zip(coeff,settings,params)]
    elif args.candidates:
        cfgs=json.loads(args.candidates.read_text())
        coeff=np.array([c['coeff'] for c in cfgs])
        settings=np.array([c['parameters'] for c in cfgs])
    else:
        cfgs=[single_policy]
        coeff=np.array([cfgs[0]['coeff']])
        settings=np.array([cfgs[0]['parameters']])
    if args.brake_policy:
        from go2_forward_two_catch import frozen_overlay
        overlay=frozen_overlay(args.brake_policy)
        for field in ('two_catch','catch_shape'):
            if field not in overlay:
                cli.error(f'Missing brake field {field}')
        if (len(overlay['two_catch'])!=19 or len(overlay['catch_shape']) not in (14,32,104,128,176)
                or not np.isfinite(overlay['two_catch']+overlay['catch_shape']).all()):
            cli.error('Invalid two-landing brake coefficients')
        cfgs[0].update({key:overlay[key] for key in ('two_catch','catch_shape')})
        for key,option in (('adapter','brake_adapter'),('curve','brake_curve'),('transfer_rule','brake_transfer_rule'),('response','brake_response'),('parent_response','brake_parent_response'),('reference_map','brake_reference_map')):
            if key in overlay and getattr(args,option) is None:
                setattr(args,option,args.brake_policy.parent/overlay[key])
        for key in ('short_front','response_settings','parent_settings','slip_settings','capture_settings','front_settings','map_settings','brake_schedule','knee_guard'):
            if key in overlay:cfgs[0][key]=overlay[key]
        if 'joint_tracking' in overlay:
            cfgs[0]['joint_tracking']=overlay['joint_tracking']
            args.brake_reference=args.brake_reference or args.brake_policy.parent/overlay['reference']
    # Lower the swing apex about each foot's stance depth and stagger hind
    # touchdown. Refit the two left legs so that reflection stays exact.
    initial_tables=tables(coeff)
    phase_basis=features(np.arange(PERIOD)/PERIOD)
    for i,c in enumerate(cfgs):
        if 'swing_scale' in c:
            feet=foot_offsets(initial_tables[i].reshape(PERIOD,4,3))
            floor=np.quantile(feet[:,:,2],c.get("depth_quantile",0.),axis=0)
            feet[:,:,2]=floor+(feet[:,:,2]-floor)*c['swing_scale']
            mean_x=feet[:,:,0].mean(0)
            feet[:,:,0]=mean_x+(feet[:,:,0]-mean_x)*c.get("stride_scale",1.)
            feet[:,:,0]+=c.get("foot_forward_m",0.)
            feet[:,2:]=np.roll(feet[:,2:],c['hind_delay_ticks'],axis=0)
            left=leg_angles(feet)[:,[0,2]].reshape(PERIOD,6)
            coeff[i]=feasible(np.linalg.lstsq(phase_basis,left,rcond=None)[0][None])[0]
    if args.start_banks:
        if len(args.start_banks)%2 or any(t<1 or t>=len(source['actions']) for t in args.start_banks):
            cli.error('Expected restored idle tick pairs in the recording')
        banks=np.array(args.start_banks).reshape(-1,2)
        if np.any(banks[:,0]==banks[:,1]):
            cli.error('Each bank needs two distinct idle ticks')
        initial_tables=np.repeat(initial_tables,len(banks),axis=0)
        coeff=np.repeat(coeff,len(banks),axis=0)
        settings=np.repeat(settings,len(banks),axis=0)
        policy_count=len(cfgs)
        cfgs=[c for c in cfgs for _ in banks]
    batch=len(coeff)
    ticks=(92,99) if args.holdout else (87,96) if args.independent else (78,84)
    if args.idle_ticks:
        ticks=args.idle_ticks
        if min(ticks)<1 or max(ticks)>=len(source['actions']) or ticks[0]==ticks[1]:
            cli.error('Expected two distinct restored idle ticks within the recording')
    entries=[(s,t-int(source['warmup'])) for s in (0,1) for t in ticks]
    if args.start_banks:
        entries=[(s,int(t-source['warmup'])) for _ in range(policy_count)
                 for pair in banks for s in (0,1) for t in pair]
    record_lanes=len(entries)
    trial=build_knee_trial(source,entries,batch)
    midpoint=np.full(len(entries),args.idle_midpoint,dtype=bool)
    if args.midpoint_tail_banks:
        if not args.start_banks or not 0<args.midpoint_tail_banks<=len(banks):
            cli.error('Expected midpoint tail count within the supplied start banks')
        midpoint.reshape(-1,len(banks),4)[:,-args.midpoint_tail_banks:]=True
    if midpoint.any():
        trial.replay_entries(source,entries,midpoint=np.tile(midpoint,4*batch//len(entries)))
    phases=np.repeat([p['stop_phase'] for p in cfgs],4)
    onsets=args.cycles*PERIOD+phases
    measure_transfer=any('short_front' in c for c in cfgs)
    samples=Samples(trial,record_shear=measure_transfer)
    # Keep cruise cadence fixed. Each candidate can accelerate stepping during braking.
    base=list(SUPPORTED_DEFAULT)
    base[6]=1.
    gains=np.repeat([c.get('stop_gains', [*base,.12,900,25,18,1.6]) for c in cfgs],4,axis=0)
    controller=SupportedStop if args.backward_reference else ForwardStop
    sign=-1. if args.backward_reference else 1.
    stop=controller(trial,samples,onsets,'ramp',gains,np.repeat(tables(coeff),4,axis=0))
    if args.stand_reference:
        from go2_stand_finish import StandFinish
        trial.plant.stand_finish=samples.finish=StandFinish(stop,args.stand_reference,sign,args.stand_trajectory)
    if args.record_stand_teacher:
        from go2_stand_finish import BrakeRecording
        trial.plant.brake_recording=BrakeRecording(stop)
    stop.trim_limit=np.repeat([p.get('trim_limit_n',35.) for p in cfgs],4)
    stop.drive=np.repeat([p.get('drive_n',0.) for p in cfgs],4)
    stop.shear_caps=np.array(SHEAR_CAPS)
    stop.shear_log=np.full((len(onsets),43,2),np.nan)
    ctrl=PlanarTracking(trial,settings,50.,stop=stop)
    entry_ticks=np.repeat([c.get('entry_ticks',0) for c in cfgs],4)
    prefix=None
    blend_ticks=np.repeat([c.get('entry_blend_ticks',0) for c in cfgs],4)
    if max(entry_ticks.max(),blend_ticks.max())>0:
        initial=trial.plant.joints()[0][:,ab.LEG_ORDER]
        prefix=[]
        for t in range(max(entry_ticks.max(),blend_ticks.max())):
            u=np.clip((t+1)/np.maximum(entry_ticks,1),0,1)[:,None]
            weight=u*u*(3-2*u)
            target=stop.gait[:,t%PERIOD]
            blend=np.clip(t/np.maximum(blend_ticks,1),0,1)
            blend=np.where(blend_ticks>0,blend*blend*(3-2*blend),1)[:,None]
            old_target=np.repeat(initial_tables[:,t%PERIOD],4,axis=0)
            target=old_target+(target-old_target)*blend
            prefix.append(np.clip(initial+(target-initial)*weight,trial.lo,trial.hi))
    final=None
    if any('path28_forward_gains' in c for c in cfgs) and not all('final_half_rad' in c for c in cfgs):
        cli.error('Final-goal feedback requires a fixed half-table for each policy')
    if any('final_half_rad' in c for c in cfgs):
        half_tables=np.repeat(np.array([c['final_half_rad'] for c in cfgs]),4,axis=0)
        if half_tables.shape!=(len(onsets),PERIOD//2,12) or not np.isfinite(half_tables).all():
            raise ValueError('Invalid final half-table')
        for side in (half_tables,mirror(half_tables)):
            if ((side<trial.lo)|(side>trial.hi)).any():
                raise ValueError('Final targets outside joint limits')
        reach=np.repeat([c.get('stop_reach_m',.10) for c in cfgs],4)
        final=TaperedStopGoals(onsets,half_tables,stop,reach) if args.taper_stop else FinalGoals(onsets,half_tables)
        if args.cts_stop:
            final=CTSStopGoals(onsets,half_tables,stop,args.cts_stop)
            if any('stop_settling' in c for c in cfgs):
                settling=np.array([c.get('stop_settling',[120,0.,0.]) for c in cfgs])
                if settling.shape!=(batch,3) or not np.isfinite(settling).all() or (settling<0).any():
                    cli.error('Expected a nonnegative stop phase, extension in metres, and damping time for each policy')
                final.settling=np.repeat(settling,4,axis=0)
        if any('start_pair_ticks' in c for c in cfgs):
            final.entry_enabled=np.repeat(['start_pair_ticks' in c for c in cfgs],4)
            pairs=np.asarray([c.get('start_pair_ticks',(1,1)) for c in cfgs])
            if pairs.shape!=(batch,2) or not np.all((pairs>=1)&(pairs<=36)):
                raise ValueError('Expected two diagonal engagement durations in [1,36]')
            final.entry_duration=np.repeat(np.repeat(pairs[:,[0,1,1,0]],3,axis=1),4,axis=0)
            idle=np.tile([REF+.25*source['actions'][trial.warm+t-1+int(is_mid),s] for (s,t),is_mid in zip(entries,midpoint)],(4*batch//len(entries),1))
            q,dq=(a[:,ab.LEG_ORDER] for a in trial.plant.joints())
            kd=np.repeat([c.get('leg_kd',.79) for c in cfgs],4)[:,None]
            final.entry_anchor=np.clip(q+(20*(idle-q)+(kd-.5)*dq)/50,trial.lo,trial.hi)
        if any('entry_reach_m' in c for c in cfgs):
            reaches=np.asarray([c.get('entry_reach_m',np.zeros((3,4))) for c in cfgs])
            if reaches.shape!=(batch,3,4) or not np.isfinite(reaches).all() or final.entry_anchor is None:
                cli.error('Entry reaches require three finite four-leg rows and a supported start')
            final.entry_reach=np.repeat(reaches,4,axis=0)
            final.entry_limits=(trial.lo,trial.hi)
        if any('final_entry_offsets_m' in c for c in cfgs):
            offsets=np.asarray([c.get('final_entry_offsets_m',np.zeros((2,4,3))) for c in cfgs])
            if offsets.shape!=(batch,2,4,3) or not np.isfinite(offsets).all() or final.entry_reach is None:
                cli.error('Final entry offsets require two finite four-foot XYZ rows and an entry reach')
            final.final_entry_offsets=np.repeat(offsets,4,axis=0)
        if any('path28_forward_gains' in c for c in cfgs):
            gains28=np.asarray([c.get('path28_forward_gains',np.zeros(21)) for c in cfgs])
            if any('path28_forward_gains' in c and 'start_pair_ticks' not in c for c in cfgs):
                cli.error('Final-goal feedback requires a supported table entry')
            if gains28.shape!=(batch,21) or not np.isfinite(gains28).all():
                raise ValueError('Expected 21 finite centered #28 parameters per policy')
            final.tracker=PlanarTracking(trial,gains28,50.)
    elif args.taper_stop or args.cts_stop:
        cli.error('The selected stop requires a fixed final half-table')
    elif args.record_final_goals:
        final=FinalGoals(onsets)
    if args.entry_excitation_mm or args.entry_placement_model:
        from go2_forward_entry_placement import EntryPlacement
        if final is None or final.tracker is None or not final.tracker.active.all():
            cli.error('Entry placement requires the frozen forward tracker on every lane')
        model=None
        if args.entry_placement_model:
            with np.load(args.entry_placement_model) as archive:
                model=dict(archive)
        final.entry_placement=EntryPlacement(trial,onsets,stop,model,args.entry_excitation_mm,
                                              args.entry_excitation_seed,
                                              np.repeat([c.get('entry_feedback_gain',args.entry_feedback_gain) for c in cfgs],4),
                                              np.repeat([c.get('entry_limit_mm',14.) for c in cfgs],4),
                                              lateral_ratio=args.entry_lateral_ratio)
        if 'entry_branch' in cfgs[0]:
            branches=np.repeat([c['entry_branch'] for c in cfgs],4,axis=0)
            width=4*(len(banks) if args.start_banks else 1)
            lane=np.arange(len(onsets))
            central=(lane//(3*width))*(3*width)+lane%width
            final.entry_placement.branches=np.column_stack([branches,central])
        if args.entry_residual:
            with np.load(args.entry_residual) as archive:
                residual=dict(archive)
            final.entry_placement.residual=(residual,np.repeat([c.get('entry_residual_gain',.7) for c in cfgs],4),
                                            np.repeat([c.get('entry_residual_mm',2.) for c in cfgs],4))
    if args.entry_wave:
        from go2_forward_yaw_wave import WavePlacement
        if final is None or final.tracker is None or not final.tracker.active.all() or final.entry_placement is not None:
            cli.error('Entry wave requires the frozen tracker and its own placement controller')
        with np.load(args.entry_wave) as archive:
            wave=dict(archive)
        final.entry_placement=WavePlacement(trial,np.array([c['wave_placement'] for c in cfgs]),wave)
    if args.window_phase is not None:
        from go2_forward_capture_window import WindowPlacement
        if final is None or final.tracker is None or not final.tracker.active.all() or final.entry_placement is not None:
            cli.error('Capture window requires the frozen forward tracker')
        response=None
        if args.window_model:
            with np.load(args.window_model) as archive:
                response=dict(archive)
        final.entry_placement=WindowPlacement(trial,stop,np.array([c['window_settings'] for c in cfgs]),
                    args.window_phase,response,excite=response is None)
    if any('yaw_torque_servo' in c for c in cfgs):
        from go2_forward_contact_servo import ContactServo
        if final is None or final.tracker is None or not all('yaw_torque_servo' in c for c in cfgs):
            cli.error('Contact servo requires a periodic base and tracker in all lanes')
        capture=None
        if any('yaw_endpoint_servo' in c for c in cfgs):
            capture=np.repeat([c['yaw_endpoint_servo'] for c in cfgs],4,axis=0)
        final.motor_feedforward=ContactServo(trial,samples,np.repeat([c['yaw_torque_servo'] for c in cfgs],4,axis=0),capture)
    if not args.stride_regulator and any('stride_gains' in c for c in cfgs):
        model_names={c.get('stride_model') for c in cfgs}
        if len(model_names)==1 and None not in model_names:
            args.stride_regulator=(args.candidates or args.policy).parent/model_names.pop()
        elif not args.stride_identification:
            cli.error('A frozen stride policy requires its matching regulator model')
    if args.stride_identification or args.stride_regulator:
        from go2_forward_stride_regulator import StrideRegulator
        if getattr(final,'motor_feedforward',None) is None:
            cli.error('Stride regulator requires separate motor position and effort channels')
        models=None
        if args.stride_regulator:
            with np.load(args.stride_regulator) as archive:
                models=dict(archive)
        if any('stride_net_guard' in c for c in cfgs):
            if models is None:
                cli.error('The boundary guard requires a measured stride reference')
            final.motor_feedforward.guard=(models['reference'][:,5],
                np.repeat([c.get('stride_net_guard',[0,0,.2,0,.1,0]) for c in cfgs],4,axis=0))
        final.motor_feedforward=StrideRegulator(final.motor_feedforward,
                np.repeat([c['stride_gains'] for c in cfgs],4,axis=0),models,args.stride_identification,
                np.repeat([c.get('stride_entry_scale',[1.]*8) for c in cfgs],4,axis=0),
                np.repeat([c.get('stride_boundary_memory',0.) for c in cfgs],4))
    if args.two_catch:
        from go2_forward_two_catch import DEFAULT, ForwardTwoCatch
        final.precision_brake=ForwardTwoCatch(stop,np.repeat([c.get("two_catch",DEFAULT) for c in cfgs],4,axis=0))
        final.precision_brake.shape=np.repeat([c.get('catch_shape',[0.]*14) for c in cfgs],4,axis=0)
        if measure_transfer:
            settings=[c.get('short_front',[]) for c in cfgs]
            width=max(map(len,settings))
            defaults=[0.,0.,0.,1.,0.,0.,0.,.91,0.,0.,0.]
            if any(len(values) not in (0,3,4,7,9,10,11) for values in settings):
                cli.error('Unknown first-pair brake parameters')
            augmented=[values+defaults[len(values):width] for values in settings]
            final.precision_brake.short_front=np.repeat(augmented,4,axis=0)
        if any('slip_settings' in c for c in cfgs):
            final.precision_brake.slip_settings=np.repeat([c['slip_settings'] for c in cfgs],4,axis=0)
        if any('capture_settings' in c for c in cfgs):
            final.precision_brake.capture_settings=np.repeat([c['capture_settings'] for c in cfgs],4,axis=0)
        if any('front_settings' in c for c in cfgs):
            final.precision_brake.front_settings=np.repeat([c['front_settings'] for c in cfgs],4,axis=0)
        if any('brake_schedule' in c for c in cfgs):
            final.precision_brake.brake_schedule=np.repeat([c['brake_schedule'] for c in cfgs],4,axis=0)
        if any('knee_guard' in c for c in cfgs):
            final.precision_brake.knee_guard=np.repeat([c['knee_guard'] for c in cfgs],4,axis=0)
        if args.brake_transfer_rule:
            final.precision_brake.transfer_rule=json.loads(args.brake_transfer_rule.read_text())
        if args.brake_curve:
            with np.load(args.brake_curve) as d:
                final.precision_brake.brake_curve=np.broadcast_to(d['curve'],(len(onsets),*d['curve'].shape))
        if args.identify_brake_response:
            final.precision_brake.response_identification=True
            final.precision_brake.response_period=args.brake_response_ticks
            final.precision_brake.excitation=np.repeat([c['excitation'] for c in cfgs],4)
        if args.brake_parent_response:
            with np.load(args.brake_parent_response) as d:
                final.precision_brake.parent_response=dict(d)
            final.precision_brake.parent_settings=np.repeat([c['parent_settings'] for c in cfgs],4,axis=0)
        if args.brake_response:
            with np.load(args.brake_response) as d:
                final.precision_brake.response_model=dict(d)
            final.precision_brake.response_settings=np.repeat([c['response_settings'] for c in cfgs],4,axis=0)
        if args.brake_reference_map:
            with np.load(args.brake_reference_map) as d:
                final.precision_brake.reference_map=dict(d)
            final.precision_brake.map_settings=np.repeat([c['map_settings'] for c in cfgs],4,axis=0)
        if args.brake_adapter:
            with np.load(args.brake_adapter) as d:
                final.precision_brake.onset_adapter=dict(d)
        final.precision_brake.record_joints=args.record_brake_reference
        if args.brake_reference:
            with np.load(args.brake_reference) as d:
                final.precision_brake.joint_reference=d['joints']
            final.precision_brake.joint_tracking=np.repeat([c['joint_tracking'] for c in cfgs],4,axis=0)
        final.precision_brake.save_checkpoint=bool(args.fit_two_catch)
    trial.measure(coeff,args.cycles+6,startup_goals=prefix,record=not (args.screen or args.candidates),knee_metrics=True,record_lanes=record_lanes,
                  tracking_gains=(np.full(batch,50.),np.array([c.get("leg_kd",.79) for c in cfgs])),command_filter=ctrl,phase_probe=samples,final_goal_filter=final)
    if args.identify_brake_response:
        from go2_forward_brake_response import identify
        identify(final.precision_brake,args.out/'response.npz')
    if args.record_brake_reference:
        np.savez_compressed(args.out/'brake-joints.npz',joints=np.stack(final.precision_brake.joint_history))
    if args.fit_two_catch:
        from go2_forward_brake_fit import fit
        if args.fit_short_torques:
            from go2_forward_short_metrics import fit_torques
            fit_torques(args.out,final.precision_brake,cfgs[::len(banks)] if args.start_banks else cfgs,args.fit_two_catch)
        elif args.fit_short_front:
            from go2_forward_short_metrics import fit
            fit(args.out,final.precision_brake,cfgs[::len(banks)] if args.start_banks else cfgs,args.fit_two_catch)
        elif args.fit_slip_servo:
            from go2_forward_brake_fit import fit_slip
            fit_slip(args.out,final.precision_brake,cfgs[::len(banks)] if args.start_banks else cfgs,args.fit_two_catch)
        elif args.fit_transfer_rule:
            from go2_forward_brake_transfer_rule import fit as fit_rule
            fit_rule(args.out,final.precision_brake,cfgs[::len(banks)] if args.start_banks else cfgs,args.fit_two_catch)
        elif args.fit_brake_bank:
            from go2_forward_brake_impulse import fit_bank
            fit_bank(args.out,final.precision_brake,cfgs[::len(banks)] if args.start_banks else cfgs,args.fit_two_catch)
        elif args.fit_front_brake:
            from go2_forward_brake_impulse import fit_front
            fit_front(args.out,final.precision_brake,cfgs[::len(banks)] if args.start_banks else cfgs,args.fit_two_catch)
        elif args.fit_brake_impulse:
            from go2_forward_brake_impulse import fit as fit_impulse
            fit_impulse(args.out,final.precision_brake,cfgs[::len(banks)] if args.start_banks else cfgs,args.fit_two_catch)
        elif args.fit_brake_adapter:
            from go2_forward_brake_adapter import fit as fit_adapter
            fit_adapter(args.out,final.precision_brake,cfgs[::len(banks)] if args.start_banks else cfgs,args.fit_two_catch)
        elif args.refine_two_catch:
            from go2_forward_brake_fit import refine
            refine(args.out,final.precision_brake,cfgs[::len(banks)] if args.start_banks else cfgs,args.fit_two_catch,args.brake_force_profile,args.brake_slip_feedback,args.brake_normal_profile)
        else:
            fit(args.out,final.precision_brake,cfgs,args.fit_two_catch)
        return
    if final is not None:
        if args.stride_identification:
            final.motor_feedforward.save(args.out/'stride-response.npz')
        if hasattr(final.entry_placement,'save'):
            final.entry_placement.save(args.out/'entry-response.npz')
        if final.targets is not None:
            np.testing.assert_array_equal(final.checked,onsets-final.cruise)
        if not (args.screen or args.candidates):
            extra={}
            checked=final.checked
            if final.tracker is not None:
                extra=dict(base_rad=np.stack(final.base_log),base_checked=final.checked)
                if getattr(final,'motor_feedforward',None) is None:
                    checked=np.where(final.tracker.active,0,final.checked)
            np.savez_compressed(args.out/'final-goals.npz',motor_rad=np.stack(final.log),**extra,
                                leg_order=ab.LEG_ORDER,cruise_tick=final.cruise,stop_tick=onsets,checked=checked)
    b,f,l=map(np.stack,(samples.body,samples.positions,samples.loads))
    knee=np.minimum(trial.knee_sole,trial.knee_floor).min(-1)
    lane=np.arange(len(onsets))
    frame=2*onsets[None,:]-1+np.arange(221)[:,None]
    data=dict(body=b[frame,lane],feet=f[frame,lane],loads=l[frame,lane],knee=knee[frame+1,lane],
              heading=trial.h,origin=trial.history[0,:,:2],speed=-sign*stop.speed,command_phase=phases,
              source=trial.lanes+1,idle=trial.start+trial.warm,handoff=stop.handoff,
              impact=np.stack(samples.impacts)[frame,lane],points=np.stack(samples.points)[frame,lane])
    if args.stand_reference:
        owner=samples.finish
        data['handoff']=np.where(owner.owner[lane],np.ceil(owner.handover[lane]*50-1.e-8),-1)
    rows=score('ramp',data,travel_sign=sign)
    if args.record_stand_teacher:
        trial.plant.brake_recording.save(data,lane,args.out/'teacher.npz')
    if args.stand_reference:
        samples.finish.score(data,frame,lane,rows)
    if measure_transfer:
        from go2_forward_short_metrics import add_measurements
        add_measurements(rows,data,np.stack(samples.shear)[frame,lane],final.precision_brake)
    teacher=None
    if args.teacher_trace:
        with np.load(args.teacher_trace) as trace:
            teacher=load_wave(trace['foot_loads_n'][96:288,0].reshape(4,48,4)).mean(0)
    walk=walking_metrics(trial.history,trial.h,trial.knee_floor,trial.knee_sole,
                         np.asarray(samples.impacts),args.cycles,sign)
    _,entry_net,entry_center,_=cycle_yaw(trial.history[:min(5,args.cycles)*PERIOD+1],trial.h)
    for i,r in enumerate(rows):
        if args.two_catch:
            r["first_landing_s"],r["second_landing_s"]=final.precision_brake.events[i]
        if midpoint.any():
            r['idle_offset_seconds']=.01*int(midpoint[i%len(midpoint)])
        for stride in range(len(entry_net)):
            r[f'entry_net_{stride+1}_deg']=entry_net[stride,i]
            r[f'entry_mean_{stride+1}_deg']=entry_center[stride,i]
        r['entry_drift_deg']=abs(np.cumsum(entry_net[:3,i])).max()
        r.update({f'path28_{key}':values[i] for key,values in walk.items()})
        if final is not None and final.targets is not None:
            r.update(base_mirror_checks=int(final.checked[i]),final_mirror_checks=int(final.checked[i]),
                     final_mirror_max_rad=float(final.mirror_error[i]))
        if args.cycles>=4:
            r['cycles_2_4_paired_load']=diagonal_load_fraction(l[2*PERIOD:8*PERIOD,i]).mean()
        entry=l[:4*PERIOD,i]>1.
        height=trial.history[:2*PERIOD+1,i,2]
        r.update(start_height_range_m=float(np.ptp(height)),start_single_fraction=float(np.mean(entry.sum(1)==1)),
                 start_flight_fraction=float(np.mean(entry.sum(1)==0)))
        axis=np.array([np.cos(trial.h[i]),np.sin(trial.h[i])])
        end=onsets[i]
        xy=trial.history[:end+1,i,:2]-trial.history[0,i,:2]
        start=2*PERIOD
        r["entry_distance_m"]=xy[start]@axis
        velocity=(xy[end]-xy[start])@axis/((end-start)*.02)
        w,x,y,z=trial.history[:end+1,i,3:7].T
        if final is not None and final.targets is not None:
            fall=(trial.history[:end+1,i,2]<.15)|(1-2*(x*x+y*y)<=.5)
            first_fall=np.flatnonzero(fall)
            r['walk_upright_fraction']=first_fall[0]/end if len(first_fall) else 1.
        yaw=np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))-trial.h[i])
        yaw-=360*np.round(yaw[0]/360)
        handover=3*PERIOD//2
        r['entry_handover_yaw_deg']=yaw[handover]
        r['entry_handover_yaw_rate_deg_s']=(yaw[handover]-yaw[handover-1])/.02
        handover_load=l[2*handover-1,i]
        total=handover_load.sum()
        r['entry_diagonal_share']=handover_load[[0,3]].sum()/total if total>0 else np.nan
        r['entry_front_right_share']=handover_load[1]/total if total>0 else np.nan
        transfer=support_at_stop(l[2*start:2*end,i:i+1])[0]
        contact=l[2*start:2*end,i]>1.
        counts=contact.sum(1)
        complete=(end-start)//PERIOD
        z=b[2*start:2*(start+complete*PERIOD),i,2].reshape(complete,2*PERIOD)
        for name,a,b_leg in [('fl_rr',0,3),('fr_rl',1,2)]:
            both=contact[:,a]&contact[:,b_leg]
            either=contact[:,a]|contact[:,b_leg]
            r[name]=both.sum()/max(1,either.sum())
        if teacher is not None:
            wave=load_wave(l[2*start:2*(start+complete*PERIOD),i].reshape(complete,2*PERIOD,4))
            # Only a single common phase shift is allowed across feet and strides.
            r['load_error']=min(np.abs(wave-np.roll(teacher,shift,axis=0)).mean() for shift in range(2*PERIOD))
        strides=f[2*start:2*(start+complete*PERIOD),i,:,2].reshape(complete,2*PERIOD,4)
        r.update(median_stride_foot_lift_m=np.median(np.ptp(strides,axis=1)),flight_fraction=np.mean(counts==0),single_fraction=np.mean(counts==1),
                 three_plus_fraction=np.mean(counts>=3),mean_cycle_bob_m=np.ptp(z,axis=1).mean(),
                 peak_foot_lift_m=np.ptp(f[2*start:2*end,i,:,2],axis=0).max())
        r.update(steady_transfers=transfer['transfer_count'],max_no_transfer_s=transfer['longest_no_transfer_s'],
                 walk_peak_heading_deg=abs(yaw).max(),walk_peak_cycle_net_deg=abs(np.diff(yaw[::PERIOD])).max(),
                 candidate=i//(4*len(banks)) if args.start_banks else i//4,cruise_m_s=velocity,walk_path_m=np.max(abs(xy@([-axis[1],axis[0]]))),
                 walk_knee_m=knee[:2*end+1,i].min(),walk_nonfoot=int(np.max(np.asarray(samples.points)[:2*end,i])))
    with (args.out/'scores.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if args.screen or args.candidates:
        (args.out/'candidates.json').write_text(json.dumps(cfgs))
    else:
        pose_lanes=None
        if args.compact_replay:
            pose_lanes=[i for i,row in enumerate(rows) if i==0 or (row['source']==2 and row['idle_tick']==99)]
        save_trace(args.out/'motion.npz',trial,stop,record_lanes,pose_lanes=pose_lanes)
        np.savez_compressed(args.out/'stop.npz',**data)


if __name__=='__main__':
    main()
