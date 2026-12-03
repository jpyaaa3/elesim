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
        self.entry_enabled=np.ones(len(onsets),bool)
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
                goal[entry]=(self.entry_anchor+blend*(target-self.entry_anchor))[entry][:,ab.JOINT_ORDER]
            active=(tick>=self.cruise-self.half)&(tick<self.onsets)
            goal[active]=self.targets[active,tick%PERIOD][:,ab.JOINT_ORDER]
            if tick>=self.cruise and active.any():
                previous=self.log[tick-self.half][active][:,ab.LEG_ORDER]
                expected=mirror(previous)[:,ab.JOINT_ORDER]
                if not np.isfinite(goal[active]).all() or not np.array_equal(goal[active],expected):
                    raise AssertionError(f'Final motor target differs from its mirrored predecessor at tick {tick}')
                self.checked+=active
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
        self.actor=CTSActor.from_export(actor_path).eval()
        self.history=CTSHistory(len(onsets))
        self.task=torch.zeros(len(onsets),6)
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
    cli.add_argument('--refine',type=Path,help='Screen forward templates and loaded front-leg offsets from this coefficient file')
    brake=cli.add_mutually_exclusive_group()
    brake.add_argument('--cts-stop',type=Path,help='CTS actor for a closed-loop stop after strict cruise')
    brake.add_argument('--taper-stop',action='store_true',help='Brake from the fixed final foot trajectory into a four-foot stance')
    cli.add_argument('--record-final-goals',action='store_true')
    cli.add_argument('--teacher-trace',type=Path,help='Score normalized four-foot loads against a #28 recording')
    group.add_argument('--backward-reference',action='store_true')
    cli.add_argument('--cycles',type=int,default=6)
    split=cli.add_mutually_exclusive_group()
    split.add_argument('--idle-ticks',type=int,nargs=2,metavar=('A','B'))
    split.add_argument('--independent',action='store_true',help='Replay idle ticks 87 and 96')
    split.add_argument('--holdout',action='store_true',help='Replay reserved idle ticks 92 and 99')
    args=cli.parse_args()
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
        cfgs=[json.loads(args.policy.read_text())]
        coeff=np.array([cfgs[0]['coeff']])
        settings=np.array([cfgs[0]['parameters']])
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
    batch=len(coeff)
    ticks=(92,99) if args.holdout else (87,96) if args.independent else (78,84)
    if args.idle_ticks:
        ticks=args.idle_ticks
        if min(ticks)<1 or max(ticks)>=len(source['actions']) or ticks[0]==ticks[1]:
            cli.error('Expected two distinct restored idle ticks within the recording')
    entries=[(s,t-int(source['warmup'])) for s in (0,1) for t in ticks]
    trial=build_knee_trial(source,entries,batch)
    phases=np.repeat([p['stop_phase'] for p in cfgs],4)
    onsets=args.cycles*PERIOD+phases
    samples=Samples(trial)
    # Keep cruise cadence fixed. Each candidate can accelerate stepping during braking.
    base=list(SUPPORTED_DEFAULT)
    base[6]=1.
    gains=np.repeat([c.get('stop_gains', [*base,.12,900,25,18,1.6]) for c in cfgs],4,axis=0)
    controller=SupportedStop if args.backward_reference else ForwardStop
    sign=-1. if args.backward_reference else 1.
    stop=controller(trial,samples,onsets,'ramp',gains,np.repeat(tables(coeff),4,axis=0))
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
        if any('start_pair_ticks' in c for c in cfgs):
            final.entry_enabled=np.repeat(['start_pair_ticks' in c for c in cfgs],4)
            pairs=np.asarray([c.get('start_pair_ticks',(1,1)) for c in cfgs])
            if pairs.shape!=(batch,2) or not np.all((pairs>=1)&(pairs<=36)):
                raise ValueError('Expected two diagonal engagement durations in [1,36]')
            final.entry_duration=np.repeat(np.repeat(pairs[:,[0,1,1,0]],3,axis=1),4,axis=0)
            idle=np.tile([REF+.25*source['actions'][trial.warm+t-1,s] for s,t in entries],(batch,1))
            q,dq=(a[:,ab.LEG_ORDER] for a in trial.plant.joints())
            kd=np.repeat([c.get('leg_kd',.79) for c in cfgs],4)[:,None]
            final.entry_anchor=np.clip(q+(20*(idle-q)+(kd-.5)*dq)/50,trial.lo,trial.hi)
    elif args.taper_stop or args.cts_stop:
        cli.error('The selected stop requires a fixed final half-table')
    elif args.record_final_goals:
        final=FinalGoals(onsets)
    trial.measure(coeff,args.cycles+6,startup_goals=prefix,record=not (args.screen or args.candidates),knee_metrics=True,record_lanes=4,
                  tracking_gains=(np.full(batch,50.),np.array([c.get("leg_kd",.79) for c in cfgs])),command_filter=ctrl,phase_probe=samples,final_goal_filter=final)
    if final is not None:
        if final.targets is not None:
            np.testing.assert_array_equal(final.checked,onsets-final.cruise)
        if not (args.screen or args.candidates):
            np.savez_compressed(args.out/'final-goals.npz',motor_rad=np.stack(final.log),
                                leg_order=ab.LEG_ORDER,cruise_tick=final.cruise,stop_tick=onsets,checked=final.checked)
    b,f,l=map(np.stack,(samples.body,samples.positions,samples.loads))
    knee=np.minimum(trial.knee_sole,trial.knee_floor).min(-1)
    lane=np.arange(len(onsets))
    frame=2*onsets[None,:]-1+np.arange(221)[:,None]
    data=dict(body=b[frame,lane],feet=f[frame,lane],loads=l[frame,lane],knee=knee[frame+1,lane],
              heading=trial.h,origin=trial.history[0,:,:2],speed=-sign*stop.speed,command_phase=phases,
              source=np.tile([1,1,2,2],batch),idle=np.tile([*ticks,*ticks],batch),handoff=stop.handoff,
              impact=np.stack(samples.impacts)[frame,lane],points=np.stack(samples.points)[frame,lane])
    rows=score('ramp',data,travel_sign=sign)
    teacher=None
    if args.teacher_trace:
        with np.load(args.teacher_trace) as trace:
            teacher=load_wave(trace['foot_loads_n'][96:288,0].reshape(4,48,4)).mean(0)
    walk=walking_metrics(trial.history,trial.h,trial.knee_floor,trial.knee_sole,
                         np.asarray(samples.impacts),args.cycles,sign)
    for i,r in enumerate(rows):
        r.update({f'path28_{key}':values[i] for key,values in walk.items()})
        if final is not None and final.targets is not None:
            r.update(final_mirror_checks=int(final.checked[i]),final_mirror_max_rad=0.)
        entry=l[:4*PERIOD,i]>1.
        height=trial.history[:2*PERIOD+1,i,2]
        r.update(start_height_range_m=float(np.ptp(height)),start_single_fraction=float(np.mean(entry.sum(1)==1)),
                 start_flight_fraction=float(np.mean(entry.sum(1)==0)))
        axis=np.array([np.cos(trial.h[i]),np.sin(trial.h[i])])
        end=onsets[i]
        xy=trial.history[:end+1,i,:2]-trial.history[0,i,:2]
        start=2*PERIOD
        velocity=(xy[end]-xy[start])@axis/((end-start)*.02)
        w,x,y,z=trial.history[:end+1,i,3:7].T
        if final is not None and final.targets is not None:
            fall=(trial.history[:end+1,i,2]<.15)|(1-2*(x*x+y*y)<=.5)
            first_fall=np.flatnonzero(fall)
            r['walk_upright_fraction']=first_fall[0]/end if len(first_fall) else 1.
        yaw=np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))-trial.h[i])
        yaw-=360*np.round(yaw[0]/360)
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
                 candidate=i//4,cruise_m_s=velocity,walk_path_m=np.max(abs(xy@([-axis[1],axis[0]]))),
                 walk_knee_m=knee[:2*end+1,i].min(),walk_nonfoot=int(np.max(np.asarray(samples.points)[:2*end,i])))
    with (args.out/'scores.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if args.screen or args.candidates:
        (args.out/'candidates.json').write_text(json.dumps(cfgs))
    else:
        save_trace(args.out/'motion.npz',trial,stop,4)
        np.savez_compressed(args.out/'stop.npz',**data)


if __name__=='__main__':
    main()
