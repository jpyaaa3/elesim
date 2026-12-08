"""Single-robot transfer of the frozen 50 Hz sagittal policies to the 100 Hz motor loop."""
from collections import deque
from types import SimpleNamespace

import numpy as np

from .equations import JOINT_ORDER, LEG_ORDER, STAND_Q, mirror
from .straight_catch import ForwardTwoCatch
from .straight_servo import ContactServo, StrideRegulator
from .straight_stand import BrakeLead, StandTrajectory
from .straight_tracking import PlanarTracking, SupportedStop, REF


def periodic_targets(coeff):
    t = np.arange(24) * (2*np.pi/24)
    left = np.stack((np.ones(24), np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t)), axis=1) @ coeff
    right = np.roll(left, 12, axis=0) * [-1,1,1,-1,1,1]
    return np.concatenate((left[:,:3], right[:,:3], left[:,3:], right[:,3:]), axis=1)


def bounded_effort(effort, dq):
    if not np.isfinite(effort).all():
        raise ValueError('nonfinite Home policy motor effort')
    return np.clip(effort, np.clip(23.5*(-1-dq/30),-23.5,0), np.clip(23.5*(1-dq/30),0,23.5))


class StraightGait:
    def __init__(self, gait, sample):
        self.forward = gait.mode == 'forward'
        name = 'forward_80' if self.forward else 'backward_28'
        cfg = gait.data[name + ('_regulated_params' if self.forward else '_centered_params')]
        self.finish = gait.data[name+'_stand_return']
        self.h = gait.heading.copy()
        self.plant = self  # dynamics view consumed by the transferred tracking equations
        self.bounds = gait.data['forward_80_regulated_params']['final_joint_limits']
        self.samples = SimpleNamespace(**{k:deque(maxlen=2) for k in ('body','positions','loads')})
        self.onset = np.array([2**30])
        self.table = periodic_targets(cfg['coeff'])
        settings = (cfg['stop_gains'] if self.forward else np.array(
            [1100,18,.7,1150,65,8,1.7,31,.72,0,.35,.18,.12,900,25,18,1.6]))
        self.stop = SupportedStop(self,self.samples,self.onset,'ramp',settings[None],self.table)
        self.stop.shear_caps = np.array([.7072985291481018,.7072985291481018,.6716503143310548,.6716503143310548])
        self.stop.shear_log = np.zeros((1,43,2))
        self.track = PlanarTracking(self, cfg['parameters'][None],50.,stop=self.stop)
        self.kp, self.kd = 50., np.sqrt(50/80.)
        self.stand = self.lead = None
        self.goal = sample.q.copy()
        if self.forward:
            self.kd = .79
            self.table = np.concatenate((cfg['final_half_rad'],mirror(cfg['final_half_rad'])))
            self.durations = np.repeat(cfg['start_pair_ticks'][[0,1,1,0]],3)
            self.entry = sample.q[:,LEG_ORDER] + (gait.ref['kp']*(STAND_Q-sample.q)
                        +(self.kd-gait.ref['kd'])*sample.dq)[:,LEG_ORDER]/50
            self.track = PlanarTracking(self,cfg['path28_forward_gains'][None],50.)
            servo = ContactServo(self,self.samples,cfg['yaw_torque_servo'][None])
            self.servo = StrideRegulator(servo,cfg['stride_gains'][None],gait.data['forward_80_regulated'],
                                         False,cfg['stride_entry_scale'][None])
            self.catch = ForwardTwoCatch(self.stop,self.finish['two_catch'][None])
            self.catch.shape = self.finish['catch_shape'][None]
            self.catch.joint_reference = self.finish['joints']
            self.catch.response_model = self.finish
            for attr in ('short_front','joint_tracking','response_settings','slip_settings'):
                setattr(self.catch,attr,self.finish[attr][None])
            self.catch.brake_curve = self.finish['curve'][None]

    def select_stand(self, gait, s):
        f = self.finish
        sig = np.column_stack((s.q,.08*s.dq))
        i = int(np.argmin(np.linalg.norm(f['signatures']-sig,axis=1)))
        coeff = f['coeff'][i:i+1]
        settle = None
        if 'lead_records' in f:
            self.lead = BrakeLead(f['lead_records'][i:i+1],coeff[:,:3],float(f['lead_begin']))
            coeff = coeff[:,3:]
        if f.get('settle',False):
            settle, coeff = coeff[:,-2:], coeff[:,:-2]
        self.stand = StandTrajectory(coeff,gait.ref,float(f['start']),float(f['direction']),
            f['feedback'][i:i+1],float(f['blend']),float(f['hold_age']),settle,int(f.get('front_handoff',0)))
        self.stand.endpoint = self.endpoint

    def advance(self,gait,s):
        tick, sub = divmod(gait.tick,2)
        self.sample = s
        self.quat = s.rot.inv().as_quat()[:,[3,0,1,2]]
        self.angular = s.rot.inv().apply(s.omega)
        body = np.column_stack((s.pos,self.quat,s.world_velocity))
        for queue,value in ((self.samples.body,body),(self.samples.loads,s.loads),(self.samples.positions,s.feet)):
            queue.append(value.copy())
            if len(queue)==1:
                queue.append(value.copy())
        if gait.phase=='brake' and self.onset[0]>tick and sub==0:
            self.onset[0] = tick
            self.endpoint = s.pos[:,:2]+.48*np.sum(s.world_velocity[:,:2]*gait.axis,axis=1)[:,None]*gait.axis
        age = (tick-self.onset[0])*2+sub
        offset = s.pos[0,:2]-gait.origin[0,:2]
        yaw = s.rpy[0,2]-self.h[0]
        if abs(offset @ gait.side[0])>.10 or abs(np.arctan2(np.sin(yaw),np.cos(yaw)))>.22:
            raise ValueError('straight gait left the heading corridor')
        if sub==0:
            base = self.table[tick%24][None]
            if self.forward and tick<36:
                u=np.clip((tick+1)/self.durations,0,1)
                base=self.entry+u*u*(3-2*u)*(base-self.entry)
            command = (base-REF)/.25
            if age<0 or not self.forward:
                tracked = self.track(tick,self.quat,self.h,command)
                self.goal = (REF+.25*tracked)[:,JOINT_ORDER]
            if self.forward:
                if age<0:
                    self.servo.set_target(tick,self.goal-base[:,JOINT_ORDER],np.array([True]))
                    if tick:
                        gait.action=((self.goal_before_tick-STAND_Q)/.25)[:,LEG_ORDER]
                    gait.frames[:,:-1]=gait.frames[:,1:].copy()
                    gait.frames[:,-1]=np.column_stack((s.omega*.25,s.rot.apply([0,0,-1]),[[1.6,0,0]],
                        (s.q-STAND_Q)[:,LEG_ORDER],s.dq[:,LEG_ORDER]*.05,gait.action))
                    self.goal=base[:,JOINT_ORDER]
                else:
                    from .diagonal import predict
                    cmd=np.array([[.8*max(0.,1-age/76),0.,0.]])
                    gait.action=((self.goal-STAND_Q)/.25)[:,LEG_ORDER]
                    predict(gait,s,cmd,False)
                    u=min(1.,(age/2+1)/6.)
                    self.goal=(1-u)*base[:,JOINT_ORDER]+u*np.clip(gait.cts,*self.bounds[:,JOINT_ORDER])
                    self.kp,self.kd=50-30*u,.79*(1-u)+.5*u
                self.goal_before_tick=self.goal.copy()
        effort=self.kp*(self.goal-s.q)-self.kd*s.dq
        if self.forward:
            if age<0:
                effort+=self.servo(sub,s.q)
            else:
                effort=self.catch.effort(tick,sub,s.q,s.dq,effort)
        if age>=0:
            t=np.array([.01*age])
            if self.stand is None and t[0]>=float(self.finish.get('lead_begin',self.finish['start']))-1e-8:
                self.select_stand(gait,s)
            if self.lead is not None:
                effort=self.lead.effort(t,s.q,s.dq,effort)
            if self.stand is not None and t[0]>=self.stand.start-1e-8:
                goal,_,hold=self.stand.goals(t,s.q,s.dq,effort,s.feet,s.loads,body,self.h,self.samples.loads[0])
                kp,kd=gait.ref['kp'],gait.ref['kd']
                effort=bounded_effort(kp*(goal-s.q)-kd*s.dq,s.dq)
                target=(s.q+(effort+kd*s.dq)/kp)[0,LEG_ORDER]
                gait.robot.control_dofs_position(target,dofs_idx_local=gait.indices)
                if hold[0]:
                    gait.loaded_stand_target=target.copy()
                return
        gait.robot.control_dofs_force(bounded_effort(effort,s.dq)[0,LEG_ORDER],dofs_idx_local=gait.indices)
