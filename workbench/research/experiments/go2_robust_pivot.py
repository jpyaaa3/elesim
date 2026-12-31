"""Offline D100 pivot. Keep the real residual MPPI solve and loaded support gates.

The only motion inputs to this specialization are the existing shaped command,
measured contacts, body rates and pose. No parking goal, release time or trial
identity enters the controller. Trial clocks are owned by the measured replay.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import go2_repair_pivot as replay
    from . import go2_repair_pivot_control as repair
    from . import go2_repair_pivot_residual as residual
    from .go2_repair_pivot_cancel import guard_class
else:
    import go2_repair_pivot as replay
    import go2_repair_pivot_control as repair
    import go2_repair_pivot_residual as residual
    from go2_repair_pivot_cancel import guard_class


class SlowTurn(residual.YawTracking):
    """Compensate low steady turn gain without integrating a blocked support.

    Fixed-input tests had ~0.50 plant gain. The nominal feedforward doubles
    only the internal preview, with a bounded heading-error term for changes
    in friction and contact. Gait, support, Pilot, solver and motor limits
    remain authoritative. A stale sample, reversal or withdrawal drops memory.
    """

    def update(self, sample, command, allowed):
        if not allowed or abs(command)<1.e-6:
            self.history.clear()
            self.previous_rate = self.error = 0.
            return sample
        if not np.isfinite([sample.simulation_time_s, sample.rpy[2], command]).all():
            raise ValueError('invalid measured turn reference')
        super().update(sample, command, False)
        bound = abs(command)
        delta = np.sign(command)*np.clip(bound+6.*self.error*np.sign(command),
                                          -.5*bound, 1.65*bound)
        desired = sample.desired_rpy.copy()
        desired[2] = residual.wrap(desired[2]+.12*delta)
        axis = Rotation.from_euler('xyz',sample.rpy).inv().apply([0.,0.,1.])
        return replace(sample,desired_rpy=desired,
                       desired_angular_velocity_body=sample.desired_angular_velocity_body+delta*axis)

    def stopping_heading(self, yaw):
        """Use the last attained rotation to budget a short stopping arc."""
        self.release_yaw = float(yaw)
        if len(self.history)<2:
            self.history.clear()
            self.previous_rate = self.error = 0.
            return float(yaw)
        command = self.previous_rate
        measured = residual.wrap(super().stopping_heading(yaw)-yaw)
        # End of propulsion: decay the latest requested and measured rates to
        # zero over the 0.24 s preview. Keep the old 15 mrad angular bound.
        advance = np.clip(.06*command+.6*measured,-.015,.015)
        return residual.wrap(yaw+advance)


def loaded_heading(release, target, current, last_turn=0.):
    """Reset the short coast arc if the support moved backwards before landing."""
    if release is None or target is None:
        return target
    if not np.isfinite([release, target, current, last_turn]).all():
        raise ValueError("invalid pivot brake heading")
    arc = residual.wrap(target-release)
    motion = residual.wrap(current-release)
    # A support hold can invalidate the velocity estimate. In that case
    # leave the coast at zero. The last requested direction still tells
    # whether a measured displacement was a recoil or forward travel.
    direction = arc if abs(arc)>1.e-10 else last_turn
    if motion*direction >= 0.:
        return target
    # Double the observed reversal for a half-gain stance response. Keep
    # the original arc limit even with a large handover error.
    return residual.wrap(release+np.clip(arc-2.*motion, -.015, .015))


def damp_center(sample, error, velocity, fraction):
    """Fade from rotation about the original center to damping the actual COM."""
    f = np.clip(fraction,0.,1.)
    kp, kd = 2.5+4.5*f, .35+1.55*f
    correction = -kp*error-kd*velocity
    cap = .035+.075*f
    correction *= min(1.,cap/max(1.e-9,np.linalg.norm(correction)))
    position = sample.desired_com_position.copy()
    speed = sample.desired_com_velocity.copy()
    position[:2] += .12*correction
    speed[:2] += correction
    return replace(sample,desired_com_position=position,desired_com_velocity=speed)


def support_force(loads, swing, error, velocity):
    """Loaded-only reaction. Retain the 5 N reserve and 0.25 force fraction."""
    # With a ~19 kg assembly, 67 ms response time gives ~4.2 kN/m.
    # Replace the old 90 ms gains, never stack a second horizontal budget.
    return residual.support_force(loads,swing,(4200./2350.)*error,(320./200.)*velocity)


def restraint(weight, velocity, shift, fraction):
    """Velocity damper plus a spring anchored at the actual zero command."""
    if not all(np.isfinite(a).all() for a in (weight, velocity, shift, fraction)):
        raise ValueError('nonfinite loaded pivot')
    # The 19 kg assembly moving at 0.1 m/s needs ~19 N to dissipate its
    # momentum in 100 ms. Allocate at most 12% of each measured reserve.
    vector=230.*velocity+1250.*shift
    scale=min(.12/max(np.linalg.norm(vector),1.e-9),1./max(1.,weight.sum()))
    return weight[:,None]*np.clip(fraction,0.,1.)*scale*vector


def centered_return(base):
    """Release the last loaded foot offset and horizontal spring together.

    The parent keeps the physical contact guard, rotational damping and
    measured Stand test. Its first hold step used to discard both offsets in
    10 ms. Ease them out over 80 ms, inside the existing 12-tick observation
    window. Recompute force from current loads instead of storing a torque.
    """
    if __package__:
        from .go2_compound_finish import LoadedFinish, _ease
        from .go2_repair_finish import _reaction_torque
    else:
        from go2_compound_finish import LoadedFinish, _ease
        from go2_repair_finish import _reaction_torque

    class Centered(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.landed_offset = None
            self.hold_ticks = 0
            self.release_yaw = None
            self.last_turn = 0.

        def _begin(self, s, tau):
            if self.release_yaw is not None:
                current = float(s.rpy[0, 2])
                requested = self.stop_yaw
                self.stop_yaw = loaded_heading(self.release_yaw, requested, current, self.last_turn)
                if getattr(self, 'turn_log', None) is not None:
                    self.turn_log.append([self.release_yaw, requested, current, self.stop_yaw, self.last_turn])
            super()._begin(s, tau)

        def _center(self, s):
            f = support_force(s.loads[0], self.leg, s.pos[0, :2]-self.request_xy,
                              s.world_velocity[0, :2])
            q = s.q[0, repair.ORDER].reshape(4, 3)
            change = _reaction_torque(q, s.rot[0].apply(f))/self.kp
            return change*(.06/np.maximum(.06, abs(change).max(axis=1, keepdims=True)))

        def _place(self, s):
            goal = LoadedFinish._place(self, s)
            if not self.age:
                return goal
            # Never carry the swing trajectory, preload transfer, or angular
            # damper into the next phase. Only a settled footprint is valid.
            if len(self.done) == 4 and self.leg is None:
                self.landed_offset = np.clip(goal-self.stand, -.015, .015)
            return goal+_ease(self.age/6.)*self._center(s)

        def command(self, s, tau):
            goal = super().command(s, tau)
            if (not self.hold or self.fault or self.landed_offset is None
                    or self.hold_ticks >= 8 or np.min(s.loads) <= 5.):
                return goal
            weight = 1.-_ease(self.hold_ticks/8.)
            self.hold_ticks += 1
            offset = self.landed_offset+self._center(s)
            offset *= .06/np.maximum(.06, abs(offset).max(axis=1, keepdims=True))
            return goal+weight*offset.ravel()

    return Centered


def turn_class(base, unloaded):
    class Turn(residual.landing_class(base, unloaded, 'anticipate')):
        def clear(self):
            self.release_yaw = None
            self.last_turn = 0.
            super().clear()

        def restore(self):
            if getattr(self,'damper_owner',None) is not None:
                self.damper_owner._stance_damping_reference=self.original_damper
                self.damper_owner=None
            super().restore()

        def drive(self,mpc,arm_home,moving):
            if self.request_xy is None:
                self.release_yaw = None
            claimed=super().drive(mpc,arm_home,moving)
            if self.start_xy is None:
                self.last_turn = 0.
            elif moving and self.request_xy is None:
                self.last_turn = float(mpc._command_shaper.target.yaw_rate)
            # The MPC hold/recovery pathway can reset the yaw-rate integrator
            # between withdrawal and receipt. Retain only its release bearing.
            if self.request_xy is not None and self.release_yaw is None:
                self.release_yaw = getattr(self.yaw_loop, 'release_yaw', None)
            if self.owner is mpc and getattr(self,'damper_owner',None) is None:
                self.original_damper=mpc._stance_damping_reference
                self.damper_owner=mpc
                mpc._stance_damping_reference=self.damping
            return claimed

        def damping(self,sample,jacobians,**kwargs):
            # The original controller includes this auxiliary term when
            # computing its MPPI motor limits and final clip/filter stages.
            reference=self.original_damper(sample,jacobians,**kwargs)
            c=self.owner
            gait=c._contact_gait
            if (c.fault_reason or c._walking_recovery or getattr(gait,'posture_hold',False)
                    or self.blocked or self.request!='brake' or self.phase!='mpc'):
                return reference
            rate=abs(c._command_shaper.target.yaw_rate)
            f=1. if self.request_xy is not None else np.clip(3.*(1.-rate/max(self.peak,1.e-6)),0.,1.)
            if f==0.:
                return reference
            bearing=gait.confirmed & ~gait.search & (sample.contacts[:,0]==1.)
            weight=np.where(bearing,np.maximum(gait.observed_normal-5.,0.)*gait.load,0.)
            if (weight>0.).sum()<2:
                return reference
            velocity=c._base_velocity_world[:2]
            shift=np.zeros(2) if self.request_xy is None else c._bridge.last_q[:2]-self.request_xy
            force=restraint(weight,velocity,shift,f)
            extra=np.einsum('ijk,ij->ik',jacobians[:,:2,:],force)
            extra*=min(1.,2.5/max(abs(extra).max(),1.e-9))
            if getattr(self,'audit',None) is not None:
                self.capture.append(np.r_[self.audit.tick,f,weight,velocity,shift,force.ravel(),extra.ravel()])
            return reference+extra.ravel()

        def reference(self, sample):
            c = self.owner
            result = self.original_reference(sample)
            if (c._walking_recovery or getattr(c._contact_gait,'posture_hold',False)
                    or c.fault_reason or c._contact_gait.blocked):
                self.yaw_loop = SlowTurn()
                return result
            p = c._bridge.last_q[:2]
            if self.request_xy is None:
                if c._settling:
                    return result
                if not isinstance(self.yaw_loop,SlowTurn):
                    self.yaw_loop = SlowTurn()
                result = self.yaw_loop.update(result,c._cmd.yaw_rate,True)
                requested = abs(c._command_shaper.target.yaw_rate)
                self.peak = max(self.peak,requested)
                f = float(np.clip(3.*(1.-requested/max(1.e-6,self.peak)),0.,1.))
                # Do not accelerate back toward a remote origin as the Pilot
                # tapers speed. At zero the measured stop point becomes fixed.
                delta = (p-self.start_xy)*(1.-.9*f)
            else:
                delta, f = p-self.request_xy, 1.
            return damp_center(result,delta,c._base_velocity_world[:2],f)

        def complete(self,mpc,arm_home,moving):
            old = self.transition
            if old.age==-1:
                # Only after the parent has verified all four physical loads,
                # confirmed contacts and the normal MPC to_stand transition.
                landing = centered_return(type(old))
                self.transition = landing(self.ref,unloaded[repair.ORDER],dict(mode='guard',damp=2.))
                self.transition.request_xy = old.request_xy
                self.transition.stop_yaw = old.stop_yaw
                self.transition.release_yaw = (self.release_yaw if self.release_yaw is not None
                                                else getattr(self.yaw_loop, 'release_yaw', None))
                self.transition.turn_log = getattr(self, 'turn_log', None)
                self.transition.last_turn = self.last_turn
            return super().complete(mpc,arm_home,moving)
    return Turn


def automatic_pivot(robot, floor, indices, *, source=Path('/trial/d100')):
    """Research-only factory. The original automatic request guard owns entry."""
    from elesim_sim.robot.go2.home_gait import controller, entry_steps, equations
    path = source/'pivot_015_short.npz'
    if sha256(path.read_bytes()).hexdigest()!=repair.SHORT_HASH:
        raise ValueError('changed automatic pivot profile')
    cls = repair.gait_class(controller.HomeGait,entry_steps.EntrySteps,equations.PivotSteps,
                            equations.STAND_Q,controller.Go2Command)
    guarded = guard_class(cls,controller.Go2Command)
    gait = turn_class(guarded,equations.STAND_Q)(robot,floor,indices)
    with np.load(path,allow_pickle=False) as z:
        gait.short = z['params']
    gait.warm_pivot()
    return gait


class Trial(replay.PivotBench):
    def __init__(self,source,measured=None):
        super().__init__(source,measured)
        start = perf_counter()
        self.fixed = automatic_pivot(self.robot,self.ab.trial_floor,self.mpc._leg_dof_idxs,source=source)
        self.preparation_ms = 1000*(perf_counter()-start)
        for name in ('go2_repair_pivot_residual.py','go2_repair_pivot_cancel.py',
                     'go2_compound_finish.py','go2_repair_finish.py',Path(__file__).name):
            self.pins[name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        self.pins['strategy'] = 'angular'

    def run(self,path,seed,dest,args):
        self.fixed.audit=self.audit
        self.fixed.capture=[]
        self.fixed.turn_log=[]
        super().run(path,seed,dest,args)
        audit=np.asarray(self.fixed.capture,dtype=float).reshape(-1,30)
        data=BytesIO()
        np.save(data,audit,allow_pickle=False)
        with ZipFile(dest,'a') as archive:
            archive.writestr('pivot_damping.npy',data.getvalue())
            data=BytesIO()
            np.save(data,np.asarray(self.fixed.turn_log, dtype=float).reshape(-1,5),allow_pickle=False)
            archive.writestr('pivot_heading.npy',data.getvalue())


GROUPS = dict(dev2=(817,1.,(42,43,44)),novel1=(809,1.035,(45,46)),novel2=(825,.965,(45,46)))


def schedule(cases):
    if not cases or len(set(cases))!=len(cases):
        raise ValueError('expected distinct schedules')
    rows = []
    for case in cases:
        name, value = case.split(':')
        if name not in GROUPS:
            raise ValueError('unknown fixture')
        motion, mu, allowed = GROUPS[name]
        seed = int(value)
        if seed not in allowed or str(seed)!=value:
            raise ValueError('unregistered seed')
        rows.append((name,seed,motion,mu))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',required=True)
    p.add_argument('--source',type=Path,default=Path('/trial/d100'))
    p.add_argument('--out',type=Path,default=Path('/out'))
    p.add_argument('--film',action='store_true')
    selector = p.add_mutually_exclusive_group()
    selector.add_argument('--seeds',default='42')
    selector.add_argument('--cases',help='dev2:42,novel1:45,novel2:45')
    args = p.parse_args()
    if not args.tag.isalnum():
        p.error('invalid tag')
    cases = schedule(args.cases.split(',') if args.cases else
                     ['dev2:'+s for s in args.seeds.split(',')])
    args.out.mkdir(parents=True,exist_ok=True)
    bench = Trial(args.source)
    for name,seed,args.motion,args.mu in cases:
        dest = args.out/f'pivot-{args.tag}_{name}-{seed}-handoff.npz'
        if dest.exists() or dest.with_suffix('.partial').exists():
            raise ValueError('fresh tag required')
        try:
            bench.run('handoff',seed,dest,args)
        finally:
            bench.fixed.restore()


if __name__=='__main__':
    main()
