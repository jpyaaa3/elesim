"""Isolate the MPC rotation that follows a successful automatic Home brake.

Use the same measured footprint as the arriving gait for subsequent swing
targets. Keep MPC scheduling, preview, projection, contact guards and solver.
Only a stationary, supported four-foot return can request the loaded pose.
This branch is separate from the replay and its baseline controller.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import go2_repair_pivot as replay
    from . import go2_repair_pivot_control as repair
else:
    import go2_repair_pivot as replay
    import go2_repair_pivot_control as repair


def supported_target(ref, unloaded, mpc):
    stance = mpc._contact_gait
    if (mpc.fault_reason or mpc._walking_recovery or stance.blocked
            or not np.all(stance.confirmed) or not np.all(stance.observed_normal>5.)
            or not np.isfinite(stance.observed_normal).all()):
        return None
    # Preserve the preload encoded in the measured 90 N m/rad Home reference
    # when using MPC's stand servo rather than changing the loaded joints.
    factor = ref['kp']/mpc._config.stand_kp
    target = (ref['joints']+(unloaded-ref['joints'])*factor)[repair.ORDER]
    if (not np.isfinite(target).all() or np.any(target<mpc._foot_lower.ravel())
            or np.any(target>mpc._foot_upper.ravel())):
        return None
    return target


def residual_class(base, unloaded):
    class Residual(base):
        def unbind(self):
            if getattr(self,'offset_owner',None) is not None:
                self.offset_owner._nominal_foot_offsets_body = self.original_offsets
                self.offset_owner = None

        def clear(self):
            self.unbind()
            super().clear()
            self.offset_owner = None
            self.home_applied = False

        def drive(self, mpc, arm_home, moving):
            target = mpc._command_shaper.target
            yaw_only = abs(target.vx)+abs(target.vy)<1.e-6 and abs(target.yaw_rate)<=.150001
            eligible = (arm_home and self.pivot_segment and not self.blocked
                        and self.phase=='mpc' and self.request=='brake' and self.reason=='stand'
                        and yaw_only and not mpc.fault_reason)
            if not eligible:
                self.unbind()
            elif self.offset_owner is None and abs(target.yaw_rate)>1.e-6:
                self.offset_owner = mpc
                self.original_offsets = mpc._nominal_foot_offsets_body
                fresh = self.original_offsets.copy()
                fresh[:,:2] = self.ref['feet'][:,:2]
                mpc._nominal_foot_offsets_body = fresh
                print('[home-residual] loaded footprint', flush=True)
            if (self.offset_owner is mpc and not moving and mpc._pose_stage=='to_stand'
                    and not self.home_applied and mpc._stand_check_started is None):
                cmd = supported_target(self.ref, unloaded, mpc)
                if cmd is not None:
                    self.home_applied = True
                    mpc._pose_transition.begin(mpc._pose_transition._current,cmd)
                    mpc._standing_q = cmd
                    print('[home-residual] supported transition', flush=True)
            return super().drive(mpc, arm_home, moving)
    return Residual


def feedback(sample, delta, velocity, stopping, slowdown=0.):
    """Reference correction only. The solver still owns the feasible wrench."""
    kp, kd, cap = (6.,1.15,.11) if stopping else (2.5,.35,.035)
    if not stopping and slowdown:
        # As the requested turn slows, damp XY motion before the first
        # unloading event after zero. Keep the original center through zero.
        fraction = float(np.clip(slowdown,0.,1.))
        kd += .80*fraction
        cap += .075*fraction
    correction = -kp*delta-kd*velocity
    correction *= min(1., cap/max(np.linalg.norm(correction), 1.e-9))
    position, speed = sample.desired_com_position.copy(), sample.desired_com_velocity.copy()
    position[:2] += .12*correction
    speed[:2] += correction
    return replace(sample, desired_com_position=position, desired_com_velocity=speed)


def wrap(angle):
    return float(np.arctan2(np.sin(angle),np.cos(angle)))


class YawTracking:
    """Close the unloaded heading channel through MPPI's yaw-rate reference.

    Only the inner reference changes. Velocity shaping, swing predictions,
    safety holds, the MPPI cost and support constraints stay in control.
    The integral is bounded to 32 mrad and is discarded at the brake.
    """

    def __init__(self, gain=5.):
        if gain not in (5.,6.):
            raise ValueError('unregistered yaw feedback gain')
        self.gain = gain
        self.history = deque(maxlen=32)
        self.error = 0.
        self.previous_rate = 0.

    def update(self, sample, command, allowed):
        t, yaw = float(sample.simulation_time_s), float(sample.rpy[2])
        if self.history:
            age = t-self.history[-1][0]
            if 0. < age <= .06 and self.previous_rate*command>0.:
                requested = .5*(command+self.previous_rate)*age
                traveled = wrap(yaw-self.history[-1][1])
                self.error = float(np.clip(self.error+requested-traveled,-.032,.032))
            else:
                self.history.clear()
                self.error = 0.
        self.previous_rate = command
        self.history.append((t,yaw))
        while t-self.history[0][0]>.20:
            self.history.popleft()
        if not allowed or abs(command)<1e-6:
            return sample
        direction = np.sign(command)
        delta = direction*np.clip(self.gain*self.error*direction, -abs(command), 1.25*abs(command))
        rpy = sample.desired_rpy.copy()
        rpy[2] = wrap(rpy[2]+.12*delta)
        axis = Rotation.from_euler('xyz',sample.rpy).inv().apply([0.,0.,1.])
        return replace(sample, desired_rpy=rpy,
                       desired_angular_velocity_body=sample.desired_angular_velocity_body+delta*axis)

    def stopping_heading(self, yaw):
        # The measured rate just before a zero command determines the small
        # coast angle. Never keep driving toward an obsolete integrated target.
        advance = 0.
        if len(self.history)>1:
            dt = self.history[-1][0]-self.history[0][0]
            rate = wrap(self.history[-1][1]-self.history[0][1])/dt
            sign = np.sign(self.previous_rate)
            advance = sign*.10*np.clip(sign*rate,0.,.15)
        self.history.clear()
        self.previous_rate = self.error = 0.
        return wrap(yaw+advance)


def support_force(loads, swing, error, velocity):
    """Correct measured body displacement through loaded contacts only.

    With the ~19 kg assembly a 90 ms response gives m/t² around 2350
    N/m. The joint servos provide part of the damping. Retain the existing
    one-quarter load budget for the entire horizontal correction.
    """
    available = np.maximum(0.,np.asarray(loads)-5.)
    if swing is not None:
        available[swing] = 0.
    total = available.sum()
    desired = 2350.*np.asarray(error)+200.*np.asarray(velocity)
    fraction = min(.25/max(np.linalg.norm(desired),1e-8),1./max(total,1.))
    force = np.zeros((4,3))
    force[:,:2] = (available*fraction)[:,None]*desired
    return force


def turn_candidates(points, bases, remaining, error, speed):
    """Lead new swing candidates around the predicted body center.

    The controller still latches each actual target at liftoff after its
    ordinary workspace and stance-end checks. No planted target is moved.
    """
    if error*speed<=0. or bases is None:
        return points
    arm = points[:,:2]-bases[:,0,:2]
    tangent = np.column_stack((-arm[:,1],arm[:,0]))
    angle = np.clip(.75*error,-.024,.024)
    delta = (np.cos(angle)-1.)*arm+np.sin(angle)*tangent
    magnitude = np.linalg.norm(delta,axis=1)
    scale = np.minimum(1.,.006/np.maximum(1.e-9,magnitude))
    result = points.copy()
    result[:,:2] += delta*(scale*(np.asarray(remaining)>0.))[:,None]
    return result


def landing_class(base, unloaded, strategy):
    """Keep the MPPI footprint until its confirmed four-foot brake has landed.

    Anchor the *last* four swing goals at the release. Long rear contacts
    throughout the MPC turn moved both support diagonals behind the COM.
    """
    if __package__:
        from .go2_compound_finish import LoadedFinish, _ease
        from .go2_repair_finish import RepairFinish, _reaction_torque
    else:
        from go2_compound_finish import LoadedFinish, _ease
        from go2_repair_finish import RepairFinish, _reaction_torque
    anticipate = strategy in ('anticipate','stride')
    gain = 6. if strategy in ('rate','settle') or anticipate else 5.

    class Return(RepairFinish):
        def _begin(self, s, tau):
            super()._begin(s, tau)
            shift = self.request_xy-self.origin[:2]
            shift *= min(1.,.022/max(np.linalg.norm(shift),1e-9))
            self.targets[:,:2] += self.origin[:2]+shift-self.center[:2]
            self.center[:2] = self.origin[:2]+shift
            if self.stop_yaw is not None:
                self.level[2] += np.clip(wrap(self.stop_yaw-self.level[2]),-.035,.035)
                self.targets = self.center+Rotation.from_euler('xyz',self.level).apply(self.ref['feet'])

        def _place(self, s):
            if strategy!='settle' and not anticipate:
                return super()._place(s)
            # Start from the same placement trajectory. Replace the old
            # derivative-only correction rather than stacking force budgets.
            goal = LoadedFinish._place(self,s)
            if not self.age:
                return goal
            force = support_force(s.loads[0],self.leg,s.pos[0,:2]-self.request_xy,
                                  s.world_velocity[0,:2])
            q = s.q[0,repair.ORDER].reshape(4,3)
            correction = _reaction_torque(q,s.rot[0].apply(force))/self.kp
            correction *= .06/np.maximum(.06,abs(correction).max(axis=1,keepdims=True))
            return goal+_ease(self.age/6.)*correction

    class Landing(base):
        def restore(self):
            if getattr(self,'owner',None) is not None:
                self.owner._walking_reference = self.original_reference
                if strategy=='stride':
                    self.owner._predict_touchdowns = self.original_footprints
                self.owner = None

        def clear(self):
            self.restore()
            super().clear()
            self.owner = self.transition = self.start_xy = self.request_xy = None
            self.finished = False
            self.yaw_loop = self.stop_yaw = None
            self.peak = 0.

        def footprints(self, base, rotation, velocity, desired, command, yaw_rate, remaining,
                       duration, **options):
            result = self.original_footprints(base,rotation,velocity,desired,command,
                                              yaw_rate,remaining,duration,**options)
            c = self.owner
            if (self.yaw_loop is None or self.request_xy is not None or c._settling
                    or c._walking_recovery or c._contact_gait.blocked or c.fault_reason
                    or getattr(c._contact_gait,'posture_hold',False)):
                return result
            points,bases,rotations = result
            return turn_candidates(points,bases,remaining,self.yaw_loop.error,yaw_rate),bases,rotations

        def reference(self, sample):
            result = self.original_reference(sample)
            c = self.owner
            if (c._walking_recovery or getattr(c._contact_gait,'posture_hold',False)
                    or c.fault_reason):
                if self.yaw_loop is not None:
                    self.yaw_loop = YawTracking(gain)
                return result
            if self.yaw_loop is not None and self.request_xy is None and not c._settling:
                result = self.yaw_loop.update(result,c._cmd.yaw_rate,not c._contact_gait.blocked)
            if c._contact_gait.blocked:
                return result
            delta = c._bridge.last_q[:2]-(self.start_xy if self.request_xy is None else self.request_xy)
            slowdown = 0.
            if anticipate and self.request_xy is None:
                requested = abs(c._command_shaper.target.yaw_rate)
                self.peak = max(self.peak,requested)
                slowdown = 3.*(1.-requested/max(1e-6,self.peak))
            return feedback(result, delta, c._base_velocity_world[:2], self.request_xy is not None,slowdown)

        def complete(self, mpc, arm_home, moving):
            landing = self.transition
            if not arm_home or mpc.fault_reason or moving or self.request!='brake' or landing.age>=150:
                raise ValueError('residual stop withdrawn or timed out')
            sample = self.sample()
            if (abs(sample.rpy[0,:2]).max()>.17 or sample.pos[0,2]<.20 or
                    np.linalg.norm(sample.pos[0,:2]-self.request_xy)>.05):
                raise ValueError('residual stop left envelope')
            self.quiet = self.quiet+1 if landing.hold and self.in_stand(sample) else 0
            if self.quiet>=12:
                self.finished = True
                self.transition = None
                self.handoff(mpc,'stand')
                return False
            cmd = landing.command(sample,self.tau)
            if cmd is None or landing.fault or not np.isfinite(cmd).all():
                raise ValueError(landing.fault or 'residual placement unavailable')
            q, dq = sample.q[0,repair.ORDER], sample.dq[0,repair.ORDER]
            kp, kd = self.ref['kp'][repair.ORDER], self.ref['kd'][repair.ORDER]
            tau = np.clip(kp*(cmd-q)-kd*dq,np.clip(23.5*(-1-dq/30),-23.5,0),
                          np.clip(23.5*(1-dq/30),0,23.5))
            target = q+(tau+kd*dq)/kp
            if np.any(target<mpc._foot_lower.ravel()) or np.any(target>mpc._foot_upper.ravel()):
                raise ValueError('residual command exceeds joint limits')
            self.robot.control_dofs_position(target,dofs_idx_local=self.indices)
            self.tick += 1
            return True

        def drive(self, mpc, arm_home, moving):
            if self.transition is not None:
                try:
                    return self.complete(mpc,arm_home,moving)
                except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                    self.transition = None
                    self.handoff(mpc,str(exc))
                    return False
            target = mpc._command_shaper.target
            eligible = (self.pivot_segment and not self.finished and not self.blocked
                        and arm_home and not mpc.fault_reason and self.reason=='stand'
                        and self.request=='brake' and self.phase=='mpc'
                        and abs(target.vx)+abs(target.vy)<1.e-6 and abs(target.yaw_rate)<=.150001)
            if not eligible:
                self.restore()
                self.start_xy = self.request_xy = None
                self.yaw_loop = self.stop_yaw = None
                self.peak = 0.
            elif moving and abs(target.yaw_rate)>1.e-6 and self.start_xy is None:
                self.start_xy = self.sample().pos[0,:2].copy()
                if strategy in ('anchor','yaw','rate','settle') or anticipate:
                    self.owner = mpc
                    self.original_reference = mpc._walking_reference
                    mpc._walking_reference = self.reference
                    if strategy=='stride':
                        self.original_footprints = mpc._predict_touchdowns
                        mpc._predict_touchdowns = self.footprints
                    if strategy in ('yaw','rate','settle') or anticipate:
                        self.yaw_loop = YawTracking(gain)
            elif self.start_xy is not None and not moving:
                if self.request_xy is None:
                    state = self.sample()
                    self.request_xy = state.pos[0,:2].copy()
                    if self.yaw_loop is not None:
                        self.stop_yaw = self.yaw_loop.stopping_heading(state.rpy[0,2])
                if (mpc._pose_stage=='to_stand' and mpc._stand_check_started is None
                        and supported_target(self.ref,unloaded,mpc) is not None):
                    normal = mpc._normal_contact_forces()
                    if np.all(normal>5.) and np.isfinite(normal).all():
                        self.restore()
                        self.solved_loads = normal[None]
                        s = self.sample()
                        order = repair.ORDER
                        q, dq = s.q[0,order], s.dq[0,order]
                        tau = mpc._config.stand_kp*(mpc._pose_transition._current-q)-mpc._config.stand_kv*dq
                        self.tau = tau[np.argsort(order)]
                        self.robot.set_dofs_kp(self.ref['kp'][order],dofs_idx_local=self.indices)
                        self.robot.set_dofs_kv(self.ref['kd'][order],dofs_idx_local=self.indices)
                        self.transition = Return(self.ref,unloaded[order],'guard')
                        self.transition.request_xy = self.request_xy
                        self.transition.stop_yaw = self.stop_yaw
                        self.quiet = 0
                        self.phase = 'brake'
                        print('[home-residual] measured transfer',strategy,normal.round(1),flush=True)
                        return self.drive(mpc,arm_home,moving)
            return super().drive(mpc,arm_home,moving)
    return Landing


def residual_pivot(robot, floor, indices, *, source=Path('/trial/d100'), strategy='footprint'):
    from elesim_sim.robot.go2.home_gait import controller, entry_steps, equations

    profile = source/'pivot_015_short.npz'
    if sha256(profile.read_bytes()).hexdigest()!=repair.SHORT_HASH:
        raise ValueError('wrong slow pivot profile')
    cls = repair.gait_class(controller.HomeGait, entry_steps.EntrySteps,
                            equations.PivotSteps, equations.STAND_Q, controller.Go2Command)
    if strategy in ('anticipate','stride'):
        if __package__:
            from .go2_repair_pivot_cancel import guard_class
        else:
            from go2_repair_pivot_cancel import guard_class
        cls = guard_class(cls,controller.Go2Command)
    factory = (residual_class(cls, equations.STAND_Q) if strategy=='footprint'
               else landing_class(cls, equations.STAND_Q, strategy))
    pivot = factory(robot, floor, indices)
    with np.load(profile, allow_pickle=False) as z:
        pivot.short = z['params']
    pivot.warm_pivot()
    return pivot


class Trial(replay.PivotBench):
    def __init__(self, source):
        super().__init__(source)
        self.pins[Path(__file__).name] = sha256(Path(__file__).read_bytes()).hexdigest()
        for filename in ('go2_compound_finish.py','go2_repair_finish.py'):
            self.pins[filename] = sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('/out'))
    ap.add_argument('--source', type=Path, default=Path('/trial/d100'))
    ap.add_argument('--seeds', default='42')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--strategies',nargs='+',
                    choices=('footprint','return','anchor','yaw','rate','settle','anticipate','stride'),
                    default=['footprint'])
    ap.add_argument('--film', action='store_true')
    ap.set_defaults(mu=1., motion=817)
    args = ap.parse_args()
    if not args.tag.isalnum():
        ap.error('invalid tag')
    args.out.mkdir(parents=True,exist_ok=True)
    bench = Trial(args.source)
    for strategy in args.strategies:
        if strategy in ('anticipate','stride'):
            name = 'go2_repair_pivot_cancel.py'
            bench.pins[name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        bench.fixed = residual_pivot(bench.robot,bench.ab.trial_floor,bench.mpc._leg_dof_idxs,
                                     source=args.source,strategy=strategy)
        bench.pins['strategy'] = strategy
        tag = args.tag if strategy=='footprint' else args.tag+'_'+strategy
        for seed in map(int,args.seeds.split(',')):
            path = args.out/f'pivot-{tag}-{seed}-handoff.npz'
            if path.exists():
                raise ValueError('use a fresh tag')
            bench.run('handoff',seed,path,args)
        if hasattr(bench.fixed,'restore'):
            bench.fixed.restore()


if __name__=='__main__':
    main()
