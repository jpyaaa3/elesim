"""Single-writer live handovers in the offline WQ/SE experiment only.

A solver packet belongs to one physical tick. Contact confirmations, the last
motor effort and the actor's five frames are the only transferable history.
"""
from copy import copy

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.controller import HomeGait, Sample
from elesim_sim.robot.go2.home_gait.equations import JOINT_ORDER, LEG_ORDER, STAND_Q, leg_angles
from elesim_sim.robot.go2.home_gait.transfer import MovingTransfer
from elesim_sim.robot.go2.locomotion.types import Go2Command

if __package__:
    from .go2_repair_finish import RepairFinish
else:
    from go2_repair_finish import RepairFinish

OUTSIDE = ('outside', 'catch', 'wrench')
REPAIRS = ('repair', 'shadow', 'retained', 'loaded', 'turn', *OUTSIDE)


def sample_packet(gait, state, loads):
    """Match HomeGait.sample in the authored frame, using MPC's owned packet."""
    pos, quat, vel, ang = state.base_fields(gait.robot)
    # MPC stores authored sensor readings in float64. HomeGait forms dq*.05
    # in Genesis' native type *before* casting the actor frame to float32.
    # A one-ULP difference there changes the next stochastic MPPI rollout.
    dtype = getattr(gait, 'sensor_dtype', state.position.dtype)
    pos, quat, vel, ang = (v.astype(dtype, copy=False) for v in (pos, quat, vel, ang))
    legs = np.asarray(gait.indices)[JOINT_ORDER]
    feet = np.asarray(gait.foot_ids)
    q, dq = (v[legs].astype(dtype, copy=False) for v in (state.position, state.velocity))
    if (loads is None or not np.isfinite(loads).all() or not all(np.isfinite(a).all()
            for a in (pos, quat, vel, ang, q, dq, state.pos[feet], state.quat[feet]))):
        raise ValueError('nonfinite gait feedback')
    rot = Rotation.from_quat(quat[[1, 2, 3, 0]][None]).inv()
    foot_rot = Rotation.from_quat(state.quat[feet][:, [1, 2, 3, 0]])
    at_sole = state.pos[feet] + foot_rot.apply([-.002, 0., 0.])
    return Sample(pos[None], rot, vel[None], rot.apply(ang[None]), q[None], dq[None],
                  at_sole[None], loads)


def set_intent(mpc, vector):
    """The installed image may predate the checkout's intent-preserving setter."""
    gait = mpc._home_gait
    if gait is not None:
        gait.transfer.command = Go2Command(*map(float, vector))
    mpc.set_planar_velocity(*vector)


class Intent:
    """Keep the original support and 50-tick command lease on repeated packets."""

    def __init__(self, retain=False):
        self.retain = retain
        self.owner_sign = 0.
        self.sequence = -1
        self.age = 0
        self.applied = np.zeros(3)
        self.expired = False

    def receive(self, sequence, vector):
        if sequence > self.sequence:
            self.sequence, self.age = sequence, 0
            self.applied = np.array(vector, dtype=float, copy=True)
            if self.applied.shape != (3,) or not np.isfinite(self.applied).all():
                raise ValueError('invalid teleop vector')
        self.age += 1
        self.expired = self.age > 50
        vector = np.zeros(3) if self.expired else self.applied
        x, y, yaw = vector
        if not vector.any():
            self.owner_sign = 0.
        elif self.retain and yaw and not y:
            # An MPPI-owned compound segment already supports straight travel.
            # Keep the same owner across yaw changes until release or reversal.
            self.owner_sign = np.sign(x)
        elif self.owner_sign != np.sign(x):
            self.owner_sign = 0.
        request = 'brake'
        if x and not y and not yaw and not self.owner_sign:
            request = 'forward' if x > 0. else 'backward'
        return vector, request


class SupportView:
    """Read the completed solve from the same packet used by both controllers."""

    def __init__(self, controller, state, require_bearing):
        self.controller = controller
        self.normal = (controller._normal_contact_forces(snapshot=state) if state is not None
                       else controller._normal_contact_forces())
        if require_bearing:
            confirmed = controller._contact_gait.confirmed.copy()
            for p in ([0, 3], [1, 2]):
                if self.normal[p].sum() <= .7*self.normal.sum():
                    confirmed[p] = False
            self.confirmed = confirmed
            self._contact_gait = self

    def _normal_contact_forces(self):
        return self.normal

    def __getattr__(self, name):
        return getattr(self.controller, name)


def predict_intent(predict):
    """Carry a newly requested turn through the outgoing actor's support wait."""
    def apply(gait, sample, command, right):
        if (getattr(gait, 'style', None) == 'turn' and gait.phase == 'travel'
                and gait.request == 'brake' and gait.transfer.wait > 0):
            yaw = gait.transfer.command.yaw_rate
            if yaw:
                command = command.copy()
                command[0, 2] = yaw
        return predict(gait, sample, command, right)
    return apply


class SupportedTransfer(MovingTransfer):
    """The incoming MPPI oscillator begins a full new support phase."""

    def __init__(self):
        super().__init__()
        self.age = np.zeros(4, dtype=int)
        self.deferred = 0
        self.prepared = False

    def enter(self, gait, mpc, req):
        if mpc._walking_recovery or mpc._settling:
            # A momentary refusal must not feed a neutral intent to a moving
            # controller. Recovery remains in charge of the same raw command.
            self.wait = 0
            return True
        style = getattr(gait, 'style', None)
        view = SupportView(mpc, gait.snapshot, style in ('loaded', 'turn', *OUTSIDE))
        accepted = super().enter(gait, view, req)
        if gait.phase == 'travel':
            self.age.fill(0)
            # CTS manual straight is pure force control. Prepare the passive
            # position gains here and pay their cost on this lighter tick.
            # Damping remains at joint_damping throughout CTS travel.
            if style in REPAIRS:
                gait.robot.set_dofs_kp(np.zeros(12), dofs_idx_local=gait.indices)
                gait.robot.set_dofs_kv(np.zeros(12), dofs_idx_local=gait.indices)
                self.prepared = True
        return accepted

    def exit(self, gait, mpc, sample):
        self.age = np.where(sample.loads[0] > 5., self.age+1, 0)
        cmd = self.command
        sign = 1 if gait.mode == 'forward' else -1
        turn = (gait.request == 'brake' and gait.segment == 'teleop-brake'
                and abs(cmd.vx-sign*.8) <= 1.e-6 and not cmd.vy
                and abs(abs(cmd.yaw_rate)-.8) <= 1.e-6)
        style = getattr(gait, 'style', None)
        view = SupportView(mpc, gait.snapshot, False)
        if turn and self.wait < 28 and style in OUTSIDE:
            # The reverse turn can arrive on a trailing inner forefoot.
            # It has no travel for another complete MPPI support phase.
            outside = [0, 3] if cmd.yaw_rate < 0 else [1, 2]
            if sign < 0 and view.normal[outside].sum() <= .7*view.normal.sum():
                self.load.append(view.normal.copy())
                self.wait += 1
                self.deferred += 1
                return None
        elif turn and self.wait < 28 and style != 'loaded':
            # Never relabel the trailing half of an old diagonal as touchdown.
            # This is an extra veto. The unchanged MPPI acceptance still checks
            # all four force samples, bearing, height, direction and body tilt.
            loads = sample.loads[0]
            limit = .25 / (mpc._dt * mpc._config.gait_hz)
            if any(np.min(self.age[p]) > limit and loads[p].sum() > .7*loads.sum()
                   for p in ([0, 3], [1, 2])):
                self.load.append(view.normal.copy())
                self.wait += 1
                self.deferred += 1
                return None
        status = super().exit(gait, view, sample)
        if status is True:
            if self.prepared:
                # The actual damping left by CTS equals the all-free mask.
                # _torques sets the measured support mask before the next
                # physical step. Do not write an intermediate all-stance mask.
                mpc._swing_damping_mask = np.ones(4, dtype=bool)
                mpc._torque_mode_active = True
                self.prepared = False
            if style == 'turn':
                yaw = np.clip(sample.omega[0, 2]*np.sign(cmd.yaw_rate), 0., abs(cmd.yaw_rate))
                mpc._command_shaper.current = Go2Command(vx=cmd.vx, yaw_rate=np.sign(cmd.yaw_rate)*yaw)
            if style == 'wrench':
                # CTS has only the passive joint term. The incoming stance
                # leg adds motor damping on every substep. Preserve the last
                # net effort in the native, motor-limited MPPI entry blend.
                support = np.repeat(mpc._contact_gait.confirmed, 3)
                mpc._entry_effort += support*sample.dq[0, LEG_ORDER]*mpc._config.leg_kv_damping
        elif status is False and self.prepared and gait.request != gait.mode:
            gait.robot.set_dofs_kp(gait.ref['kp'][LEG_ORDER], dofs_idx_local=gait.indices)
            gait.robot.set_dofs_kv(gait.ref['kd'][LEG_ORDER], dofs_idx_local=gait.indices)
            self.prepared = False
        return status


class SharedGait(HomeGait):
    """Scope observation sharing to one call, even on handover failure."""

    def clear(self):
        super().clear()
        if getattr(self, 'repair', False):
            self.transfer = SupportedTransfer()
        self.snapshot = None
        self.sampled = None

    def sample(self):
        if self.snapshot is None:
            return super().sample()
        if self.sampled is None or self.sampled.loads is not self.solved_loads:
            self.sampled = sample_packet(self, self.snapshot, self.solved_loads)
        return self.sampled

    def step(self, mpc, state):
        self.snapshot = state
        try:
            if state is None:
                mpc.step()
            else:
                mpc.step(state)
        finally:
            self.snapshot = self.sampled = None


def equivalent_action(sample, effort):
    """Reconstruct the CTS action producing this measured leg-major MPPI effort."""
    q = sample.q[0, LEG_ORDER]
    dq = sample.dq[0, LEG_ORDER]
    return ((q + (effort + .5*dq)/20. - STAND_Q[LEG_ORDER])/.25)[None]


class TrailingStep:
    """Complete the outgoing diagonal's first step inside the CTS brake."""

    def __init__(self, ref):
        self.ref = ref
        self.age = -1
        self.bearing = np.zeros(2, dtype=int)

    def correct(self, sample, sign, elapsed, demand):
        local = sample.rot[0].apply(sample.feet[0]-sample.pos[0])
        if self.age < 0:
            if elapsed >= 10:
                return demand
            loads = sample.loads[0]
            for i, pair in enumerate(([0, 3], [1, 2])):
                planted = np.all(loads[pair] > 10.) and loads[pair].sum() > .7*loads.sum()
                self.bearing[i] = self.bearing[i]+1 if planted else 0
                if self.bearing[i] < 2:
                    continue
                moving = np.array([1, 2] if i == 0 else [0, 3])
                deficit = sign*(self.ref['feet'][moving, 0]-local[moving, 0])
                if deficit.max() < .080 or np.any(loads[moving] > 20.):
                    continue
                self.pair = moving
                self.origin = local.copy()
                self.target = local.copy()
                self.target[moving, 0] = self.ref['feet'][moving, 0]+sign*.045
                self.target[moving, 1] = .5*(local[moving, 1]+self.ref['feet'][moving, 1])
                self.floor = sample.feet[0, pair, 2].mean()
                self.fraction = np.clip(deficit/.12, 0., 1.)
                self.age = 0
                break
        if self.age < 0 or self.age >= 16:
            return demand
        def target(t):
            u = np.clip(t/14., 0., 1.)
            blend = np.clip((u-.08)/.84, 0., 1.)
            xy = self.origin+blend**2*(3.-2.*blend)*(self.target-self.origin)
            world = sample.rot.inv()[0].apply(xy)+sample.pos[0]
            world[:, 2] = self.floor+.032*np.sin(np.pi*u)**2
            return leg_angles(sample.rot[0].apply(world-sample.pos[0]))
        desired = target(self.age)
        rates = np.clip(100.*(target(self.age+1)-desired), -11., 11.)
        command = 44.*(desired-sample.q[0].reshape(3, 4).T)+1.35*(rates-sample.dq[0].reshape(3, 4).T)
        baseline = demand.reshape(3, 4).T.copy()
        weight = self.fraction*np.clip(min(self.age+1, 16-self.age)/3., 0., 1.)
        delta = command[self.pair]-baseline[self.pair]
        baseline[self.pair] += weight[:, None]*np.clip(delta, -10., 10.)
        self.age += 1
        return baseline.T.ravel()


class Release:
    """Prime a brake from measured force-control history without a second writer."""

    def __init__(self, gait, stand, variant, shadow):
        self.actor = copy(gait)
        self.actor.frames = np.zeros_like(gait.frames)
        self.actor.action = np.zeros_like(gait.action)
        self.finish = RepairFinish(gait.ref, stand, variant)
        self.shadow = shadow
        self.samples = 0
        self.elapsed = -1
        self.quiet = 0
        self.last = np.zeros(3)
        self.blend = MovingTransfer()
        self.phase = ''
        self.fault = ''
        self.stepper = TrailingStep(gait.ref) if getattr(gait, 'style', '') in ('catch', 'wrench') else None

    def observe(self, sample, command, effort):
        """Account for the previous issued effort in the next 50 Hz frame."""
        if self.shadow:
            from elesim_sim.robot.go2.home_gait import diagonal
            diagonal.predict(self.actor, sample, command[None], False)
        else:
            g = self.actor
            g.frames[:, :-1] = g.frames[:, 1:].copy()
            g.frames[:, -1] = np.column_stack((sample.omega*.25, sample.rot.apply([0, 0, -1]),
                command[None]*[2, 2, .25], (sample.q-STAND_Q)[:, LEG_ORDER],
                sample.dq[:, LEG_ORDER]*.05, g.action))
            g.action = equivalent_action(sample, effort)
        self.samples += 1

    def begin(self, gait, controller, last, sample):
        if (controller.fault_reason or controller._walking_recovery or controller._settling or
                controller.locomotion_stage != 'walk' or sample.pos[0, 2] < .20 or
                np.max(abs(sample.rpy[0, :2])) > .22 or np.max(sample.loads) <= 5.):
            return False
        if gait.phase == 'travel' and gait.transfer.previous is not None:
            self.actor.frames = gait.frames.copy()
            self.actor.action = gait.action.copy()
            self.blend.previous = gait.transfer.previous.copy()
        elif gait.phase == 'mpc' and self.samples >= 5 and controller._torque_mode_active:
            self.blend.previous = controller._tau_hold.copy()
            if getattr(gait, 'style', None) == 'wrench':
                stance = np.repeat(~controller._swing_damping_mask, 3)
                self.blend.previous -= stance*sample.dq[0, LEG_ORDER]*controller._config.leg_kv_damping
        else:
            return False
        self.blend.blend = 4
        self.last = last.copy()
        self.elapsed = 0
        self.phase = 'ramp'
        controller.set_command(Go2Command())
        # The next solve must start from the next actual support state.
        controller._prediction = None
        controller._set_stand_actuation()
        gait.robot.set_dofs_kp(gait.ref['kp'][LEG_ORDER], dofs_idx_local=gait.indices)
        gait.robot.set_dofs_kv(gait.ref['kd'][LEG_ORDER], dofs_idx_local=gait.indices)
        gait.phase = 'brake'
        return True

    def step(self, gait, controller, sample):
        from elesim_sim.robot.go2.home_gait import diagonal
        elapsed = self.elapsed
        actor = self.actor
        if not elapsed % 2 and self.finish.age < 0:
            command = self.last*self.finish.ramp_factor(elapsed)
            diagonal.predict(actor, sample, command[None], False)
        rates = sample.dq[0]
        demand = 20.*(actor.cts[0]-sample.q[0])-.5*rates
        if self.stepper is not None:
            demand = self.stepper.correct(sample, np.sign(self.last[0]), elapsed, demand)
        torque = np.clip(demand, np.clip(23.5*(-1.-rates/30.), -23.5, 0.),
                         np.clip(23.5*(1.-rates/30.), 0., 23.5))
        if not np.isfinite(torque).all():
            raise ValueError('invalid brake effort')
        # Three contacts alone can all trail the capture point. Keep the
        # zero-intent CTS brake active while residual speed exceeds the
        # position servo's capture distance over one 120 ms landing.
        ready = self.finish.age >= 0 or np.linalg.norm(sample.world_velocity[0, :2]) <= .20
        goal = self.finish.command(sample, torque) if elapsed >= 24 and ready else None
        if goal is None:
            effort = self.blend.effort(torque[LEG_ORDER], rates[LEG_ORDER])
            gait.robot.control_dofs_force(effort, dofs_idx_local=gait.indices)
        else:
            if not np.isfinite(goal).all():
                raise ValueError('invalid brake position')
            self.phase = self.finish.phase
            self.fault = self.finish.fault
            self.quiet = self.quiet+1 if self.finish.hold and gait.in_stand(sample) else 0
            if self.quiet >= 12 and not self.fault:
                # Adoption does not actuate. Write exactly one final position
                # here and resume the MPC hold on the following physics tick.
                controller.adopt_external_stand(goal)
                gait.phase = 'mpc'
                self.phase = 'adopted'
            gait.robot.control_dofs_position(goal, dofs_idx_local=gait.indices)
        self.elapsed += 1


class ManualControl:
    """No deployment hooks. The caller owns timing and the post-physics captures."""

    def __init__(self, mpc, gait, path, stand, brake):
        self.mpc = mpc
        self.gait = gait
        self.shared = path not in ('mpc', 'mixed')
        self.repair = path in REPAIRS
        self.intent = Intent(retain=path == 'retained')
        self.release = Release(gait, stand, brake, path == 'shadow') if self.repair else None
        self.stand = stand
        self.brake = brake
        self.last = np.zeros(3)
        self.vector = np.zeros(3)
        self.ticks = 0
        self.armed = False
        self.fault = ''
        self.packet = None
        self.seen_straight = False

    def command(self, sequence, vector):
        self.vector, request = self.intent.receive(sequence, vector)
        gait = self.gait
        self.seen_straight |= bool(self.vector[0] and not self.vector[2])
        if self.mpc._home_gait is not None:
            if not self.seen_straight and self.vector.any() and not self.intent.expired:
                request = None
            gait.receive(request, self.intent.sequence, 'teleop-'+request if request else None)
        if self.armed:
            set_intent(self.mpc, np.zeros(3))
        else:
            set_intent(self.mpc, self.vector)

    def step(self, audit):
        gait, mpc = self.gait, self.mpc
        controller = mpc._controller
        self.ticks += 1
        self.packet = None
        audit.owner = 2
        if not self.shared:
            mpc.step()
            return
        state = controller.read_walk_snapshot()
        self.packet = state
        moving = bool(self.vector.any())
        release = self.release
        if release and moving and release.phase == 'adopted':
            self.release = release = Release(gait, self.stand, self.brake, release.shadow)
        if release and not self.armed and not moving and self.last.any() and state is not None:
            loads = (gait.solved_loads if gait.active
                     else controller._normal_contact_forces(snapshot=state)[None])
            sample = sample_packet(gait, state, loads)
            self.armed = release.begin(gait, controller, self.last, sample)
            if self.armed:
                gait.solved_loads = loads
        if self.armed:
            sample = (sample_packet(gait, state, gait.solved_loads) if state is not None
                      else gait.sample())
            gait.airborne_ticks = gait.airborne_ticks+1 if np.max(sample.loads) < 1. else 0
            if (not mpc._gait_arm_home or controller.fault_reason or gait.airborne_ticks >= 10
                    or abs(sample.rpy[0, :2]).max() > .22 or sample.pos[0, 2] < .20):
                self.fault = 'brake envelope'
                self.armed = False
                gait.handoff(controller, self.fault)
                gait.step(mpc, state)
                return
            audit.owner = 3
            release.step(gait, controller, sample)
            self.fault = release.fault
            if release.phase == 'adopted':
                self.armed = False
                self.last.fill(0.)
            return
        was_mpc = gait.phase == 'mpc'
        gait.step(mpc, state)
        if release and moving and audit.owner == 1 and audit.kind == 'force' and state is not None:
            # Only a prior MPPI-owned tick may populate the release history.
            if self.ticks % 2 and self.last.any() and was_mpc and gait.phase == 'mpc':
                sample = sample_packet(gait, state, controller._normal_contact_forces(snapshot=state)[None])
                release.observe(sample, self.vector, controller._tau_hold)
        elif release and moving and audit.owner == 2:
            release.samples = 0
        self.last = self.vector.copy()
