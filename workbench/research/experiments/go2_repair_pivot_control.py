"""Research-only loaded replanting for an automatic flat-floor pivot.

The bridge carries the *rear* contacts through two intermediate positions.
Leaving just one front foot until last is unsafe on the captured D100 footprint.
All poses are relative to the measured body. The side convention is canonical
left and the planner tries both reflections. Timings are 100 Hz control ticks.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

ORDER = np.arange(12).reshape(3, 4).T.ravel()
MARGIN = .010
SWEEP = .030
MOVE_LIMIT = .022
SHORT_HASH = '30aa9c561dc38d5c9048bac1256e3e20cd06cc1549b0900d556fd7fe1350b95b'


@dataclass(frozen=True)
class Placement:
    leg: int
    xy: np.ndarray
    shift: np.ndarray
    margin: float


def supported_step(feet, leg, landing, center, offset, *, distance=.034):
    """Check all three support edges, including the touchdown sweep reserve."""
    triangle = np.delete(feet, leg, axis=0)
    edge = np.roll(triangle, -1, axis=0) - triangle
    length = np.linalg.norm(edge, axis=1)
    if length.min() < .001:
        return None
    normals = np.column_stack((-edge[:, 1], edge[:, 0])) / length[:, None]
    normals *= np.sign(normals[0] @ (triangle[2] - triangle[0]))
    dist = np.sum(normals * (center - triangle), axis=1)
    normal = normals[dist.argmin()]
    travel = min(MOVE_LIMIT, max(0., distance - dist.min()))
    landed = offset.copy()
    landed[:2] += .25*(landing-feet[leg])
    for residual in (offset, landed):
        room = SWEEP**2 - residual @ residual
        if room < 0.:
            return None
        along = residual[:2] @ normal
        travel = min(travel, np.sqrt(along**2 + room) - along)
    shift = normal * max(0., travel)
    margin = np.min(dist + normals @ shift)
    if margin < MARGIN or not np.isfinite(margin):
        return None
    return Placement(int(leg), landing.copy(), shift, float(margin))


def stretch_route(xy, target, heading, mirror=False, *, span=.05):
    """Stage rear-left inboard, then bring rear-right forward in two steps.

    This changes the FR--RL and FL--RR boundaries in opposite directions.
    Neither a frame reset nor a standing-height change is needed to do it.
    """
    idx = [1, 0, 3, 2] if mirror else [0, 1, 2, 3]
    fl, fr, rl, rr = idx
    front = np.array([np.cos(heading), np.sin(heading)])
    left = front[::-1] * [-1., 1.] * (-1. if mirror else 1.)
    inner = target[rl] + .016*front - span*left
    outer = target[rr] + .078*front - .042*left
    via = xy[rr] + .62*(outer-xy[rr])
    return [(fl, target[fl]), (rl, inner), (rr, via), (rr, outer),
            (fr, target[fr]), (rr, target[rr]), (rl, target[rl])]


def certify_route(feet, route, center, offset):
    """Reject the entire proposed sequence if any remaining lift lacks support."""
    xy = feet.copy()
    plan = []
    for leg, landing in route:
        placement = supported_step(xy, leg, landing, center, offset)
        if placement is None:
            return ()
        plan.append(placement)
        xy[leg] = landing
    return tuple(plan)


def choose_route(feet, target, heading, center, offset):
    for mirrored in (False, True):
        for span in (.05, .044, .055):
            route = stretch_route(feet, target, heading, mirrored, span=span)
            plan = certify_route(feet, route, center, offset)
            if plan:
                return plan
    return ()


def shorten_waypoint(xy, pending, center, offset):
    """Try one bounded replan before a lift, preserving every final contact.

    A temporary rear foothold can consume the remaining 3-D body sweep
    after the first front foot lands. Shorten only that intermediate move.
    The current support test and all subsequent tripods must still pass.
    """
    if not pending:
        return ()
    first = pending[0]
    leg = first.leg
    if leg < 2 or not any(point.leg == leg for point in pending[1:]):
        return ()
    rest = [(point.leg,point.xy) for point in pending[1:]]
    for fraction in (.75,.5):
        landing = xy[leg] + fraction*(first.xy-xy[leg])
        candidate = certify_route(xy, [(leg,landing), *rest], center, offset)
        if candidate:
            return candidate
    return ()


def tripod_ready(load, leg, feet):
    """Only lift after the remaining contacts carry the stance under load."""
    support = np.arange(4) != leg
    if not np.all(load[support] > 5.) or load.sum() <= 0.:
        return False
    return bool(load[support].sum() >= .90*load.sum()
                and np.ptp(feet[support, 2]) < .01)


class BridgeSteps:
    """Mixin for Sim EntrySteps. Its IK, measured guards and force limits remain active."""

    def __init__(self, *args):
        super().__init__(*args)
        self.route = ()
        self.replanned = False
        self.margin = 0.
        self.search_ms = 0.
        self.ready_ticks = self.unload_wait = 0
        self.prep = None

    def select(self, s):
        start = perf_counter()
        feet = s.feet[0]
        xy = feet[:, :2]
        self.cop_offset = np.average(xy, axis=0, weights=s.loads[0])-s.pos[0, :2]
        center = self.origin[:2]+self.cop_offset
        offset = s.pos[0]-self.origin
        if not self.route:
            self.route = choose_route(xy, self.targets[:, :2], s.rpy[0, 2], center, offset)
            if not self.route:
                raise ValueError('no complete supported rear bridge')
        if self.steps >= len(self.route):
            raise ValueError('bridge exhausted before entering measured stand')
        point = self.route[self.steps]
        # Recheck the current tripod using *measured* contacts before every lift.
        step = supported_step(xy, point.leg, point.xy, center, offset)
        if step is None and self.steps and not self.replanned:
            self.replanned = True
            alternate = shorten_waypoint(xy, self.route[self.steps:], center, offset)
            if alternate:
                self.route = self.route[:self.steps]+alternate
                step = alternate[0]
                original_mm = 1000*np.linalg.norm(point.xy-xy[point.leg])
                final_mm = 1000*np.linalg.norm(step.xy-xy[step.leg])
                print(f'[pivot-replan] step={self.steps+1} leg={step.leg} '
                      f'move_mm={original_mm:.4f}->{final_mm:.4f} '
                      f'min_margin_mm={1000*min(p.margin for p in alternate):.4f}', flush=True)
        if step is None:
            raise ValueError('live tripod or body sweep lost before lift')
        self.search_ms = (perf_counter()-start)*1000
        # Reserve a few mm for the observed overshoot at a rear touchdown.
        # The certified minimum margin stays in force on every live tripod.
        length = np.linalg.norm(step.shift)
        shorten = max(0., min(length-.018, step.margin-.012))
        self.margin = step.margin-shorten
        self.body_shift = step.shift*(1-shorten/max(length, 1e-9))
        # Rescale only the initial four-foot transfer. Touchdown waits, lift
        # clearance and lateral foot speed keep their original physical times.
        self.prep = (8 if length<=.004 else 19, 14)
        self.prep_tick = 0
        self.leg = step.leg
        self.preload = self.commanded - s.q[0, ORDER].reshape(4, 3)
        self.initial_load = s.loads[0].copy()
        self.load_trim = np.zeros(4)
        self.anchors = feet.copy()
        self.start = xy[step.leg].copy()
        self.landing = np.r_[step.xy, feet[step.leg, 2]]
        self.ticks = self.touchdown_wait = 0
        self.ready_ticks = self.unload_wait = 0
        self.steps += 1

    def command(self, s, lower, upper):
        self.search_ms = 0.
        if self.leg is not None:
            ready = tripod_ready(s.loads[0], self.leg, s.feet[0])
            self.ready_ticks = self.ready_ticks+1 if ready else 0
            if self.prep is not None and self.ticks < 70:
                self.prep_tick += 1
                shift, transfer = self.prep
                n = self.prep_tick
                self.ticks = (45*n/shift if n < shift else min(70,45+25*(n-shift)/transfer))
            # At 0.70 s the installed trajectory begins the vertical swing.
            if self.ticks == 70 and self.ready_ticks < 3:
                if self.unload_wait >= 24:
                    raise ValueError('bridge transfer not load bearing')
                self.ticks -= 1
                self.unload_wait += 1
        return super().command(s, lower, upper)


def gait_class(home_gait, entry_steps, pivot_steps, stand_q, zero_command):
    """Attach only to the offline test plant. No install or class monkey-patching."""
    class Entry(BridgeSteps, entry_steps):
        pass

    class AutoPivot(home_gait):
        def warm_pivot(self):
            """Prime the read-only CTS actor before motion, never prime the policy history."""
            with self.torch.inference_mode():
                for _ in range(3):
                    self.actor(self.torch.from_numpy(self.frames),
                               self.torch.tensor([[0.,0.,1.,0.,0.,0.]]))

        def clear(self):
            super().clear()
            self.blocked = None
            self.pivot_segment = None
            self.pivot_rate = .15
            self.entry_log = None
            self.bridge_origin = None
            self.held = None
            self.refusals = 0

        def drive(self, mpc, arm_home, moving):
            if self.blocked is not None:
                # A rejected segment may remain in the Pilot input stream. Never
                # treat a duplicate as a fresh authorization for open-loop MPC.
                mpc.set_command(zero_command())
                if not moving and self.request not in ('cw', 'ccw') and mpc.locomotion_stage == 'stand':
                    self.clear()
                return False
            return super().drive(mpc, arm_home, moving)

        def handoff(self, mpc, reason):
            if self.pivot_segment and reason != 'stand':
                self.blocked = self.pivot_segment
                self.refusals += 1
                mpc.set_command(zero_command())
            super().handoff(mpc, reason)

        def align_stand(self, s, mpc):
            if self.mode not in ('cw', 'ccw') or not self.segment or self.segment.startswith('teleop-'):
                return super().align_stand(s, mpc)
            self.pivot_segment = self.segment
            if getattr(self, 'reject_for_test', False):
                raise ValueError('forced refusal control')
            if self.replanted or self.alignment is not None:
                return super().align_stand(s, mpc)
            if self.entry_steps is None:
                if not s.planted():
                    raise ValueError('replant requires measured loaded stand')
                dest = s.pos[0].copy()
                dest[2] = self.ref['body'][2]
                final = Rotation.from_euler('xyz', [*self.ref['rpy'][:2], s.rpy[0, 2]])
                if (np.linalg.norm(dest-s.pos[0]) > SWEEP
                        or (s.rot[0]*final).magnitude() > .05):
                    raise ValueError('outside checked entry sweep')
                targets = dest + final.apply(self.ref['feet'])
                if np.linalg.norm((targets-s.feet[0])[:, :2], axis=1).max() <= .01:
                    return super().align_stand(s, mpc)
                hold = mpc._stance_hold
                held = mpc._standing_q if hold is None else hold.command
                self.held = np.asarray(held).copy()
                self.bridge_origin = s.pos[0].copy()
                self.entry_steps = Entry(s, targets, self.held, mpc._config.stand_kp)
            # EntrySteps preserves measured contacts and the original 3-D sweep.
            self.entry_log = self.entry_steps
            self.prepare_entry_feet(s, mpc)
            if self.replanted:
                # Changing the servo gain is not a motor write. Continue the
                # observed PD torque at the gain boundary with one explicit write.
                kp, kd = self.ref['kp'][ORDER], self.ref['kd'][ORDER]
                q, dq = s.q[0, ORDER], s.dq[0, ORDER]
                tau = mpc._config.stand_kp*(self.settle_target-q)-mpc._config.stand_kv*dq
                target = q+(tau+kd*dq)/kp
                if np.any(target<mpc._foot_lower.ravel()) or np.any(target>mpc._foot_upper.ravel()):
                    raise ValueError('loaded switch exceeds joint limits')
                self.settle_target = target
                self.robot.control_dofs_position(target, dofs_idx_local=self.indices)

        def begin(self, s):
            super().begin(s)
            if self.pivot and self.segment and not self.segment.startswith('teleop-'):
                self.pivot_segment = self.segment
                self.policy = pivot_steps(self.ref, self.short[None], self.sign, self.origin, self.heading,
                                          s.rot, s.feet, np.mean(self.loads, axis=0), speed=self.pivot_rate,
                                          brake=np.array([[0., 0., 55., 9.]]))
                self.loaded_stand_target = stand_q[ORDER].copy()

        def advance(self, s):
            if not self.pivot_segment:
                return super().advance(s)
            # The automatic command is 0.15 rad/s. The standard Home teleop
            # branch fixes both the phase table and feedback rate at 0.8.
            t = self.tick*.01
            delta = s.pos-self.origin
            actual = s.rpy[:, 2]-self.heading
            expected = self.sign*self.pivot_rate*min(t, self.stop)
            error = np.arctan2(np.sin(expected-actual), np.cos(expected-actual))
            if np.linalg.norm(delta[:, :2]) > .05 or abs(error[0]) > .28:
                raise ValueError('slow pivot tracking')
            vel = s.rot.apply(s.world_velocity)
            if not self.tick % 2:
                cmd = np.zeros((1, 3))
                cmd[:, :2] = np.clip(-4*s.rot.apply(delta)[:, :2]-.3*vel[:, :2], -.2, .2)
                feed = self.pivot_rate+self.data['pivot_015']['params'][6]
                cmd[:, 2] = np.clip(self.sign*feed*(t<self.stop)+2*error, -.55, .55)
                self.predict_pivot(s, t, cmd)
            goal = self.policy.step(t, self.stop, s.pos, s.rot, vel, s.omega, s.q, s.feet, s.loads, self.cts)
            kp, kd = self.ref['kp'], self.ref['kd']
            raw = kp*(goal-s.q)-kd*s.dq
            tau = np.clip(raw, np.clip(23.5*(-1-s.dq/30), -23.5, 0),
                          np.clip(23.5*(1-s.dq/30), 0, 23.5))
            target = (s.q+(tau+kd*s.dq)/kp)[0, ORDER]
            if not np.isfinite(target).all():
                raise ValueError('invalid pivot output')
            self.robot.control_dofs_position(target, dofs_idx_local=self.indices)
            self.tick += 1

    return AutoPivot


def automatic_pivot(robot, floor, indices, *, source=Path('/trial/d100')):
    """Offline Sim factory for the b34 replay, keeping other Home modes intact."""
    from elesim_sim.robot.go2.home_gait import controller, entry_steps, equations

    profile = source/'pivot_015_short.npz'
    if sha256(profile.read_bytes()).hexdigest() != SHORT_HASH:
        raise ValueError('wrong slow pivot profile')
    cls = gait_class(controller.HomeGait, entry_steps.EntrySteps,
                     equations.PivotSteps, equations.STAND_Q, controller.Go2Command)
    pivot = cls(robot, floor, indices)
    with np.load(profile, allow_pickle=False) as z:
        pivot.short = z['params']
    pivot.warm_pivot()
    return pivot
