"""Genesis GO2 torque controller using Quadruped-PyMPC's acados GRF solve.

This backend does not import the old convex gait, robot model or leg controller.
The source profile selects this experimental backend; gait acceptance remains
separate from successful solver initialization.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path
import math
import os
import time
from types import SimpleNamespace
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.locomotion.kinematics import (
    GO2_LEG_JOINTS,
    HIP_OFFSET_BODY,
    NOMINAL_FOOT_OFFSET_BODY,
    Go2KinematicsModel,
)
from elesim_sim.robot.go2.locomotion.command import Go2CommandShaper
from elesim_sim.robot.go2.locomotion.pose import JointPoseTransition, smoothstep_quintic
from elesim_sim.robot.go2.locomotion.types import Go2Command, LegId
from elesim_sim.robot.go2.mpc.contact_diagnostics import GenesisContactDiagnostics
from elesim_sim.robot.go2.mpc.control_rate import ControlRateInfo
from elesim_sim.robot.go2.mpc.genesis_pin_bridge import GenesisPinBridge, synchronize_model_inertias
from elesim_sim.robot.go2.mpc.payload_model import ArmPayloadCompensator
from elesim_sim.robot.go2.pympc_solver import (
    MotorBounds, NoFiniteTrajectory, PyMpcForceSolver, PyMpcInput,
    clip_contact_forces, project_support_motor_limits,
)
from elesim_sim.robot.go2.brake_recovery import TILT_LIMIT, choose_brake_step, walking_recovery_required
from elesim_sim.robot.go2.foot_workspace import (
    project_ground_target, reachable, stance_preserving_pose, foot_position_body,
)
from elesim_sim.robot.go2.planted_stance import PlantedStanceHold, anchored_joint_target
from elesim_sim.simulation.genesis.utils import to_numpy_1d
from elesim_sim.simulation.genesis.control_state import EntityControlStateReader


_LEGS = (LegId.FL, LegId.FR, LegId.RL, LegId.RR)
_PHASE_OFFSETS = np.array((0.0, 0.5, 0.5, 0.0))
_GROUND_FOOT_HEIGHT_M = .025
_SWING_TOUCHDOWN_DEPTH_M = .008
# Current footholds target the flat floor. A 22 mm foot sphere with a 2 mm
# local offset cannot support the body once its frame clears 30 mm.
_MAX_GROUND_FOOT_HEIGHT_M = .03
_MIN_SUPPORT_FORCE_N = 10.0
_STAND_SHIFT_S = .55
# Retain leading hip height and lower the trailing body reference by 1 cm.
# This is a body reference trim, not a change to the ground/contact geometry.
_WALK_TRAILING_CROUCH_M = .01


def _commands_match(predicted: Go2Command, measured: Go2Command, dt: float) -> bool:
    if predicted == measured:
        return True
    if predicted.is_idle(1e-9) or measured.is_idle(1e-9):
        return False
    return (math.hypot(predicted.vx - measured.vx, predicted.vy - measured.vy) * dt <= 0.00005
            and abs(predicted.yaw_rate - measured.yaw_rate) * dt <= math.radians(0.005))


@dataclass(frozen=True)
class _PredictionTag:
    tick: int
    support: tuple
    blocked: bool
    search: tuple
    command: Go2Command

    def matches(self, other: _PredictionTag, dt: float) -> bool:
        return (self.tick == other.tick and self.support == other.support
                and self.blocked == other.blocked and self.search == other.search
                and _commands_match(self.command, other.command, dt))


@dataclass(frozen=True)
class _ForcePrediction:
    tag: _PredictionTag
    receive: Callable[[], np.ndarray]
    wait: Callable[[], object]


@dataclass
class _TorqueTick:
    contacts: np.ndarray
    footholds_world: np.ndarray
    rpy: np.ndarray
    angular_velocity_body: np.ndarray
    com_velocity: np.ndarray | None


def swing_clearance_m(start, touchdown) -> float:
    """Scale flat-floor clearance with the leg's latched horizontal stride."""
    stride = np.linalg.norm(np.asarray(touchdown)[:2]-np.asarray(start)[:2])
    return min(.060,.018+.35*stride)


@lru_cache(maxsize=1)
def _yaw_matrix(yaw: float) -> np.ndarray:
    """Reuse only the heading, never a scaled command or a contact decision."""
    matrix = Rotation.from_euler('z', yaw).as_matrix()
    matrix.setflags(write=False)
    return matrix


def _horizontal_command(yaw, command):
    # Match Rotation.apply's contraction order for the unscaled reference.
    return np.einsum('ij,j->i', _yaw_matrix(float(yaw)), (command.vx, command.vy, 0.))


def commanded_progress_velocity(actual_velocity, commanded_velocity):
    """Bound existing horizontal progress to the shaped operator intent.

    Keep vertical/sideways motion, opposite motion and overspeed damped.
    A released or purely rotational command supplies no translation reference.
    """
    actual = np.asarray(actual_velocity, dtype=float)
    command = np.asarray(commanded_velocity, dtype=float)
    if (actual.shape != (3,) or command.shape != (3,)
            or not np.isfinite(actual).all() or not np.isfinite(command).all()):
        raise ValueError('commanded progress needs finite three-dimensional velocities')
    speed = float(np.linalg.norm(command[:2]))
    result = np.zeros(3)
    if speed > 1e-9:
        direction = command[:2]/speed
        result[:2] = direction*np.clip(np.dot(actual[:2], direction), 0., speed)
    return result


def trailing_crouch_reference(sample, *, command_vx, crouch_m):
    """Keep leading hip reference height while slightly bending the rear."""
    if not np.isfinite(command_vx) or not np.isfinite(crouch_m) or not 0. <= crouch_m <= .03:
        raise ValueError('trailing crouch needs finite velocity and 0..0.03 m drop')
    if crouch_m == 0. or command_vx == 0.:
        return sample
    signed_drop = crouch_m*np.clip(command_vx/.2, -1., 1.)
    position = sample.desired_com_position.copy()
    rpy = sample.desired_rpy.copy()
    position[2] -= .5*abs(signed_drop)
    rpy[1] -= np.arcsin(signed_drop/(2.*.1934))
    return replace(sample, desired_com_position=position, desired_rpy=rpy)


def landing_velocity_reference(sample, *, blocked, actual_velocity, command_world, horizon_s):
    """Hold bounded existing progress while waiting for physical landing.

    Contact confirmation still owns support and new liftoffs. Holding the
    command must not repeatedly request a full stop at every load handover.
    No acceleration toward an unachieved speed or sideways drift is added.
    """
    if not blocked:
        return sample
    velocity = commanded_progress_velocity(actual_velocity, command_world)
    position = sample.desired_com_position.copy()
    position[:2] = sample.com_position[:2]+horizon_s*velocity[:2]
    return replace(sample, desired_com_position=position, desired_com_velocity=velocity)


def swing_damping_reference_torque(jacobian, joint_velocity, measured_velocity,
                                   desired_velocity, *, damping, velocity_limits):
    """Cancel damping of reference motion, retaining damping of tracking error.

    Foot velocities and the leg Jacobian are world aligned. Subtract the
    measured base contribution before solving for the reference joint speed.
    The minimum-norm solve leaves unresolved joint directions damped.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    joint_velocity = np.asarray(joint_velocity, dtype=float)
    measured_velocity = np.asarray(measured_velocity, dtype=float)
    desired_velocity = np.asarray(desired_velocity, dtype=float)
    limits = np.asarray(velocity_limits, dtype=float)
    if (jacobian.shape != (3, 3) or any(value.shape != (3,) for value in
            (joint_velocity, measured_velocity, desired_velocity, limits))
            or not all(np.isfinite(value).all() for value in
                (jacobian, joint_velocity, measured_velocity, desired_velocity, limits))
            or (limits <= 0.).any() or not np.isfinite(damping) or damping < 0.):
        raise ValueError("swing damping needs finite 3D inputs and positive velocity limits")
    base_velocity = measured_velocity - jacobian @ joint_velocity
    reference = _stance_lstsq(jacobian[None], (desired_velocity - base_velocity)[None])[0]
    # A common scale preserves the resolved direction. Clipping each joint
    # independently can inject a null-space command at a singular pose.
    reference /= max(1., float((np.abs(reference) / limits).max()))
    return float(damping) * reference


def support_actuator_constraints(jacobians, raw_torque_bias, auxiliary_torque,
                                  torque_limits, actuation_scales, *, compact=False):
    """Map applied GRF into the two existing motor clipping stages.

    Freeze measured leg Jacobians over this short horizon. The first box is
    before the startup gain; the second includes that gain and auxiliary PD.
    Passive Genesis damping is outside the motor command and is not a motor
    torque offset. No actuator bound is raised.
    """
    jacobians = np.asarray(jacobians, dtype=float)
    raw_bias = np.asarray(raw_torque_bias, dtype=float)
    auxiliary = np.asarray(auxiliary_torque, dtype=float)
    limits = np.asarray(torque_limits, dtype=float)
    gains = np.asarray(actuation_scales, dtype=float)
    if (jacobians.shape != (4, 3, 3) or any(value.shape != (12,) for value in
            (raw_bias, auxiliary, limits)) or gains.ndim != 1 or len(gains) < 1
            or not all(np.isfinite(value).all() for value in
                       (jacobians, raw_bias, auxiliary, limits, gains))
            or (limits <= 0.).any() or ((gains <= 0.) | (gains > 1.)).any()):
        raise ValueError('support actuator constraints need finite leg inputs, positive limits and gains')
    horizon = len(gains)
    if (gains == gains[0]).all():
        gains = gains[:1]
    final_map = -jacobians.transpose(0, 2, 1)
    raw_bias = raw_bias.reshape(4, 3)
    bounds = MotorBounds(final_map / gains[:, None, None, None], final_map, raw_bias,
                         gains[:, None, None] * raw_bias + auxiliary.reshape(4, 3),
                         limits.reshape(4, 3))
    return bounds if compact else bounds.expanded(np, horizon)


def solver_update_stride(sim_dt: float, prediction_dt: float, *, backend: str) -> int:
    """Refresh GPU forces within one prediction stage; retain CPU cadence."""
    if not np.isfinite([sim_dt, prediction_dt]).all() or min(sim_dt, prediction_dt) <= 0.:
        raise ValueError("solver update intervals must be finite and positive")
    if backend == "acados":
        return max(1, int(round(1./(25.*sim_dt))))
    if backend != "jax_mppi":
        raise ValueError(f"unknown PyMPC backend: {backend}")
    return max(1, int(np.floor(prediction_dt/sim_dt + 1e-9)))


def _liftoff_attitude(rpy, angular_velocity_body):
    rpy = np.asarray(rpy, dtype=float)
    angular = np.asarray(angular_velocity_body, dtype=float)
    if (rpy.shape != (3,) or angular.shape != (3,)
            or not np.isfinite(rpy).all() or not np.isfinite(angular).all()):
        raise ValueError('liftoff requires finite body attitude and angular velocity')
    roll, pitch = rpy[:2]
    sr, cr = np.sin(roll), np.cos(roll)
    roll_rate = angular[0] + np.tan(pitch)*(sr*angular[1]+cr*angular[2])
    pitch_rate = cr*angular[1]-sr*angular[2]
    ready = max(abs(roll), abs(pitch)) <= TILT_LIMIT and max(abs(roll_rate), abs(pitch_rate)) <= 1.
    return bool(ready), (roll_rate, pitch_rate)


def body_ready_for_liftoff(rpy, angular_velocity_body):
    """Keep four-foot recovery available before starting another swing."""
    return _liftoff_attitude(rpy, angular_velocity_body)[0]


def slow_step_needs_braking(command_xy, measured_xy) -> bool:
    """Keep support through an overspeed transient before another low-speed swing."""
    target_speed = float(np.linalg.norm(command_xy))
    return target_speed <= .12 and np.linalg.norm(measured_xy) > max(.125, 2.*target_speed)


def planted_body_joint_target(feet, displacement, yaw, lower, upper):
    """Move the level body relative to fixed feet using only leg references."""
    return anchored_joint_target(feet, displacement, Rotation.from_euler('z', yaw).as_matrix(), lower, upper)


class TouchdownTimeout(RuntimeError):
    pass


class ContactGatedGait:
    """Admit new liftoffs only after their remaining support actually lands."""

    def __init__(self):
        self.time = 0.0
        self.phase_rate = 0.0
        self.recovering_support = False
        self.blocked = True
        self.posture_hold = False
        self.confirmed = np.zeros(4, dtype=bool)
        self.contact_age = np.zeros(4)
        self.loss_age = np.zeros(4)
        self.missing_age = np.zeros(4)
        self.search = np.zeros(4, dtype=bool)
        self.load = np.zeros(4)
        self._contact_window = []
        self._transfer_window = []
        self._previous_planned = np.ones(4, dtype=bool)
        self._swinging = np.zeros(4, dtype=bool)
        self._finished_swing = np.zeros(4, dtype=bool)
        self.swing_elapsed = np.zeros(4)
        self.swing_progress = np.zeros(4)
        self.swing_remaining = np.zeros(4)
        self.observed_normal = np.zeros(4)
        self.observed_heights = np.zeros(4)

    def prime(self, normal_forces, *, dt):
        """Observe the already loaded feet while position control holds ready."""
        normal = np.asarray(normal_forces, dtype=float)
        if normal.shape != (4,) or not np.all(np.isfinite(normal)):
            raise RuntimeError("invalid foot contact force feedback")
        self.contact_age = np.where(normal > 5.0, self.contact_age + dt, 0.0)
        self.confirmed = self.contact_age >= 0.04 - 1e-9
        # Existing support must not be unloaded and ramped again at startup.
        self.load = self.confirmed.astype(float)
        self.blocked = not bool(np.all(self.confirmed))
        self._record_transfer(normal, dt)

    def _record_transfer(self, normal, dt):
        # Keep the last 40 ms of measured support, including zero-force ticks.
        self._transfer_window.append((dt, np.maximum(normal, 0.)))
        while sum(t for t, _ in self._transfer_window[1:]) >= .04 - 1e-9:
            self._transfer_window.pop(0)

    def _pair_carrying(self, pair):
        current = self._transfer_window[-1][1]
        if current[pair].sum() < current.sum() / 3:
            return False
        remaining = .04
        impulse = np.zeros(4)
        bearing = np.zeros(4)
        for dt, force in reversed(self._transfer_window):
            span = min(dt, remaining)
            impulse += span * force
            bearing += span * (force > 5.)
            remaining -= span
        # The ramp grants torque authority, not proof of weight transfer.
        # Tolerate alternating contact impulses but reject a single impact
        # or a diagonal still carrying much less than its four-foot share.
        return bool(remaining <= 1e-9 and np.all(bearing[pair] >= .02 - 1e-9)
                    and np.all(impulse[pair] >= .04 * _MIN_SUPPORT_FORCE_N)
                    and impulse[pair].sum() >= .4 * impulse.sum())

    def _advance_feet(self, nominal, normal, airborne, dt, duration):
        # With only four legs, process each swing and contact in one pass.
        # Preserve independent snapshots of the arrays returned to the controller.
        planned = np.empty(4, dtype=bool)
        finished = self._finished_swing.copy()
        progress, remaining = np.empty(4), np.zeros(4)
        loss, contact, load, missing = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
        search = np.empty(4, dtype=bool)
        window = max(1, math.ceil(.08 / dt))
        evidence = np.zeros(4)
        self._contact_window.append(evidence)
        if len(self._contact_window) > window:
            del self._contact_window[:-window]
        for i in range(4):
            if self._previous_planned[i] and not nominal[i]:
                self._swinging[i] = True
                self.swing_elapsed[i] = 0.
            elif self._swinging[i]:
                self.swing_elapsed[i] += dt
            # A frozen gait clock still allows an existing swing to finish.
            elapsed = float(self.swing_elapsed[i])
            if self._swinging[i] and elapsed >= duration - 1e-9:
                self._swinging[i] = False
                finished[i] = True
            if nominal[i]:
                finished[i] = False
            progress[i] = min(1., max(0., elapsed / duration))
            if self._swinging[i]:
                remaining[i] = max(0., duration - elapsed)
            planned[i] = (nominal[i] or finished[i]) and not self._swinging[i]

            if planned[i] and normal[i] <= 2.:
                loss[i] = self.loss_age[i] + dt
            if not planned[i] or airborne[i]:
                self.confirmed[i] = False
                for row in self._contact_window:
                    row[i] = 0.
            else:
                # Allow intermittent impulses. Recompute the 80 ms evidence
                # in time order so clearing a leg never leaves roundoff debt.
                if loss[i] >= .08 - 1e-9:
                    self.confirmed[i] = False
                if normal[i] > 5.:
                    evidence[i] = dt
                age = 0.
                for row in self._contact_window:
                    age += float(row[i])
                contact[i] = age
                if normal[i] > 5. and age >= .04 - 1e-9:
                    self.confirmed[i] = True
            if self.confirmed[i]:
                load[i] = min(1., self.load[i] + dt / .06)
            search[i] = planned[i] and not self.confirmed[i]
            if search[i]:
                missing[i] = self.missing_age[i] + dt
        self._previous_planned = nominal.copy()
        self._finished_swing = finished
        self.swing_progress, self.swing_remaining = progress, remaining
        self.loss_age, self.contact_age, self.load = loss, contact, load
        self.search, self.missing_age = search, missing
        return planned

    def update(self, normal_forces, *, dt, gait_hz, duty, horizon_dt, horizon, settling,
               foot_heights, support_handover=False, liftoff_ready=True, need_horizon=None):
        normal = np.asarray(normal_forces, dtype=float)
        if normal.shape != (4,) or not np.all(np.isfinite(normal)):
            raise RuntimeError("invalid foot contact force feedback")
        heights = np.asarray(foot_heights, dtype=float)
        if heights.shape != (4,) or not np.all(np.isfinite(heights)):
            raise RuntimeError("invalid foot height feedback")
        self.observed_normal = normal.copy()
        self.observed_heights = heights.copy()
        # Observe loss BEFORE advancing the clock across the next liftoff.
        if gait_hz <= 0 or not 0 < duty < 1 or horizon_dt <= 0 or horizon < 2:
            raise ValueError("invalid trot contact schedule parameters")
        old_planned = _planned_support(self.time * gait_hz, duty)
        airborne = heights > _MAX_GROUND_FOOT_HEIGHT_M
        loss_now = airborne | ((normal <= 2.0) & (self.loss_age + dt >= 0.08 - 1e-9))
        deferred_liftoff = False
        self.posture_hold = False
        proposed = None
        if support_handover and duty > .5:
            self._record_transfer(np.where(airborne | ~old_planned, 0., normal), dt)
            loaded = self.confirmed & (self.load >= 1.-1e-9) & ~loss_now
            proposed = _planned_support((self.time + dt) * gait_hz, duty)
            # FL/RR and FR/RL are the two diagonal pairs in _PHASE_OFFSETS.
            diagonal_loaded = (loaded[0] and loaded[3]) or (loaded[1] and loaded[2])
            all_planned = old_planned.all()
            if (old_planned & ~proposed).any():
                # Before crossing a liftoff, every foot that will remain in
                # support needs full measured loading. Departing feet may
                # already be unloaded; they do not own the next support set.
                # A completed ramp may survive a short unloaded impulse.
                # That tolerance must not authorize lifting the other pair
                # while a remaining foot has no current ground force.
                supported = bool(liftoff_ready
                                 and np.all(loaded[proposed] & (normal[proposed] > 5.))
                                 and self._pair_carrying(proposed))
                deferred_liftoff = not supported and not settling
                self.posture_hold = not liftoff_ready and not settling
            elif all_planned:
                # Spend nominal four-foot dwell while the incoming pair
                # confirms contact and ramps load. An existing loaded pair
                # still supports the body. The branch above owns the next
                # liftoff and must verify its actual remaining support.
                supported = bool(diagonal_loaded)
            else:
                supported = bool(not self.blocked and loaded[old_planned].all())
            # A stance foot that disappears during diagonal support needs a
            # braking reference even if the operator still holds the key.
            # Ordinary unloading of the outgoing pair during overlap is expected.
            # During overlap both diagonals can lose support together. Do
            # not keep driving forward while neither can carry the next step.
            if (old_planned & self.confirmed & loss_now).any() and not (all_planned and diagonal_loaded):
                self.recovering_support = True
            elif loaded.all() and liftoff_ready:
                self.recovering_support = False
            if self.recovering_support:
                self.posture_hold = True
                deferred_liftoff = True
            self.phase_rate = float(supported and not settling and not self.recovering_support)
        else:
            self.phase_rate = float(not self.blocked and not settling
                                    and not (old_planned & loss_now).any())
        if self.phase_rate:
            self.time += dt
        if settling:
            nominal = np.ones(4, dtype=bool)
        elif not self.phase_rate:
            nominal = old_planned
        elif proposed is not None:
            nominal = proposed
        else:
            nominal = _planned_support(self.time * gait_hz, duty)
        planned = self._advance_feet(nominal, normal, airborne, dt, (1. - duty) / gait_hz)
        if (self.missing_age > 0.30).any():
            legs = ",".join(_LEGS[i].value for i in np.flatnonzero(self.missing_age > 0.30))
            details = "; ".join(
                f"{leg.value} Fz={normal[i]:.2f}N airborne={bool(airborne[i])} "
                f"contact_age={self.contact_age[i]:.3f}s missing_age={self.missing_age[i]:.3f}s"
                for i, leg in enumerate(_LEGS)
            )
            raise TouchdownTimeout(f"touchdown timeout after 0.30s: {legs}; {details}")
        unfinished_landing = support_handover and (nominal & self._swinging).any()
        self.blocked = bool(deferred_liftoff or unfinished_landing
                            or (planned & (self.load < 1.0)).any())
        support = (planned & self.confirmed).astype(float)
        if need_horizon is not None and not need_horizon(support):
            return support[:, None]
        finished_swing = self._finished_swing.any()
        if settling or self.blocked or finished_swing:
            # During settling the nominal future is all stance; recovery
            # instead promises only the support confirmed at this instant.
            schedule = np.ones((4, horizon))
            if self.blocked or finished_swing:
                schedule[:] = support[:, None]
                if (support_handover and duty > .5 and not settling and liftoff_ready
                        and not self.recovering_support and np.all(support)):
                    # A frozen four-foot horizon gives MPPI no reason to
                    # prepare the next diagonal. Preview departure only after
                    # the incoming torque ramp, never in the applied column.
                    incoming = _planned_support(self.time * gait_hz + duty - .5, duty)
                    if incoming.sum() == 2:
                        delay = .06 * (1. - self.load[incoming].min())
                        first = max(1, math.ceil(delay / horizon_dt - 1e-9))
                        schedule[:, first:] = incoming[:, None]
        else:
            schedule = contact_schedule(self.time, gait_hz=gait_hz, duty=duty,
                                        dt=horizon_dt, horizon=horizon)
        schedule[:, 0] = support
        return schedule


def planned_footholds(feet, candidates, contacts, previous_contacts, touchdowns) -> np.ndarray:
    """Give MPC the same touchdown held by the swing controller until landing."""
    result = np.asarray(feet, dtype=float).copy()
    swinging = np.asarray(contacts) == 0
    continuing = swinging & (np.asarray(previous_contacts) == 0)
    result[swinging] = np.asarray(candidates)[swinging]
    result[continuing] = np.asarray(touchdowns)[continuing]
    return result


def future_touchdown_times(contacts, *, gait_time: float, gait_hz: float) -> np.ndarray:
    """Nominal time to recontact only for a stance leg that cycles in horizon."""
    support = np.asarray(contacts, dtype=float)
    if support.ndim != 2 or support.shape[0] != 4 or gait_hz <= 0:
        raise ValueError("future touchdown needs four contact rows and positive gait rate")
    phase = (float(gait_time) * gait_hz + _PHASE_OFFSETS) % 1.0
    recontact = np.any((support[:, 1:] > support[:, :-1]), axis=1)
    return np.where((support[:, 0] == 1.) & recontact, (1. - phase) / gait_hz, 0.)


def swing_foot_reference(progress, start, touchdown, *, duration_s, height_m=0.06,
                         phase_rate=1.0, touchdown_depth_m=0.0):
    """Position and matching world velocity for the bounded swing trajectory."""
    progress = min(max(float(progress), 0.), 1.)
    smooth = progress * progress * (3.0 - 2.0 * progress)
    endpoint = np.asarray(touchdown, dtype=float).copy()
    # A small actuator penetration creates downward load at the support
    # plane. The latched MPC foothold remains on the nominal ground surface.
    endpoint[2] -= float(touchdown_depth_m)
    delta = endpoint - np.asarray(start)
    target = np.asarray(start) + smooth * delta
    target[2] += height_m * 16.0 * progress**2 * (1.0 - progress)**2
    velocity = 6.0 * progress * (1.0 - progress) / duration_s * delta
    velocity[2] += height_m * 32.0 * progress * (1.0 - progress) * (1.0 - 2.0 * progress) / duration_s
    return target, velocity * phase_rate


def needs_final_transfer(feet, center, speed, forward, vx):
    """Check the shorter leading foothold against the sagittal capture point."""
    axis = np.sign(vx) * forward
    progress = speed @ axis
    leading = feet[:2] if vx > 0. else feet[2:]
    return (progress > .35 and
            np.min((leading - center) @ axis) < progress * math.sqrt(center[2] / 9.81))


def trailing_capture(com, velocity, forward, vx):
    """Sagittal capture point for drift opposite travel, in world coordinates."""
    axis = -np.sign(vx) * forward
    # Forward momentum moves the capture point away from the rear edge.
    # Keep a static front reserve even in reverse for the front-heavy arm.
    drift = float(velocity @ axis)
    if vx < 0.:
        drift = max(0., drift)
    return axis, com + axis * (drift * math.sqrt(max(0., com[2]) / 9.81)), vx > 0.


def protect_trailing_reach(candidates, capture, velocity, remaining):
    """Project the capture margin to touchdown, including attained travel."""
    axis, point, rear = capture
    trailing = slice(2, 4) if rear else slice(0, 2)
    travel = np.asarray(remaining) * (velocity @ axis)
    # Aim for 14 cm of support on the trailing side before workspace
    # projection. Never extend the original plan by more than 10 cm.
    deficit = .14 + travel - (candidates - point) @ axis
    candidates[trailing] += np.clip(deficit[trailing], 0., .10)[:, None] * axis


def limit_capture_forecast(bases, forward, vx, velocity, remaining, stance):
    """Discount unattained speed before IK projects a catch step away."""
    direction = np.sign(vx) * forward
    progress = velocity @ direction
    missing = max(0., abs(vx) - max(0., progress))
    blend = np.clip((.35 - progress) / .20, 0., 1.)
    # Match the 60 ms handover included by accelerating_touchdown_candidates.
    times = np.asarray(remaining)[:, None] + np.array([0., stance + .06])
    bases -= (missing * blend * times)[..., None] * direction


def _planned_support(phase, duty):
    return ((phase + _PHASE_OFFSETS) % 1.0) < duty


def contact_schedule(time_s: float, *, gait_hz: float, duty: float, dt: float, horizon: int) -> np.ndarray:
    """FL/RR and FR/RL alternate; a column is one NMPC horizon step."""
    if gait_hz <= 0 or not 0 < duty < 1 or dt <= 0 or horizon < 2:
        raise ValueError("invalid trot contact schedule parameters")
    phase = (time_s + np.arange(horizon) * dt) * gait_hz
    return _planned_support(phase[:, None], duty).T.astype(float)


def touchdown_offsets_body(
    nominal_foot_offsets: np.ndarray,
    *,
    command_body: np.ndarray,
    yaw_rate: float,
    half_stance_s: float,
    placement_scale: float,
) -> np.ndarray:
    """Return nominal foot centers plus scaled stride and yaw prediction."""
    feet = np.asarray(nominal_foot_offsets, dtype=float)
    command = np.asarray(command_body, dtype=float).reshape(-1)
    if feet.ndim != 2 or feet.shape[1] != 3 or command.shape != (3,):
        raise ValueError("touchdown offsets need Nx3 feet and a 3D body command")
    if not np.all(np.isfinite(feet)) or not np.all(np.isfinite(command)):
        raise ValueError("touchdown offsets and command must be finite")

    yaw_lead = Rotation.from_euler(
        "z", float(half_stance_s) * float(yaw_rate)
    ).as_matrix()
    offsets = feet @ yaw_lead.T
    # Scale the commanded stride while retaining each leg's true nominal
    # lateral stance width. Scaling the hip pivot itself pulls touchdown points
    # inboard because the URDF thigh joint sits 95.5 mm outboard of each pivot.
    offsets[:, :2] += float(half_stance_s) * float(placement_scale) * command[None, :2]
    return offsets


def touchdown_candidates_world(base_position, placements, *, yaw_rotation,
                               velocity_world, desired_velocity_world,
                               remaining_swing_s=0.0,
                               travel_correction_world=None) -> np.ndarray:
    """Predict horizontal body travel before touchdown, then add stance lead."""
    candidates = np.asarray(base_position) + np.asarray(placements) @ yaw_rotation.T
    remaining = np.asarray(remaining_swing_s, dtype=float)
    if remaining.shape != (len(candidates),):
        remaining = np.broadcast_to(remaining, (len(candidates),))
    if not np.isfinite(remaining).all() or (remaining < 0.0).any():
        raise ValueError("remaining swing time must be finite and nonnegative")
    travel = remaining[:, None] * np.asarray(velocity_world, dtype=float)[None, :2]
    if travel_correction_world is not None:
        correction = np.asarray(travel_correction_world, dtype=float)
        if correction.shape != travel.shape or not np.isfinite(correction).all():
            raise ValueError("touchdown travel correction must be finite Nx2")
        travel += correction
    # Bound the added prediction, including diagonal motion, so a velocity
    # spike cannot move the landing target arbitrarily far away. This is an
    # incremental bound, not a full kinematic reachability guarantee.
    travel *= np.minimum(1.0, 0.15 / np.maximum(np.linalg.norm(travel, axis=1), 1e-12))[:, None]
    candidates[:, :2] += travel
    # Land toward excess body motion to brake it. Limit the correction so a
    # transient velocity estimate cannot drag a foot outside its local stride.
    candidates[:, :2] += np.clip(
        0.1 * (np.asarray(velocity_world)[:2] - np.asarray(desired_velocity_world)[:2]),
        -0.04, 0.04,
    )
    return candidates


def _foothold_command_preview(shaper: Go2CommandShaper, yaw_rate: float, *, blocked=False):
    """Respect a support gate's effective yaw without mutating operator intent."""
    if not blocked and float(shaper.current.yaw_rate) == float(yaw_rate):
        return shaper
    return replace(shaper, current=replace(shaper.current, yaw_rate=float(yaw_rate)),
                   target=replace(shaper.target, yaw_rate=float(yaw_rate)))


def accelerating_touchdown_candidates(
    base_position, nominal_offsets, *, yaw_rotation, velocity_world,
    command_shaper: Go2CommandShaper, yaw_rate: float, remaining_swing_s,
    stance_duration_s: float, placement_scale: float, body_height_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plan GPU liftoff/recontact using the held command's acceleration.

    Use one integrated trajectory for travel to landing and the lead over the
    first nominal half of support, preserving the established cruise stride.
    End-of-support reach also covers the existing 60 ms load handover and
    restoration of ready body height;
    neither a moving swing endpoint nor vertical foot travel is introduced.
    """
    base = np.asarray(base_position, dtype=float)
    feet = np.asarray(nominal_offsets, dtype=float)
    times = np.asarray(remaining_swing_s, dtype=float)
    if times.shape != (len(feet),):
        times = np.broadcast_to(times, (len(feet),))
    if not np.isfinite(times).all() or (times < 0.).any():
        raise ValueError("remaining swing time must be finite and nonnegative")
    support_s = float(stance_duration_s) + .06
    half_s = .5 * float(stance_duration_s)
    command_shaper = _foothold_command_preview(command_shaper, yaw_rate)
    current = command_shaper.current
    command = np.array([current.vx, current.vy, 0.])
    yaw = np.asarray(yaw_rotation, dtype=float)
    desired = yaw @ command
    velocity = np.asarray(velocity_world, dtype=float)
    end_times = times + support_s
    travel, headings = command_shaper.preview_planar_motion(
        np.concatenate((times, times + half_s, end_times)))
    # The preview is three consecutive blocks in leg order.
    count = len(feet)
    to_landing, to_middle, to_end = travel.reshape(3, count, 2)
    middle_heading = headings[count:2 * count]
    # Only the integrated heading matters. A zero instantaneous rate can
    # still predict a turn as the command accelerates.
    placements = (Rotation.from_euler('z', middle_heading).apply(feet)
                  if middle_heading.any() else feet.copy())
    placements[:, :2] += float(placement_scale) * (to_middle-to_landing)
    # Reuse the planar scratch space after rotating the landing correction.
    local = np.zeros((count, 3))
    local[:, :2] = to_landing - times[:, None] * command[:2]
    correction = local @ yaw.T
    candidates = touchdown_candidates_world(
        base, placements, yaw_rotation=yaw, velocity_world=velocity,
        desired_velocity_world=desired, remaining_swing_s=times,
        travel_correction_world=correction[:, :2],
    )
    candidates[:, 2] = _GROUND_FOOT_HEIGHT_M
    # Keep excess measured travel in the forecast, but include the upcoming
    # acceleration instead of extrapolating today's low shaped speed forever.
    # Compare components in the robot's yaw frame. Mixing world X/Y components
    # selects a different travel estimate as an identical gait turns in place.
    measured_body = yaw.T @ velocity
    forecast_body = np.where(np.abs(command) > np.abs(measured_body), command, measured_body)
    forecast = yaw @ forecast_body
    forecast[2] = 0.
    landing = base + times[:, None]*forecast + correction
    local[:, :2] = to_end - end_times[:, None] * command[:2]
    end_correction = local @ yaw.T
    end = base + end_times[:, None]*forecast + end_correction
    landing[:, 2] = end[:, 2] = max(float(base[2]), float(body_height_m))
    return candidates, landing, end


def stance_end_foothold(
    leg: int, target: np.ndarray, base_position: np.ndarray,
    base_rotation: np.ndarray, body_velocity_world: np.ndarray,
    desired_velocity_world: np.ndarray, remaining_swing_s: float,
    stance_duration_s: float, lower: np.ndarray, upper: np.ndarray,
    *, predicted_base_positions=None, predicted_base_rotations=None,
) -> tuple[np.ndarray, bool]:
    """Keep a new touchdown in reach through its predicted support interval.

    A target can be easy to reach when the foot first lands, yet trail beyond
    the calf extension limit as the body travels over it. Use the larger of
    measured and requested horizontal speed for that travel estimate. The
    extra 60 ms covers the contact gate's landing load ramp, which holds the
    gait clock. During initial forward/backward acceleration, blend the
    forecast toward commanded speed only after measured progress is present;
    otherwise distant goals can brake the body before it starts walking.
    The GPU supplies acceleration/height-aware landing and end positions
    explicitly, overriding this legacy constant-velocity estimate.
    Only plan this at liftoff; a planted foot stays fixed in world.
    """
    if predicted_base_positions is not None:
        predicted = np.asarray(predicted_base_positions, dtype=float)
        if predicted.shape != (2, 3) or not np.isfinite(predicted).all():
            raise ValueError("foothold prediction needs finite landing/end body positions")
        landing_base, end_base = predicted
    else:
        velocity = np.asarray(body_velocity_world, dtype=float)
        desired = np.asarray(desired_velocity_world, dtype=float)
        forecast = np.where(np.abs(desired) > np.abs(velocity), desired, velocity).copy()
        body_command = np.asarray(base_rotation, dtype=float).T @ desired
        command_speed = float(np.linalg.norm(desired[:2]))
        if (command_speed > .2
                and abs(body_command[0]) > 1.5 * abs(body_command[1])):
            direction = desired[:2] / command_speed
            actual_progress = float(np.dot(velocity[:2], direction))
            requested_progress = float(np.dot(forecast[:2], direction))
            blend = float(np.clip((actual_progress - .15) / .20, 0., 1.))
            forecast[:2] -= (1. - blend) * (requested_progress - actual_progress) * direction
        forecast[2] = 0.0
        base = np.asarray(base_position, dtype=float)
        landing_base = base + forecast * float(remaining_swing_s)
        end_base = base + forecast * (float(remaining_swing_s) + float(stance_duration_s) + .06)
    landing_rotation = end_rotation = base_rotation
    if predicted_base_rotations is not None:
        rotations = np.asarray(predicted_base_rotations, dtype=float)
        if rotations.shape != (2, 3, 3) or not np.isfinite(rotations).all():
            raise ValueError('foothold prediction needs finite landing/end body rotations')
        landing_rotation, end_rotation = rotations
    projected, feasible = project_ground_target(
        leg, target, end_base, end_rotation, lower, upper)
    if feasible and reachable(leg, projected, landing_base, landing_rotation, lower, upper):
        return projected, True
    return np.asarray(target, dtype=float).copy(), False


def payload_aware_com_height(
    current_com_z: float, nominal_com_z: float, *, payload_active: bool,
    base_height: float,
) -> float:
    """Account for raised payload COM while retaining body height feedback."""
    nominal = float(nominal_com_z)
    if not payload_active:
        return nominal
    return nominal + float(current_com_z) - float(base_height)


class _StandTransitions:
    """Manage measured Ready and Stand transitions and external gait handoffs."""

    def _set_stand_actuation(self) -> None:
        self._entity.set_dofs_damping(
            np.full(12, float(self._config.joint_damping)), dofs_idx_local=self._leg_dof_idxs
        )
        self._entity.set_dofs_kp(
            np.full(12, float(self._config.stand_kp)), dofs_idx_local=self._leg_dof_idxs
        )
        self._entity.set_dofs_kv(
            np.full(12, float(self._config.stand_kv)), dofs_idx_local=self._leg_dof_idxs
        )

    def _set_ready_actuation(self) -> None:
        self._entity.set_dofs_damping(
            np.full(12, float(self._config.joint_damping)), dofs_idx_local=self._leg_dof_idxs
        )
        self._entity.set_dofs_kp(
            np.full(12, float(self._config.ready_kp)), dofs_idx_local=self._leg_dof_idxs
        )
        self._entity.set_dofs_kv(
            np.full(12, float(self._config.ready_kv)), dofs_idx_local=self._leg_dof_idxs
        )

    def _current_leg_pose(self) -> np.ndarray:
        try:
            pose = to_numpy_1d(
                self._entity.get_dofs_position(dofs_idx_local=self._leg_dof_idxs)
            )
            if pose.shape == (12,) and np.all(np.isfinite(pose)):
                return pose
        except Exception:
            pass
        current = self._pose_transition.current
        if current is not None and current.shape == (12,):
            return current
        return np.asarray(self._kin.stand_q, dtype=float).copy()

    def _in_place_pose(self,nominal,*,support=None):
        quat=to_numpy_1d(self._entity.get_quat())
        rotation=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
        return stance_preserving_pose(self._current_leg_pose(),nominal,
            rotation,self._foot_lower,self._foot_upper,support=support)

    def _pose_fault(self,current,exc):
        self._faulted=True;self._fault_reason=str(exc)
        self._pose_transition.begin(current,current);self._pose_stage='fault'
        self._active=False;self._torque_mode_active=False;self._walk_started_s=None
        self._set_stand_actuation()

    def _begin_ready_pose(self) -> None:
        self._stand_recovery = False
        # No samples are taken during position control. Do not differentiate
        # across that gap or reuse the previous walking horizon.
        self._bridge.reset()
        self._reverse_start = self._command_shaper.target.vx < 0.
        self._crawl_reference_xy = None
        self._stand_trim_anchor=None
        self._stance_hold_enabled = False
        self._braking_supported_since = None
        self._final_transfer_until = None
        self._brake_force_pending = False
        if self._payload is not None:
            self._payload.reset()
        self._prediction = None
        self._solver.reset()
        self._contact_gait = ContactGatedGait()
        self._recovery_stable_since = None
        self._walking_recovery = False
        self._brake_step = None
        self._brake_support_lost = False
        self._was_searching.fill(False)
        current=self._current_leg_pose()
        try:
            self._prepared_q=self._in_place_pose(self._kin.ready_q)
        except ValueError as exc:
            self._pose_fault(current,exc)
            return
        self._pose_transition.begin(current, self._prepared_q)
        self._pose_stage = "to_ready"
        self._active = True
        self._walk_started_s = None
        self._settling = False
        self._torque_mode_active = False
        self._ready_until = 0.0
        self._set_ready_actuation()

    def adopt_external_stand(self, loaded_target):
        """Continue the certified four-foot hold with its existing PD gains and preload."""
        self._bridge.reset()
        self._standing_q = np.asarray(loaded_target, dtype=float).copy()
        self._pose_transition.begin(self._standing_q, self._standing_q)
        self._pose_stage = "stand"
        self._active = self._torque_mode_active = False
        self._stance_hold = self._stance_hold_sample = self._stand_trim_anchor = None
        self._stance_hold_enabled = True
        self._command_shaper.reset()

    def take_running_gait(self, history, sample, torque, command):
        """Start a fresh solve from measured support without a ready pose."""
        gait = ContactGatedGait()
        for force in history:
            gait.prime(force, dt=self._dt)
        if not body_ready_for_liftoff(sample.rpy[0], sample.omega[0]):
            return False
        # In forward turns, retain the outside front foot for the first
        # turn impulse. In reverse accept either measured diagonal.
        offsets = (0., .5) if command.vx < 0 else ((.5,) if command.yaw_rate > 0 else (0.,))
        for offset in offsets:
            pair = _PHASE_OFFSETS == offset
            if (np.all(gait.confirmed[pair]) and np.all(sample.feet[0,pair,2] < .03)
                    and gait._pair_carrying(pair) and np.sum(history[-1][pair]) > .7*np.sum(history[-1])):
                break
        else:
            return False
        gait.time = (self._config.gait_duty - .5 + offset) / self._config.gait_hz - .5*self._dt
        self._bridge.reset()
        if self._payload is not None:
            self._payload.reset()
        self._solver.reset()
        self._prediction = None
        self._contact_gait = gait
        self._last_contacts.fill(1.)
        self._was_searching.fill(False)
        self._forces.fill(0.)
        self._force_requested.fill(0.)
        self._tau_filt[:] = torque
        self._pose_stage = 'walk'
        self._active = True
        # Motors are already carrying full load. Do not replay the Stand ramp.
        self._walk_started_s = self._sim_time - 1.
        self._torque_mode_active = False
        self._step_i = 0
        self._entry_effort = torque.copy()
        self._brake_step = self._final_transfer_until = self._braking_supported_since = None
        self._brake_force_pending = self._walking_recovery = self._settling = False
        self._reverse_start = False
        self._command_shaper.reset()
        self._command_shaper.current = Go2Command(vx=command.vx)
        self.set_command(command)
        return True

    def resume_from_external_gait(self):
        """Land from live encoders without modifying the simulated physical state."""
        self._torque_mode_active = False
        self._stance_hold = None
        self._stance_hold_sample = None
        self._stance_hold_enabled = False
        self._bridge.reset()
        self._begin_stand_pose()

    def _begin_stand_pose(self) -> None:
        self._stand_shift = np.zeros(3)
        self._stand_contacts = ContactGatedGait()
        self._walking_recovery = False
        self._recovery_stable_since = None
        self._stand_weak = np.zeros(4)
        self._stand_recovery = False
        self._stand_trim_anchor=None
        self._brake_force_pending=False
        self._stand_check_started = None
        self._stand_quiet_since = None
        self._stand_releveled = False
        current=self._current_leg_pose()
        try:self._standing_q=self._in_place_pose(self._kin.stand_q)
        except ValueError as exc:
            self._pose_fault(current,exc)
            return
        if self._torque_mode_active and self._solver.backend == 'jax_mppi' and self._config.stand_kp > 0.:
            # A position servo commanded to the encoder angle supplies zero
            # static torque. Transfer the last supported wrench into its PD
            # reference before releasing force control.
            preload = self._tau_hold / self._config.stand_kp
            lower, upper = self._foot_lower.ravel(), self._foot_upper.ravel()
            current = np.clip(current + preload, lower, upper)
            self._standing_q = np.clip(self._standing_q + preload, lower, upper)
        self._pose_transition.begin(current, self._standing_q)
        self._pose_stage = "to_stand"
        self._active = False
        self._walk_started_s = None
        self._settling = False
        self._torque_mode_active = False
        self._entry_effort = None
        self._step_i = 0
        self._force_requested.fill(0.0)
        self._forces.fill(0.0)
        self._tau_filt.fill(0.0)
        self._tau_hold.fill(0.0)
        self._tau_limited.fill(0.0)
        self._tau_raw.fill(0.0)
        self._base_velocity_world = np.zeros(3)
        self._swing_starts.fill(0.0)
        self._touchdowns.fill(0.0)
        self._last_contacts.fill(1.0)
        self._set_stand_actuation()

    def _trim_standing_body(self) -> bool:
        """Resolve slow base commands without another swing or root-pose write.

        Keep the initial planted-foot frame through the whole correction. A
        bounded workspace exhaustion returns to normal walking for a new stance.
        """
        if getattr(self,'_stand_trim_anchor',None) is None:
            # Integrate from the loaded stand command. Re-leveling here
            # introduces a joint step even for an infinitesimal trim.
            feet=np.array([foot_position_body(i,q) for i,q in enumerate(self._standing_q.reshape(4,3))])
            self._stand_trim_anchor=feet
            self._stand_trim_displacement=np.zeros(3);self._stand_trim_yaw=0.
        feet=self._stand_trim_anchor
        c,s=np.cos(self._stand_trim_yaw),np.sin(self._stand_trim_yaw)
        velocity=np.array([c*self._cmd.vx-s*self._cmd.vy,s*self._cmd.vx+c*self._cmd.vy,0.])
        displacement=self._stand_trim_displacement+self._dt*velocity
        yaw=self._stand_trim_yaw+self._dt*self._cmd.yaw_rate
        # In forward trim the feet move aft relative to the heavy front
        # payload. Leave enough stance travel for the first stepping cycle.
        # For a loaded forward crawl, keep the first support exchange close
        # to the initial footprint. At fine parking speeds, reserve only the
        # travel expected during preparation and the first three gait cycles.
        if self._cmd.vx > 0. and getattr(self, '_payload', None) is not None:
            handoff_s = (self._config.pose_transition_s + self._config.ready_pose_s
                         + 3. / self._config.gait_hz)
            forward_limit = max(.015, .05 - self._cmd.vx * handoff_s)
            if displacement[0] > forward_limit:
                return False
        forward_reserve = min(.025, max(0., self._cmd.vx) / self._config.gait_hz)
        if np.linalg.norm(displacement[:2]) > .05 - forward_reserve or abs(yaw) > .1:
            return False
        try:target=planted_body_joint_target(feet,displacement,yaw,self._foot_lower,self._foot_upper)
        except ValueError:return False
        self._stand_trim_displacement=displacement;self._stand_trim_yaw=yaw
        self._standing_q=target
        self._stance_hold_enabled = True
        return True

    def _body_ready_to_stand(self) -> bool:
        """Retain zero-command balance control until actual motion settles."""
        q, dq = self._bridge.last_q, self._bridge.last_dq
        if q is None or dq is None or not np.isfinite(np.r_[q, dq]).all():
            return False
        tilt = Rotation.from_quat(q[3:7]).as_euler("xyz")[:2]
        return bool(np.linalg.norm(dq[:2]) < 0.08
                    and np.linalg.norm(dq[3:6]) < 0.3
                    and np.max(np.abs(tilt)) < 0.15)

    def _braking_support_stable(self) -> bool:
        gait = self._contact_gait
        ready = (np.all(gait.confirmed) and not gait.blocked
                 and np.all(gait.load >= 1.-1e-9)
                 and np.all(gait.contact_age >= .04-1e-9)
                 and self._body_ready_to_stand())
        if not ready:
            self._braking_supported_since = None
            return False
        if self._braking_supported_since is None:
            self._braking_supported_since = self._sim_time
        return self._sim_time-self._braking_supported_since >= .12

    def _guard_stand_return(self):
        """Keep watching actual support throughout position control, including releveling."""
        loads = self._normal_contact_forces()
        self._stand_weak = np.where(loads <= 5., self._stand_weak + self._dt, 0.)
        rotation = Rotation.from_quat(to_numpy_1d(self._entity.get_quat())[[1,2,3,0]])
        tilt = rotation.as_euler("xyz")[:2]
        rates = rotation.inv().apply(to_numpy_1d(self._entity.get_ang()))[:2]
        if (np.count_nonzero(self._stand_weak >= .04 - 1e-9) >= 2
                or np.max(np.abs(tilt)) > .15
                or np.max(np.abs(tilt + .12*rates)) > .15
                or np.max(self._stand_weak) >= .25):
            self._resume_stand_balance()
            return
        # Continue observing loaded feet while PD owns the actuator.
        self._stand_contacts.prime(loads, dt=self._dt)

        if not self._stand_recovery and loads.min() < _MIN_SUPPORT_FORCE_N and loads.sum() > 100.:
            # With an asymmetric final footprint a vertical foot extension
            # alone cannot move the gravity line back inside the stance.
            angles = self._current_leg_pose().reshape(4,3)
            feet = np.array([foot_position_body(i, q) for i, q in enumerate(angles)])
            shift = feet.mean(0) - np.average(feet, axis=0, weights=loads)
            shift[2] = 0.
            self._stand_shift = shift * min(.18, .035 / max(1e-9, np.linalg.norm(shift)))
            self._stand_shift_start = self._sim_time
            self._stand_recovery = True

    def _resume_stand_balance(self):
        # Abort interpolation before writing any PD command this tick.
        self._bridge.reset()
        if self._payload is not None:
            self._payload.reset()
        self._prediction = None
        self._solver.reset()
        self._contact_gait = self._stand_contacts
        self._was_searching.fill(False)
        self._brake_step = None
        self._brake_support_lost = False
        self._walking_recovery = self._brake_force_pending = self._settling = True
        self._braking_supported_since = self._recovery_stable_since = None
        # The legs already carry the body. Preserve full torque authority.
        self._walk_started_s = (self._sim_time - self._config.torque_warmup_s
                                - self._config.torque_ramp_s)
        self._active = True
        self._pose_stage = 'walk'
        self._stand_recovery = False

    def _support_stand_pose(self, pose):
        # Translate the loaded joint references, preserving the PD preload.
        blend = smoothstep_quintic((self._sim_time - self._stand_shift_start) / _STAND_SHIFT_S)
        feet = np.array([foot_position_body(i, q) for i, q in enumerate(pose.reshape(4, 3))])
        return anchored_joint_target(feet, blend*self._stand_shift, np.eye(3),
                                     self._foot_lower, self._foot_upper)

    def _check_stand_handoff(self) -> None:
        """Verify posture after closed-loop support, with one planted re-level."""
        if self._stand_check_started is None:
            self._stand_check_started = self._sim_time
        reader = self._state_reader
        snapshot = reader.read() if reader is not None else None
        q, dq = self._bridge.read_pin_q_dq(dt=self._dt, snapshot=snapshot)
        tilt = Rotation.from_quat(q[3:7]).as_euler('xyz')[:2]
        quiet = np.linalg.norm(dq[:3]) < .02 and np.linalg.norm(dq[3:6]) < .08
        loads = self._normal_contact_forces(snapshot=snapshot)
        support = loads > 5.
        support_mask = tuple(support)
        if support_mask != getattr(self, '_stand_support_mask', None):
            self._stand_quiet_since = None
            self._stand_support_mask = support_mask
        if quiet and np.count_nonzero(support) >= 3:
            if self._stand_quiet_since is None:
                self._stand_quiet_since = self._sim_time
            if self._sim_time-self._stand_quiet_since >= .12:
                if getattr(self, '_stand_recovery', False) and support.all():
                    self._standing_q = self._support_stand_pose(self._standing_q)
                    self._stand_recovery = False
                if support.all() and np.max(np.abs(tilt)) <= .06:
                    self._pose_stage = 'stand'
                    self._stance_hold_enabled = True
                    return
                if not self._stand_releveled and not getattr(self, '_stand_recovery', False):
                    try:
                        start = q[7:19]
                        if support.all():
                            level = self._in_place_pose(self._kin.stand_q)
                            # A quiet loaded PD stance already needs a motor
                            # offset to support gravity. Keep that preload
                            # through the correction instead of unloading it.
                            start = self._standing_q.copy()
                            self._standing_q = np.clip(level + (start - q[7:19]),
                                self._foot_lower.ravel(), self._foot_upper.ravel())
                        else:
                            self._standing_q = self._in_place_pose(self._kin.stand_q, support=support)
                    except ValueError as exc:
                        self._pose_fault(q[7:19], exc)
                        return
                    self._stand_releveled = True
                    self._stand_quiet_since = None
                    self._pose_transition.begin(start, self._standing_q)
        else:
            self._stand_quiet_since = None
        if self._sim_time-self._stand_check_started > 2.:
            self._pose_fault(q[7:19], RuntimeError(f'Go2 did not settle into a supported level stand: tilt={tilt.round(3)}, loads={loads.round(1)}, quiet={quiet}, releveled={self._stand_releveled}'))

    def _reset_standing_reference(self) -> None:
        # Enable feedback at boot and reset. Reference capture still waits for
        # four loaded feet and a quiet body, never the airborne spawn pose.
        self._standing_q = self._kin.stand_q.copy()
        self._stance_hold_enabled = True
        self._stance_hold = None
        self._stance_hold_sample = None

    def enable_supported_stand(self) -> None:
        # Preserve the heading, support reference and accumulated load trim
        # when Hug starts after a settled stand.
        if (self._pose_stage == "stand" and not self._faulted
                and self._command_shaper.target.is_idle(1e-9)):
            self._stance_hold_enabled = True

    def _hold_standing_body(self, nominal):
        if not getattr(self, '_stance_hold_enabled', False):
            return nominal
        hold = self._stance_hold
        last = self._stance_hold_sample
        elapsed = None if last is None else self._sim_time - last
        if elapsed is not None and elapsed < .05 - 1e-9:
            return nominal if hold is None else hold.command
        self._stance_hold_sample = self._sim_time
        reader = self._state_reader
        snapshot = reader.read() if reader is not None else None
        q, dq = self._bridge.read_pin_q_dq(dt=elapsed, snapshot=snapshot)
        if not np.all(self._normal_contact_forces(snapshot=snapshot) > 5.):
            return nominal if hold is None else hold.command
        rotation = Rotation.from_quat(q[3:7])
        speed = np.linalg.norm(dq[:3])
        spin = np.linalg.norm(dq[3:6])
        settled = speed < .001 and spin < .01
        if hold is None:
            if speed < .01 and spin < .05:
                self._stance_hold = PlantedStanceHold(nominal, q[:3], rotation, settled=settled)
            return nominal
        return hold.update(q[:3], rotation, elapsed, self._foot_lower, self._foot_upper, settled=settled)


class _WalkingState:
    """Build the measured walking state and foot placement references for the solver."""

    def _loaded_footprint_scale(self, forward_command):
        if getattr(self, '_trim_needs_step', False):
            return 1.
        if forward_command < 0. and getattr(self, '_reverse_start', False):
            return min(1., -forward_command / .08)
        return 0.

    def _predict_touchdowns(self, base, yaw_rotation, velocity, desired_world,
                           command_body, yaw_rate, remaining_swing_s, stance_duration_s,
                           *, base_rotation=None, com_forward=0.):
        if self._solver.backend == 'jax_mppi':
            preview_shaper = _foothold_command_preview(self._command_shaper, yaw_rate,
                blocked=bool(getattr(getattr(self, '_contact_gait', None), 'blocked', False)))
            offsets = self._nominal_foot_offsets_body
            scale = self._loaded_footprint_scale(command_body[0])
            if com_forward > 0. and scale:
                # Bias the backing or crawl footprint toward the loaded COM.
                shift = min(com_forward, .04) * scale
                offsets = offsets.copy()
                offsets[:, 0] += shift
            candidates, landing, end = accelerating_touchdown_candidates(
                base, offsets, yaw_rotation=yaw_rotation,
                velocity_world=velocity, command_shaper=preview_shaper,
                yaw_rate=yaw_rate, remaining_swing_s=remaining_swing_s,
                stance_duration_s=stance_duration_s,
                placement_scale=float(self._config.foot_placement_scale),
                body_height_m=float(self._config.z_pos_des_m),
            )
            rotation = np.asarray(yaw_rotation if base_rotation is None else base_rotation)
            bases = np.empty((4, 2, 3), dtype=landing.dtype)
            bases[:, 0], bases[:, 1] = landing, end
            # The planar preview already validated the landing and support
            # times. Only a held zero yaw rate guarantees no heading change
            # throughout acceleration. Keep the original timing for turns.
            if (preview_shaper.current.yaw_rate == preview_shaper.target.yaw_rate == 0.
                    and stance_duration_s >= 0. and rotation.shape == (3, 3)
                    and rotation.dtype == np.float64):
                rotations = np.empty((4, 2, 3, 3))
                rotations[:] = rotation
                return candidates, bases, rotations
            times = np.asarray(remaining_swing_s, dtype=float)
            if times.shape != (4,):
                times = np.broadcast_to(times, (4,))
            heading = preview_shaper.preview_yaw_displacement(
                np.concatenate((times, times + float(stance_duration_s) + .06))).reshape(2, 4).T
            if not heading.any() and rotation.shape == (3, 3) and rotation.dtype == np.float64:
                rotations = np.broadcast_to(rotation, (4, 2, 3, 3)).copy()
                return candidates, bases, rotations
            sine, cosine = np.sin(heading)[..., None], np.cos(heading)[..., None]
            rotations = np.stack((cosine*rotation[0]-sine*rotation[1],
                                  sine*rotation[0]+cosine*rotation[1],
                                  np.broadcast_to(rotation[2], (4, 2, 3))), axis=-2)
            return candidates, bases, rotations
        placements = touchdown_offsets_body(
            self._nominal_foot_offsets_body, command_body=command_body,
            yaw_rate=yaw_rate, half_stance_s=.5*stance_duration_s,
            placement_scale=float(self._config.foot_placement_scale),
        )
        candidates = touchdown_candidates_world(
            base, placements, yaw_rotation=yaw_rotation, velocity_world=velocity,
            desired_velocity_world=desired_world, remaining_swing_s=remaining_swing_s,
        )
        candidates[:, 2] = .025
        return candidates, None, None

    def read_walk_snapshot(self):
        if self._pose_stage != "walk" or self._state_reader is None:
            return None
        try:
            return self._state_reader.read()
        except Exception:
            # Optional telemetry prefetch. The control read inside _step owns
            # the fault latch and safe stand if this measurement still fails.
            return None

    def _transfer_com(self, q, dq, state_args):
        pin = self._pin
        pin.centerOfMass(self._model, self._data, q, dq)
        center, speed = np.asarray(self._data.com[0]), np.asarray(self._data.vcom[0])
        if self._payload is not None:
            load = self._payload.measure(include_inertia=False, **state_args)
            if load is not None:
                fraction = load.mass_kg / (self._data.mass[0] + load.mass_kg)
                center = center + fraction * (load.com_world - center)
                speed = speed + fraction * (load.vel_world - speed)
        return center, speed

    def _sample(self, snapshot=None) -> tuple[PyMpcInput | _TorqueTick, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pin = self._pin
        reader = getattr(self, '_state_reader', None)
        state_args = {} if reader is None else dict(snapshot=snapshot if snapshot is not None else reader.read())
        q, dq = self._bridge.read_pin_q_dq(dt=self._dt, **state_args)
        rot = getattr(self._bridge, 'base_rotation', None)
        self._bridge.last_q = q.copy()
        self._bridge.last_dq = dq.copy()
        if rot is None:
            rot = Rotation.from_quat(q[3:7])
        rot_m = rot.as_matrix()
        rpy = rot.as_euler("xyz")
        if reader is not None:
            snapshot = state_args['snapshot']
            feet = snapshot.pos[self._foot_link_indices]
        else:
            pin.forwardKinematics(self._model, self._data, q)
            feet = np.array([pin.updateFramePlacement(self._model, self._data, frame).translation
                             for frame in self._frames])
        command_scale = self._command_scale()
        vx = float(self._cmd.vx) * command_scale
        vy = float(self._cmd.vy) * command_scale
        yaw_rate = float(self._cmd.yaw_rate) * command_scale
        cmd_body = np.array((vx, vy, 0.0))
        # WASD requests a horizontal body-frame velocity; body pitch/roll must
        # not turn a forward command into a requested vertical velocity.
        yaw_rot = _yaw_matrix(float(rpy[2]))
        cmd_world = yaw_rot @ cmd_body
        # Actual support feedback is required even with CSV diagnostics off.
        base_velocity_world = rot_m @ dq[:3]
        liftoff_ready = True
        posture_ready = None
        if self._solver.backend == 'jax_mppi':
            posture_ready, rates = _liftoff_attitude(rpy, dq[3:6])
            liftoff_ready = posture_ready and not slow_step_needs_braking(cmd_world[:2], base_velocity_world[:2])
        normal = self._normal_contact_forces(**state_args)
        recovering = getattr(self, '_walking_recovery', False)
        if self._solver.backend == 'jax_mppi':
            gait = self._contact_gait
            supported = (normal > 5.) & (feet[:, 2] <= _MAX_GROUND_FOOT_HEIGHT_M)
            if recovering:
                stable = (np.all(gait.confirmed & (gait.load >= 1.-1e-9)
                                 & (gait.contact_age >= .04-1e-9))
                          and posture_ready)
                if not stable:
                    self._recovery_stable_since = None
                elif getattr(self, '_recovery_stable_since', None) is None:
                    self._recovery_stable_since = self._sim_time
                elif self._sim_time-self._recovery_stable_since >= .12:
                    recovering = False
                    self._recovery_stable_since = None
                    held = self._command_shaper.target
                    if not held.is_idle(1e-9):
                        self._command_shaper.reset()
                        self._command_shaper.set_target(held)
                        self._cmd = Go2Command()
                        cmd_body = np.zeros(3)
                        cmd_world = np.zeros(3)
                        yaw_rate = 0.
            else:
                remaining = gait.swing_remaining[~supported]
                recovering = walking_recovery_required(
                    rpy[:2], rates, bool(remaining.size),
                    .10 + (float(np.min(remaining)) if remaining.size else 0.))
                if recovering:
                    self._brake_force_pending = True
            self._walking_recovery = recovering
            if recovering:
                cmd_body = np.zeros(3)
                cmd_world = np.zeros(3)
                yaw_rate = 0.
        # Evaluate geometry before the gait consumes the handover. Previewing
        # payload without dt leaves its velocity history for the normal sample.
        capture_walk = (self._solver.backend == "jax_mppi" and not recovering
                        and not self._balance_only() and cmd_body[0] != 0. and vy == 0. and yaw_rate != 0.)
        if capture_walk and liftoff_ready:
            hz, duty = self._config.gait_hz, self._config.gait_duty
            now = self._contact_gait.time
            proposed = _planned_support((now + self._dt) * hz, duty)
            if duty > .5 and np.any(_planned_support(now * hz, duty) & ~proposed):
                center, speed = self._transfer_com(q, dq, state_args)
                axis, point, _ = trailing_capture(center, speed, yaw_rot[:, 0], vx)
                liftoff_ready = np.max((feet[proposed] - point) @ axis) >= .01
        final_transfer = False
        deadline = getattr(self, '_final_transfer_until', None)
        if deadline is not None:
            if self._settling and not recovering and self._sim_time < deadline:
                center, speed = self._transfer_com(q, dq, state_args)
                final_transfer = needs_final_transfer(feet, center, speed, yaw_rot[:, 0], self._cmd.vx)
                if final_transfer:
                    # The velocity reference is zero for the braking wrench.
                    # Classify the step by the decelerating motion command.
                    if posture_ready is None:
                        posture_ready = body_ready_for_liftoff(rpy, dq[3:6])
                    liftoff_ready = (posture_ready and not
                        slow_step_needs_braking([self._cmd.vx, 0.], base_velocity_world[:2]))
            if not final_transfer:
                self._final_transfer_until = None
        contacts = self._contact_gait.update(
            normal, dt=self._dt,
            gait_hz=float(self._config.gait_hz),
            duty=float(self._config.gait_duty),
            horizon_dt=self._solver.dt,
            horizon=self._solver.horizon,
            settling=(self._balance_only() and not final_transfer) or recovering,
            foot_heights=feet[:, 2],
            support_handover=self._solver.backend == 'jax_mppi',
            liftoff_ready=liftoff_ready,
            need_horizon=self._needs_force_horizon,
        )
        if final_transfer and np.any(self._contact_gait.swing_remaining > 0.):
            self._final_transfer_until = None
        solving = contacts.shape[1] > 1
        swing_previous = self._swing_previous_contacts(contacts[:, 0])
        liftoff = (contacts[:, 0] == 0) & (swing_previous == 1)
        lifting = liftoff.any()
        com = vel = None
        if solving:
            # CCRBA already computes the world joint Jacobian, CoM and momentum.
            pin.ccrba(self._model, self._data, q, dq)
            com = np.asarray(self._data.com[0], dtype=float).copy()
            vel = np.asarray(self._data.hg.linear) / self._data.Ig.mass
            if self._payload is not None:
                state = SimpleNamespace(data=self._data, pos_com_world=com, vel_com_world=vel)
                self._payload.apply(state, dt=self._dt, **state_args)
                com = np.asarray(state.pos_com_world, dtype=float).copy()
                vel = np.asarray(state.vel_com_world, dtype=float).copy()
        else:
            pin.computeJointJacobians(self._model, self._data, q)
            touchdown_needs_com = lifting and (
                capture_walk or self._solver.backend != "jax_mppi" or
                (self._payload is not None and self._loaded_footprint_scale(cmd_body[0]) > 0.))
            if touchdown_needs_com or self._gravity_candidate(contacts[:, 0], dq[3:6], dq[6:18]):
                pin.centerOfMass(self._model, self._data, q, dq)
                com = np.asarray(self._data.com[0])
                vel = np.asarray(self._data.vcom[0])
                if self._payload is not None:
                    load = self._payload.measure(dt=self._dt, include_inertia=False, **state_args)
                    if load is not None:
                        mass = self._data.mass[0]
                        com = (mass * com + load.mass_kg * load.com_world) / (mass + load.mass_kg)
                        vel = (mass * vel + load.mass_kg * load.vel_world) / (mass + load.mass_kg)
            elif self._payload is not None:
                self._payload.observe_without_dynamics(dt=self._dt, **state_args)
        foot_j = np.array([pin.getFrameJacobian(self._model, self._data, frame,
                           pin.LOCAL_WORLD_ALIGNED)[:3] for frame in self._frames])
        foot_vel = (foot_j @ dq if reader is None or self._bridge.used_pose_difference
                    else snapshot.vel[self._foot_link_indices])
        jacobians = np.array([j[:, 6 + 3*i:9 + 3*i] for i, j in enumerate(foot_j)])
        com_forward = (float(rot_m[:, 0] @ (com - q[:3]))
                       if self._payload is not None and com is not None else 0.)
        if solving:
            horizon_t = 0.5 * self._solver.horizon * self._solver.dt
            ref_com = com + horizon_t * cmd_world
            ref_com[2] = payload_aware_com_height(
                float(com[2]),
                float(self._config.z_pos_des_m),
                payload_active=self._payload is not None,
                base_height=float(q[2]),
            )
            ref_rpy = rpy.copy()
            ref_rpy[0:2] = 0.0
            ref_rpy[2] += horizon_t * yaw_rate
            ref_angular_velocity = np.array((0.0, 0.0, yaw_rate))
        if self._contact_gait.blocked:
            cmd_world = np.zeros(3)
            if solving:
                ref_com[:2] = com[:2]
                ref_rpy[2] = rpy[2]
            if (self._solver.backend == 'jax_mppi'
                    and not getattr(self._contact_gait, 'posture_hold', False)):
                # Like attained translation, keep existing same-command yaw
                # through ordinary landing confirmation. Repeatedly braking
                # it contradicts the curved foothold forecast. Use xyz Euler
                # yaw rate, then map world-Z rotation back to the body frame.
                attained_yaw = (np.sin(rpy[0])*dq[4]+np.cos(rpy[0])*dq[5])/np.cos(rpy[1])
                direction = np.sign(yaw_rate)
                yaw_rate = direction*float(np.clip(direction*attained_yaw, 0., abs(yaw_rate)))
            else:
                yaw_rate = 0.0
            if solving:
                ref_angular_velocity = rot_m.T @ np.array((0.0, 0.0, yaw_rate))
        stance_duration_s = float(self._config.gait_duty / self._config.gait_hz)
        self._base_velocity_world = base_velocity_world.copy()
        candidates = feet
        # Rearward drift needs intervention only as forward progress fades.
        # In reverse the loaded front feet have less room even on step one.
        capture = None
        if capture_walk and com is not None and (vx < 0. or (
                vx > .35 and base_velocity_world @ yaw_rot[:, 0] < .35)):
            capture = trailing_capture(com, vel, yaw_rot[:, 0], vx)
        if lifting:
            candidates, predicted_bases, predicted_rotations = self._predict_touchdowns(
                q[:3], yaw_rot,
                base_velocity_world if self._solver.backend == 'jax_mppi' else vel,
                cmd_world, cmd_body, yaw_rate, self._contact_gait.swing_remaining,
                stance_duration_s, base_rotation=rot_m, com_forward=com_forward,
            )
            if final_transfer:
                # Aim for the nominal footprint at the predicted stopping
                # position. Planted feet and previously latched swings stay put.
                stop = q[:3] + base_velocity_world * math.sqrt(center[2] / 9.81)
                stop[2] = self._config.z_pos_des_m
                candidates = stop + self._nominal_foot_offsets_body @ yaw_rot.T
                candidates[:, 2] = _GROUND_FOOT_HEIGHT_M
                predicted_bases[:] = stop
                predicted_rotations[:] = yaw_rot
            if capture is not None:
                protect_trailing_reach(candidates, capture, vel, self._contact_gait.swing_remaining)
                limit_capture_forecast(predicted_bases, yaw_rot[:, 0], vx, base_velocity_world,
                                       self._contact_gait.swing_remaining, stance_duration_s)
            for i in np.flatnonzero(liftoff):
                projected, feasible = stance_end_foothold(
                    i, candidates[i], q[:3], rot_m, base_velocity_world, cmd_world,
                    self._contact_gait.swing_remaining[i], stance_duration_s,
                    self._foot_lower[i], self._foot_upper[i],
                    predicted_base_positions=(None if predicted_bases is None else predicted_bases[i]),
                    predicted_base_rotations=(None if predicted_rotations is None else predicted_rotations[i]),
                )
                candidates[i] = (projected if feasible
                                 else self._reachable_target(i, candidates[i]))
        footholds = planned_footholds(
            feet, candidates, contacts[:, 0], swing_previous, self._touchdowns,
        )
        preview = footholds
        if self._solver.backend == "jax_mppi" and solving:
            future_s = future_touchdown_times(
                contacts, gait_time=self._gait_time(), gait_hz=float(self._config.gait_hz),
            )
            if future_s.any():
                preview = footholds.copy()
                future, future_bases, future_rotations = self._predict_touchdowns(
                    q[:3], yaw_rot, base_velocity_world, cmd_world, cmd_body,
                    yaw_rate, future_s, stance_duration_s, base_rotation=rot_m, com_forward=com_forward,
                )
                if capture is not None:
                    protect_trailing_reach(future, capture, vel, future_s)
                    limit_capture_forecast(future_bases, yaw_rot[:, 0], vx, base_velocity_world,
                                           future_s, stance_duration_s)
                for i in np.flatnonzero(future_s):
                    predicted_base = future_bases[i, 0]
                    projected, feasible = stance_end_foothold(
                        int(i), future[i], q[:3], rot_m, base_velocity_world,
                        cmd_world, future_s[i], stance_duration_s,
                        self._foot_lower[i], self._foot_upper[i],
                        predicted_base_positions=future_bases[i],
                        predicted_base_rotations=future_rotations[i],
                    )
                    if not feasible:
                        projected, feasible = project_ground_target(
                            int(i), future[i], predicted_base, future_rotations[i, 0],
                            self._foot_lower[i], self._foot_upper[i],
                        )
                    preview[i] = projected if feasible else future[i]
        # Track chassis progress in the world frame. The normal velocity MPC
        # reanchors its COM target every tick, so a first-stride excursion
        # otherwise leaves no position error for the next supported stride.
        if (self._payload is not None and getattr(self, '_trim_needs_step', False)
                and self._command_shaper.target.vx > 0. and not self._settling and not recovering):
            intended = (yaw_rot @ cmd_body)[:2]
            if self._crawl_reference_xy is None:
                self._crawl_reference_xy = q[:2].copy()
            error = self._crawl_reference_xy + intended * self._dt - q[:2]
            error *= min(1., .05 / max(1e-12, np.linalg.norm(error)))
            self._crawl_reference_xy = q[:2] + error
            if not self._contact_gait.blocked:
                correction = 2. * error
                correction *= min(1., np.linalg.norm(intended) / max(1e-12, np.linalg.norm(correction)))
                cmd_world[:2] += correction
                if solving:
                    ref_com[:2] += horizon_t * correction
        else:
            self._crawl_reference_xy = None
        if not solving:
            return _TorqueTick(contacts, footholds, rpy, dq[3:6], vel), feet, foot_vel, jacobians, dq[6:18]
        mass = float(self._data.Ig.mass)
        inertia_body = rot_m.T @ np.asarray(self._data.Ig.inertia) @ rot_m
        sample = PyMpcInput(
            com_position=com,
            com_velocity=vel,
            rpy=rpy,
            angular_velocity_body=dq[3:6],
            feet_world=feet,
            desired_com_position=ref_com,
            desired_com_velocity=cmd_world,
            desired_rpy=ref_rpy,
            desired_angular_velocity_body=ref_angular_velocity,
            footholds_world=footholds,
            preview_footholds_world=preview,
            contacts=contacts,
            support_loads=self._contact_gait.load.copy(),
            actuation_scales=self._actuation_scale_horizon(),
            support_force_floor_n=(_MIN_SUPPORT_FORCE_N if self._solver.backend == "jax_mppi" else 0.),
            landing_search=self._contact_gait.search.copy(),
            hip_offsets_com_body=(np.array([HIP_OFFSET_BODY[leg] for leg in _LEGS])
                                  + (rot_m.T @ (q[:3] - com))[None, :]),
            mass_kg=mass,
            inertia_body=inertia_body,
            simulation_time_s=self._sim_time,
        )
        sample = self._walking_reference(sample)
        return sample, feet, foot_vel, jacobians, dq[6:18]

    def _walking_reference(self, sample: PyMpcInput) -> PyMpcInput:
        if self._solver.backend != 'jax_mppi' or self._settling or getattr(self, '_walking_recovery', False):
            return sample
        sample = trailing_crouch_reference(sample, command_vx=float(self._cmd.vx),
                                           crouch_m=_WALK_TRAILING_CROUCH_M)
        if getattr(self._contact_gait, 'posture_hold', False):
            # Existing contact handovers retain attained translation. A body
            # recovery hold must instead brake before exhausting stance reach;
            # _sample already supplied the blocked zero-velocity reference.
            return sample
        if not self._contact_gait.blocked:
            return sample
        command_world = _horizontal_command(sample.rpy[2], self._cmd)
        return landing_velocity_reference(sample, blocked=self._contact_gait.blocked,
            actual_velocity=self._base_velocity_world, command_world=command_world,
            horizon_s=.5*self._solver.horizon*self._solver.dt)

    def _reachable_target(self, leg: int, target: np.ndarray, *, max_shift=None) -> np.ndarray:
        q = self._bridge.last_q
        projected, feasible = project_ground_target(
            leg, target, q[:3], Rotation.from_quat(q[3:7]).as_matrix(),
            self._foot_lower[leg], self._foot_upper[leg],
        )
        if not feasible:
            return target.copy()  # Contact timeout remains authoritative.
        delta = projected - target
        if max_shift is not None:
            delta *= min(1., max_shift / max(np.linalg.norm(delta), 1e-12))
        return target + delta

    def capture_physics_contacts(self) -> None:
        reader = getattr(self, '_state_reader', None)
        if reader is not None:
            reader.capture_physics_contacts()

    @cached_property
    def _foot_link_indices(self):
        return [self._entity.get_link(f"{leg.value}_foot").idx_local for leg in _LEGS]

    def _normal_contact_forces(self, *, snapshot=None) -> np.ndarray:
        if snapshot is None:
            reader = getattr(self, '_state_reader', None)
            value = (reader.contact_forces() if reader is not None
                     else self._entity.get_links_net_contact_force())
            forces = to_numpy_1d(value).reshape(-1, 3)
        else:
            if snapshot.entity is not self._entity:
                raise ValueError('GO2 contact snapshot belongs to another entity')
            forces = snapshot.contact_force
        return forces[self._foot_link_indices, 2].copy()


def _stance_lstsq(matrices, rhs):
    """Solve validated 3x3 leg systems with one LAPACK solve per leg."""
    if np.__version__ == "1.26.4":
        # NumPy's public lstsq only accepts one matrix. The Sim lock pins
        # this square-system driver, its float64 signature and error handler.
        from numpy.linalg import _umath_linalg
        from numpy.linalg.linalg import get_linalg_error_extobj, _raise_linalgerror_lstsq

        errors = get_linalg_error_extobj(_raise_linalgerror_lstsq)
        solutions = _umath_linalg.lstsq_m(
            matrices, rhs[..., None], 1e-3, signature="ddd->ddid", extobj=errors
        )[0]
        return solutions[..., 0]
    return np.stack([np.linalg.lstsq(j, b, rcond=1e-3)[0]
                     for j, b in zip(matrices, rhs)])


def _filter_weight(value: float) -> float:
    # Preserve NaN propagation, including when a configuration is invalid.
    return min(max(float(value), .05), 1.)


class _LegTorques:
    """Schedule contact force prediction and compute stance and swing torques."""

    def _force_solve_due(self, contacts) -> bool:
        return bool(np.asarray(contacts).any()) and (
            getattr(self, '_brake_force_pending', False)
            or self._step_i % self._solve_stride == 0
            or not np.array_equal(contacts, self._last_contacts)
        )

    def _can_predict(self, contacts):
        return (getattr(self, "_lookahead", False) and not self._settling and not getattr(self, '_walking_recovery', False)
                and not self._command_shaper.target.is_idle(1e-9)
                and not self._brake_force_pending and np.any(contacts)
                and np.array_equal(contacts, self._last_contacts)
                and (self._step_i + 1) % self._solve_stride == 0)

    def _needs_force_horizon(self, contacts):
        self._predicted_force = None
        pending = getattr(self, "_prediction", None)
        self._prediction = None
        if pending is not None:
            if (not self._settling and not getattr(self, '_walking_recovery', False) and not self._brake_force_pending
                    and pending.tag.matches(self._prediction_tag(contacts, self._step_i), self._dt)):
                try:
                    self._predicted_force = pending.receive()
                except NoFiniteTrajectory:
                    pass  # Build a full measured sample for the synchronous recovery.
            if self._predicted_force is None:
                self.lookahead_counts["discarded"] += 1
        return ((self._predicted_force is None and self._force_solve_due(contacts))
                or self._can_predict(contacts))

    def _prediction_tag(self, contacts, tick):
        return _PredictionTag(tick, tuple(contacts), self._contact_gait.blocked,
                              tuple(self._contact_gait.search), self._command_shaper.target)

    def _predict_force_input(self, sample):
        dt = self._dt
        forces = self._forces * (self._contact_gait.load * self._torque_scale())[:, None]
        acceleration = forces.sum(axis=0) / sample.mass_kg - [0., 0., 9.81]
        displacement = dt * sample.com_velocity + .5 * dt**2 * acceleration
        rot = Rotation.from_euler("xyz", sample.rpy)
        omega = sample.angular_velocity_body
        moment = np.cross(sample.feet_world - sample.com_position, forces).sum(axis=0)
        angular_accel = np.linalg.solve(sample.inertia_body,
            rot.inv().apply(moment) - np.cross(omega, sample.inertia_body @ omega))
        next_rot = rot * Rotation.from_rotvec(dt * omega + .5 * dt**2 * angular_accel)
        reference = sample.desired_com_position.copy()
        reference[:2] += displacement[:2]
        return replace(sample, com_position=sample.com_position + displacement,
                       com_velocity=sample.com_velocity + dt * acceleration,
                       rpy=next_rot.as_euler("xyz"), angular_velocity_body=omega + dt * angular_accel,
                       desired_com_position=reference, simulation_time_s=sample.simulation_time_s + dt)

    def _gravity_candidate(self, contacts, angular_velocity, joint_vel):
        return bool(
            self._settling and np.all(contacts == 1.)
            and np.all(self._contact_gait.load >= 1.-1e-9)
            and np.linalg.norm(angular_velocity) < .15
            and np.max(np.abs(joint_vel)) < .5
            and self._solver.backend == "jax_mppi"
        )

    def _torques(self, sample: PyMpcInput | _TorqueTick, feet: np.ndarray, foot_vel: np.ndarray,
                 jacobians: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
        contacts = sample.contacts[:, 0]
        step = getattr(self, '_brake_step', None)
        recovering = getattr(self, '_walking_recovery', False)
        if step is not None and (not (self._settling or recovering) or not self._contact_gait.search[step.leg]):
            self._brake_step = None
        elif step is not None and (self._contact_gait.observed_normal[step.leg] > 5.
                                   and self._contact_gait.observed_heights[step.leg] <= _MAX_GROUND_FOOT_HEIGHT_M):
            # End the arc at first ground evidence; the ordinary confirmation
            # window still owns admission to stance.
            self._search_targets[step.leg] = feet[step.leg]
            self._search_min_z[step.leg] = feet[step.leg, 2]-.04
            self._brake_step = None
        if recovering:
            self._brake_support_lost = True
        elif not getattr(self, '_settling', False):
            self._brake_support_lost = False
        elif np.any(self._contact_gait.search & (self._last_contacts == 1)):
            self._brake_support_lost = True
        elif np.all(contacts):
            self._brake_support_lost = False
        auxiliary = self._aux_pd_torque(joint_vel)
        auxiliary += self._stance_damping_reference(sample, jacobians)
        static_gravity = (self._gravity_candidate(contacts, sample.angular_velocity_body, joint_vel)
                          and np.linalg.norm(sample.com_velocity) < .08)
        if static_gravity:
            gravity = np.asarray(self._pin.computeGeneralizedGravity(
                self._model, self._data, self._bridge.last_q))[6:18]
        swing_previous = self._swing_previous_contacts(contacts)
        support_changed = not np.array_equal(contacts, self._last_contacts)
        fresh_distribution = support_changed or (self._solver.backend == 'jax_mppi'
            and (self._step_i == 0 or getattr(self,'_brake_force_pending',False)))
        # A force solution is valid only for the support set it was solved for.
        # In particular a newly grounded foot must not reuse its swing zero.
        predicted = getattr(self, "_predicted_force", None)
        self._predicted_force = None
        predict = self._can_predict(contacts)
        due = self._force_solve_due(contacts)
        # A measured solve already requires at least one supporting foot.
        if not due and not contacts.any():
            self._force_requested.fill(0.0)
            self._forces.fill(0.0)
        elif due or predict:
            started = time.perf_counter()
            solver_sample = sample
            if self._solver.backend == 'jax_mppi':
                raw_bias = -.5*joint_vel + (gravity if static_gravity else 0.)
                support_dofs = np.repeat(contacts == 1., 3)
                gains = (sample.actuation_scales if getattr(sample, 'actuation_scales', None) is not None else
                         np.full(sample.contacts.shape[1], self._torque_scale()))
                bounds = support_actuator_constraints(jacobians,
                    np.where(support_dofs, raw_bias, 0.), np.where(support_dofs, auxiliary, 0.),
                    self._tau_lim, gains, compact=True)
                if (getattr(self, '_brake_support_lost', False)
                        and getattr(self, '_brake_step', None) is None
                        and np.any(self._contact_gait.search)):
                    free = self._contact_gait.search & (self._contact_gait.observed_normal <= 2.)
                    base_q = self._bridge.last_q
                    self._brake_step = choose_brake_step(
                        sample, feet, free, contacts*self._contact_gait.load*gains[0],
                        bounds.first_stage(), gains[0], self._config, base_q[:3],
                        Rotation.from_quat(base_q[3:7]).as_matrix(), self._nominal_foot_offsets_body,
                        self._foot_lower, self._foot_upper, _GROUND_FOOT_HEIGHT_M, self._sim_time,
                        .30-self._contact_gait.missing_age)
                    if self._brake_step is not None:
                        print(f"[go2_pympc] brake recovery leg={_LEGS[self._brake_step.leg].value} "
                              f"sim_time={self._sim_time:.3f} support={contacts.tolist()} "
                              f"wrench_fraction={self._brake_step.existing_fraction:.3f}"
                              f"->{self._brake_step.recovered_fraction:.3f} target={self._brake_step.target.tolist()}")
                if predicted is None:
                    solver_sample = replace(sample, motor_bounds=bounds)
            if predict and np.array_equal(sample.contacts[:, 1], contacts):
                future = self._predict_force_input(solver_sample)
                tag = self._prediction_tag(contacts, self._step_i + 1)
                receive, wait = self._solver.prepare_prediction(future)
                self._prediction = _ForcePrediction(tag, receive, wait)
                self.lookahead_counts["submitted"] += 1
        receive_force = None
        if due and predicted is None and self._solver.backend == "jax_mppi":
            dispatch = getattr(self._solver, "dispatch_measured", None)
            if dispatch is not None:
                receive_force = dispatch(solver_sample)
        try:
            tau, free_swing = self._airborne_torques(
                sample, contacts, swing_previous, feet, foot_vel, jacobians, joint_vel)
            # Reproject the previous forces into this tick's motor limits while
            # the GPU solves. No new force or controller state is committed here.
            if due and not fresh_distribution:
                history = self._forces
                if self._solver.backend == "jax_mppi":
                    history = project_support_motor_limits(np, history,
                        self._contact_gait.load*gains[0], *bounds.first_stage())
                force_weight = _filter_weight(self._config.force_filter_alpha)
                force_history = (1. - force_weight) * history

            # Stage only local values while the measured solve is in flight.
            # A new support set never consumes the previous torque history.
            if not fresh_distribution:
                torque_weight = _filter_weight(self._config.tau_filter_alpha)
                torque_history = (1. - torque_weight) * self._tau_filt
            swing_dofs = np.repeat(contacts == 0, 3)
            auxiliary[swing_dofs] = 0.
            lower_limit = -self._tau_lim
            torque_scale = self._torque_scale()
            stance = []
            for i in range(4):
                if contacts[i] == 1:
                    sl = slice(3 * i, 3 * i + 3)
                    stance.append((i, sl, -jacobians[i].T, .5 * joint_vel[sl]))
        except Exception:
            # Fault handling may immediately enter Genesis. Finish submitted device work first.
            if receive_force is not None:
                receive_force()
            raise
        if due:
            if predicted is not None:
                self._force_requested = project_support_motor_limits(np, predicted,
                    self._contact_gait.load*gains[0], *bounds.first_stage())
                self.lookahead_counts["applied"] += 1
            else:
                self._force_requested = receive_force() if receive_force is not None else self._solver.solve(solver_sample)
                if getattr(self, "_lookahead", False):
                    self.lookahead_counts["synchronous"] += 1
            self._brake_force_pending = False
            # The previous distribution balances a different support set.
            # Blending it across liftoff loses its removed foot's force/moment;
            # at touchdown it also mixes the new support with a swing zero.
            # Start the new support phase with its freshly solved distribution.
            filtered = (
                self._force_requested.copy() if fresh_distribution
                else force_weight * self._force_requested + force_history
            )
            mu = float(self._config.optimization_friction)
            fz_max = float(self._config.fz_max_n)
            clip_contact_forces(filtered, contacts, mu, fz_max)
            self._forces = filtered
            if self._timing_sink is not None:
                self._timing_sink("go2_pympc_solve", time.perf_counter() - started)
        if self._solver.backend == "jax_mppi":
            self._set_swing_damping(free_swing)
        for i, sl, mapping, drag in stance:
            tau[sl] = mapping @ (self._forces[i] * self._contact_gait.load[i])
            if static_gravity:
                tau[sl] += gravity[sl]
            tau[sl] -= drag
        self._was_searching = self._contact_gait.search.copy()
        self._last_contacts = contacts.copy()
        if not np.isfinite(tau).all():
            raise RuntimeError("PyMPC produced nonfinite joint torque")
        self._tau_raw = tau.copy()
        tau = np.clip(tau, lower_limit, self._tau_lim)
        tau = tau * torque_scale + auxiliary
        self._tau_limited = np.clip(tau, lower_limit, self._tau_lim)
        # All stance legs may redistribute load at a contact change. Do not
        # reintroduce the obsolete support distribution through torque history.
        self._tau_filt = (
            self._tau_limited.copy() if fresh_distribution
            else torque_weight * self._tau_limited + torque_history
        )
        # Do not drag the preceding support torque through a short swing.
        # Preserve the same local force/torque limits in both support modes.
        self._tau_filt[swing_dofs] = self._tau_limited[swing_dofs]
        return self._tau_filt.copy()

    def _airborne_torques(self, sample, contacts, swing_previous, feet, foot_vel, jacobians, joint_vel):
        tau = np.zeros(12)
        duty = float(self._config.gait_duty)
        free_swing = (contacts == 0.) & ~self._contact_gait.search
        if self._solver.backend != "jax_mppi":
            free_swing = np.zeros(4, dtype=bool)
        # These leg targets use the measured state and never read the pending GRF.
        for i in range(4):
            if contacts[i] == 1:
                continue
            sl = slice(i * 3, i * 3 + 3)
            if self._contact_gait.search[i]:
                if not self._was_searching[i]:
                    # A late swing must keep trying to reach its ground target.
                    # Resetting the target to the measured airborne foot both
                    # brakes the descent and can leave the entire 4 cm search
                    # above the floor. A newly lost stance has no active swing
                    # target. Retain its measured XY, but start descent from
                    # the known floor reference rather than an airborne height.
                    finished_swing = (
                        self._last_contacts[i] == 0
                        and self._contact_gait.swing_progress[i] >= 1.0
                    )
                    self._search_targets[i] = self._touchdowns[i] if finished_swing else feet[i]
                    if not finished_swing:
                        self._search_targets[i, 2] = min(feet[i, 2], _GROUND_FOOT_HEIGHT_M)
                    self._search_min_z[i] = self._search_targets[i, 2] - .04
                    if finished_swing:
                        self._search_targets[i, 2] -= self._touchdown_depths[i]
                    print(f"[go2_pympc] touchdown search leg={_LEGS[i].value} "
                          f"sim_time={self._sim_time:.3f} foot_z={feet[i, 2]:.3f} "
                          f"mode={'swing' if finished_swing else 'lost_support'} "
                          f"target_z={self._search_targets[i, 2]:.3f}")
                # Search below the retained reference, with bounded force.
                step = getattr(self, '_brake_step', None)
                if step is not None and step.leg == i and self._sim_time < step.started + step.duration:
                    target, desired_vel = swing_foot_reference(
                        (self._sim_time-step.started)/step.duration, step.start, step.target,
                        duration_s=step.duration, height_m=.012)
                    self._search_targets[i] = target.copy()
                    self._search_min_z[i] = step.target[2]-.04
                else:
                    if step is not None and step.leg == i and self._sim_time-self._dt < step.started+step.duration:
                        self._search_targets[i] = step.target.copy()
                    descent = min(0.15*self._dt, max(0., self._search_targets[i, 2]-self._search_min_z[i]))
                    self._search_targets[i, 2] -= descent
                    previous_target = self._search_targets[i].copy()
                    target = self._reachable_target(i, previous_target, max_shift=1.5*self._dt)
                    self._search_targets[i] = target
                    desired_vel = (target-previous_target)/self._dt
                    desired_vel[2] -= descent/self._dt
                task_force = (1000.0 * (target - feet[i])
                              + 20.0 * (desired_vel - foot_vel[i]))
                norm = np.linalg.norm(task_force)
                task_force *= min(1.0, 60.0 / max(norm, 1e-12))
                tau[sl] = jacobians[i].T @ task_force
                if self._solver.backend == 'jax_mppi':
                    tau[sl] += self._search_damping_reference(
                        jacobians[i], joint_vel[sl], foot_vel[i],
                        self._swing_velocity_limits[sl])
            else:
                if swing_previous[i] == 1:
                    self._swing_starts[i] = feet[i]
                    self._touchdowns[i] = sample.footholds_world[i]
                    # The forward/reverse trajectory needs earlier loading;
                    # the tested lateral trajectory retains its ground end.
                    # Latch the blend so changing intent mid-swing cannot
                    # move the foot's endpoint vertically before landing.
                    vx, vy = float(self._cmd.vx), float(self._cmd.vy)
                    self._touchdown_depths[i] = (
                        _SWING_TOUCHDOWN_DEPTH_M * vx*vx / max(vx*vx + vy*vy, 1e-12)
                    )
                progress = self._contact_gait.swing_progress[i]
                height = (swing_clearance_m(self._swing_starts[i],self._touchdowns[i])
                          if self._solver.backend == 'jax_mppi' else .060)
                target, desired_vel = swing_foot_reference(
                    progress, self._swing_starts[i], self._touchdowns[i],
                    duration_s=(1.0 - duty) / float(self._config.gait_hz),
                    height_m=height,
                    phase_rate=float(self._contact_gait._swinging[i]),
                    touchdown_depth_m=self._touchdown_depths[i],
                )
                task_force = 1000.0 * (target - feet[i]) + 20.0 * (desired_vel - foot_vel[i])
                tau[sl] = jacobians[i].T @ task_force
                if free_swing[i]:
                    moved_damping = float(self._config.leg_kv_damping)
                    tau[sl] -= moved_damping * joint_vel[sl]
                    tau[sl] += swing_damping_reference_torque(
                        jacobians[i], joint_vel[sl], foot_vel[i], desired_vel,
                        damping=(.5 + moved_damping + float(self._config.joint_damping)),
                        velocity_limits=self._swing_velocity_limits[sl],
                    )
            tau[sl] -= 0.5 * joint_vel[sl]
        return tau, free_swing

    def _swing_previous_contacts(self, contacts: np.ndarray) -> np.ndarray:
        """Replan a new liftoff even when that foot was searching beforehand."""
        previous = self._last_contacts.copy()
        if self._solver.backend == 'jax_mppi':
            restarted = (np.asarray(contacts) == 0.) & ~self._contact_gait.search & self._was_searching
            previous[restarted] = 1.
        return previous

    def _stance_damping_reference(self, sample: PyMpcInput | _TorqueTick, jacobians: np.ndarray, *,
                                  reference_solver=None) -> np.ndarray:
        """Damp stance errors without braking attained forward turning.

        Keep the original damping gains and substep damping. Only the bounded
        commanded component receives a matching reference torque. Vertical,
        tilt and cross-command motion retain their existing damping.
        Contact confirmation gates the reference. Landing load scales the
        support force, while damping and its reference remain unscaled.
        Final torque limits and filtering still apply.
        """
        reference = np.zeros(12)
        if (self._solver.backend != 'jax_mppi' or self._settling
                or getattr(self, '_walking_recovery', False)
                or getattr(self._contact_gait, 'posture_hold', False)):
            return reference
        command_world = _horizontal_command(sample.rpy[2], self._cmd)
        progress = commanded_progress_velocity(self._base_velocity_world, command_world)
        if not progress.any():
            return reference
        damping = (.5*self._torque_scale()+float(self._config.joint_damping)
                   +float(self._config.leg_kv_damping)+float(self._config.aux_kv))
        active = np.flatnonzero(sample.contacts[:, 0] == 1.)
        if not len(active):
            return reference
        per_foot = np.broadcast_to(progress, (4, 3))
        if (self._cmd.vx > 0. and self._cmd.vy == 0. and abs(self._cmd.yaw_rate) > 1e-9
                and self._command_shaper.target.vx > 0.):
            # A planted foot moves relative to the body by -(v + omega x r).
            # Only compensate yaw already attained in the requested direction.
            roll, pitch, _ = sample.rpy
            omega = sample.angular_velocity_body
            rate = (np.sin(roll)*omega[1] + np.cos(roll)*omega[2]) / np.cos(pitch)
            direction = np.sign(self._cmd.yaw_rate)
            attained = direction * np.clip(direction*rate, 0., abs(self._cmd.yaw_rate))
            # Let forward acceleration establish support before removing yaw drag.
            fraction = min(1., self._cmd.vx / self._command_shaper.target.vx)
            offsets = sample.footholds_world - self._bridge.last_q[:3]
            per_foot = per_foot + np.cross([0., 0., fraction * attained], offsets)
        if reference_solver is not None:
            for i in active:
                sl = slice(3*i, 3*i+3)
                reference[sl] = reference_solver(
                    jacobians[i], np.zeros(3), per_foot[i], np.zeros(3), damping=damping,
                    velocity_limits=self._swing_velocity_limits[sl])
            return reference
        matrices = np.asarray(jacobians[active], dtype=float)
        limits = np.asarray(self._swing_velocity_limits.reshape(4, 3)[active], dtype=float)
        progress_active = per_foot[active]
        if (matrices.shape != (len(active), 3, 3) or limits.shape != (len(active), 3)
                or not np.isfinite(matrices).all() or not np.isfinite(limits).all()
                or not np.isfinite(progress_active).all() or (limits <= 0.).any()
                or not np.isfinite(damping) or damping < 0.):
            raise ValueError('stance damping needs finite 3D inputs and positive velocity limits')
        rhs = -progress_active
        resolved = _stance_lstsq(matrices, rhs)
        scale = np.maximum(1., (np.abs(resolved) / limits).max(axis=1))
        resolved /= scale[:, None]
        reference.reshape(4, 3)[active] = float(damping) * resolved
        return reference

    def _search_damping_reference(self, jacobian, joint_velocity, measured_velocity,
                                  velocity_limits, *,
                                  reference_solver=swing_damping_reference_torque):
        """Damp ground-relative foot motion while the body moves over landing.

        Keep the existing passive damping and 60 N task-force bound. Remove
        only the measured base contribution from joint drag; the foot's
        ground-relative motion is still damped about zero, including descent.
        The task controller alone requests the bounded search descent.
        """
        return reference_solver(jacobian, joint_velocity, measured_velocity, np.zeros(3),
            # This reference is added before the active torque ramp; passive
            # damping remains fully present at every Genesis substep.
            damping=(.5+(float(self._config.joint_damping)
                         +float(self._config.leg_kv_damping))/self._torque_scale()),
            velocity_limits=velocity_limits)

    def _balance_only(self) -> bool:
        """Keep four-foot support until the startup torque ramp can carry a trot."""
        return bool(self._settling or (
            self._solver.backend == 'jax_mppi' and self._torque_scale() < 1.-1e-9))

    def _actuation_scale_horizon(self) -> np.ndarray | None:
        if self._solver.backend != 'jax_mppi':
            return None
        elapsed = self._walk_elapsed()
        horizon, dt = self._solver.horizon, self._solver.dt
        # The ramp is monotone. Once saturated it stays at full authority
        # throughout a finite, forward prediction interval.
        if (horizon > 0 and dt > 0. and math.isfinite(elapsed + (horizon - 1) * dt)
                and self._torque_scale(elapsed_s=elapsed) == 1.):
            return np.ones(horizon)
        return np.array([self._torque_scale(elapsed_s=elapsed + stage * dt)
                         for stage in range(horizon)])

    def _torque_scale(self, *, elapsed_s: float | None = None) -> float:
        warmup_s = max(0.0, float(self._config.torque_warmup_s))
        ramp_s = max(1e-3, float(self._config.torque_ramp_s))
        elapsed = self._walk_elapsed() if elapsed_s is None else float(elapsed_s)
        if not np.isfinite(elapsed) or elapsed < 0.:
            raise ValueError('torque ramp elapsed time must be finite and nonnegative')
        if elapsed < warmup_s:
            return 0.35
        return float(min(1.0, 0.35 + 0.65 * ((elapsed - warmup_s) / ramp_s)))

    def _aux_pd_torque(self, joint_vel: np.ndarray) -> np.ndarray:
        warmup_s = max(0.0, float(self._config.torque_warmup_s))
        ramp_s = max(1e-3, float(self._config.torque_ramp_s))
        elapsed = self._walk_elapsed() - warmup_s
        tau = -float(self._config.aux_kv) * np.asarray(joint_vel, dtype=float)
        if 0.0 < elapsed < ramp_s:
            # _sample already read this tick's twelve measured leg positions.
            q_leg = self._bridge.last_q[7:19]
            if q_leg.shape != (12,) or not np.all(np.isfinite(q_leg)):
                raise RuntimeError("PyMPC auxiliary PD received invalid leg position")
            kp_scale = float(1.0 - elapsed / ramp_s)
            tau += (
                float(self._config.aux_kp)
                * kp_scale
                * (np.asarray(getattr(self,'_prepared_q',self._kin.ready_q), dtype=float) - q_leg)
            )
        return tau


class PyMpcGenesisController(_StandTransitions, _WalkingState, _LegTorques):
    def __init__(
        self,
        entity,
        *,
        dt: float,
        config,
        arm_entity=None,
        arm_link_names: set[str] | None = None,
        metrics=None,
        command_source: str = "teleop",
        go2_urdf_path: str | Path | None = None,
        timing_sink=None,
        solver_factory=None,
    ) -> None:
        try:
            import pinocchio as pin
        except ImportError as exc:
            raise RuntimeError("Pinocchio is required by the PyMPC GO2 backend") from exc
        if go2_urdf_path is None:
            from elesim_sim.model_bundle import resolve_model_bundle

            go2_urdf_path = resolve_model_bundle() / "assets/go2/go2.urdf"
        urdf = Path(go2_urdf_path).expanduser().resolve()
        if not urdf.is_file():
            raise FileNotFoundError(f"GO2 PyMPC URDF not found: {urdf}")
        self._pin = pin
        self._model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
        if self._model.nq != 19 or self._model.nv != 18:
            raise RuntimeError("GO2 PyMPC expects a floating base and twelve leg DOFs")
        if tuple(self._model.names[2:]) != GO2_LEG_JOINTS:
            raise RuntimeError("GO2 PyMPC Pinocchio joint order differs from Genesis")
        self._frames = tuple(self._model.getFrameId(f"{leg.value}_foot") for leg in _LEGS)
        if any(frame >= self._model.nframes for frame in self._frames):
            raise RuntimeError("GO2 PyMPC URDF is missing a foot frame")
        synchronize_model_inertias(self._model, entity)
        self._data = self._model.createData()
        self._foot_lower = self._model.lowerPositionLimit[7:19].reshape(4, 3).copy() + .04
        self._foot_upper = self._model.upperPositionLimit[7:19].reshape(4, 3).copy() - .04
        self._swing_velocity_limits = np.asarray(self._model.velocityLimit[6:18], dtype=float).copy()
        if (not np.all(np.isfinite(self._swing_velocity_limits))
                or np.any(self._swing_velocity_limits <= 0.)):
            raise RuntimeError("GO2 swing joint velocity limits must be finite and positive")
        self._nominal_foot_offsets_body = np.asarray(
            [NOMINAL_FOOT_OFFSET_BODY[leg] for leg in _LEGS], dtype=float
        )
        # Slight hip abduction: widen each side by 1 cm without increasing
        # forward stride or rotating the foot frame. Keep front/rear symmetry.
        self._nominal_foot_offsets_body[:, 1] += (
            np.sign(self._nominal_foot_offsets_body[:, 1]) * 0.01
        )
        self._entity = entity
        self._kin = Go2KinematicsModel.from_entity(entity)
        self._leg_dof_idxs = list(self._kin.all_leg_dof_idx)
        self._bridge = GenesisPinBridge(entity, self._leg_dof_idxs)
        self._state_reader = EntityControlStateReader.for_entity(entity)
        self._payload = (
            ArmPayloadCompensator(
                arm_entity,
                mass_override_kg=float(config.payload_mass_kg),
                link_names=arm_link_names,
            )
            if arm_entity is not None and bool(config.payload_enable)
            else None
        )
        self._dt = float(dt)
        self._config = config
        self._pose_transition = JointPoseTransition(float(config.pose_transition_s))
        self._pose_transition.reset(self._kin.stand_q)
        self._reset_standing_reference()
        self._pose_stage = "stand"
        self._metrics = metrics
        self._contact_diagnostics = (
            GenesisContactDiagnostics(entity, cadence_steps=max(1, round(0.1 / self._dt)))
            if metrics is not None else None
        )
        self._command_source = str(command_source)
        self._timing_sink = timing_sink
        self._rate_info = ControlRateInfo.from_sim_dt(self._dt, float(config.ctrl_hz))
        self._solver = PyMpcForceSolver(
            horizon=12,
            dt=0.02,
            friction=float(config.optimization_friction),
            max_normal_force_n=float(config.fz_max_n),
            solver_factory=solver_factory,
            backend=config.solver_backend,
            gpu_samples=config.gpu_samples,
            gpu_iterations=config.gpu_iterations,
            gpu_seed=config.gpu_seed,
        )
        self._solve_stride = solver_update_stride(
            self._dt, self._solver.dt, backend=self._solver.backend,
        )
        self._lookahead = (self._solver.backend == "jax_mppi" and self._solve_stride > 1
                           and os.environ.get("ELESIM_MPPI_LOOKAHEAD") == "1")
        self._prediction = None
        self.lookahead_counts = dict(submitted=0, applied=0, discarded=0, synchronous=0)
        self._tau_lim = self._read_torque_limits()
        self._cmd = Go2Command()
        self._command_shaper = Go2CommandShaper(
            linear_accel_mps2=float(config.command_accel_mps2),
            yaw_accel_radps2=float(config.command_yaw_accel_radps2),
            stop_dwell_s=float(config.stop_dwell_s),
        )
        self._arm_q = (0.0, 0.0, 0.0, 0.0)
        self._sim_time = 0.0
        if self._contact_diagnostics is not None:
            self._contact_diagnostics.reset()
        self._active = False
        self._ready_until = 0.0
        self._walk_started_s: float | None = None
        self._settling = False
        self._braking_supported_since = None
        self._final_transfer_until = None
        self._brake_force_pending = False
        self._stand_check_started = None
        self._stand_quiet_since = None
        self._stand_releveled = False
        self._trim_needs_step = False
        self._reverse_start = False
        self._crawl_reference_xy = None
        self._torque_mode_active = False
        self._faulted = False
        self._fault_reason = ''
        self._entry_effort = None
        self._step_i = 0
        self._force_requested = np.zeros((4, 3))
        self._forces = np.zeros((4, 3))
        self._tau_filt = np.zeros(12)
        self._tau_hold = np.zeros(12)
        self._tau_limited = np.zeros(12)
        self._tau_raw = np.zeros(12)
        self._base_velocity_world = np.zeros(3)
        self._swing_starts = np.zeros((4, 3))
        self._touchdowns = np.zeros((4, 3))
        self._touchdown_depths = np.zeros(4)
        self._last_contacts = np.ones(4)
        self._contact_gait = ContactGatedGait()
        self._search_targets = np.zeros((4, 3))
        self._search_min_z = np.zeros(4)
        self._was_searching = np.zeros(4, dtype=bool)
        self._set_stand_actuation()
        self._entity.set_dofs_position(self._kin.stand_q, dofs_idx_local=self._leg_dof_idxs)
        self._apply_physics_params()
        if metrics is not None:
            metrics.set_tau_limits(self._tau_lim)
            metrics.set_control_rate_info(self._rate_info)
        print(f"[go2_pympc] backend={self._solver.backend} "
              f"solve_hz={self._rate_info.sim_hz/self._solve_stride:g} torque_hz="
              f"{self._rate_info.sim_hz:.1f} (experimental)")

    @property
    def control_rate_info(self) -> ControlRateInfo:
        return self._rate_info

    @property
    def tau_hold(self) -> np.ndarray:
        return self._tau_hold.copy()

    @property
    def fault_reason(self) -> str:
        return getattr(self, '_fault_reason', '')

    @property
    def locomotion_stage(self) -> str:
        return self._pose_stage

    @cached_property
    def _leg_control_dofs(self) -> range | list[int]:
        """Keep static contiguous writes on Genesis' slice path.

        A list stages a GPU index array on every control call. A range selects
        the same DOFs without that allocation. Retain arbitrary joint order
        and the original list used by CPU kinematics and state indexing.
        """
        indices = self._leg_dof_idxs
        if indices and indices[0] >= 0 and all(
            index == indices[0] + offset for offset, index in enumerate(indices)
        ):
            return range(indices[0], indices[0] + len(indices))
        return indices

    @cached_property
    def _as_force_tensor(self):
        # Genesis' zero-copy setter can copy a CPU Tensor directly. NumPy
        # instead takes its extended-broadcast fallback and stages a device
        # value. Keep the original CPU float64 values and write every tick.
        from torch import from_numpy

        return from_numpy

    def _read_torque_limits(self) -> np.ndarray:
        lower, upper = self._entity.get_dofs_force_range(dofs_idx_local=self._leg_dof_idxs)
        lo, hi = to_numpy_1d(lower), to_numpy_1d(upper)
        if lo.shape != (12,) or hi.shape != (12,):
            raise RuntimeError("Genesis GO2 torque limits must have twelve values")
        limits = np.minimum(np.abs(lo), np.abs(hi)) * float(self._config.torque_safety_scale)
        if not np.all(np.isfinite(limits)) or np.any(limits <= 0):
            raise RuntimeError("Genesis GO2 torque limits are invalid")
        return limits

    def _apply_physics_params(self) -> None:
        from elesim_sim.simulation.materials import apply_foot_friction
        apply_foot_friction(self._entity,float(self._config.physical_friction))
        for stem, value in (
            ("armature", self._config.joint_armature),
            ("damping", self._config.joint_damping),
            ("frictionloss", self._config.joint_frictionloss),
        ):
            expected = np.full(12, float(value))
            getattr(self._entity, f"set_dofs_{stem}")(
                expected, dofs_idx_local=self._leg_dof_idxs
            )
            actual = to_numpy_1d(
                getattr(self._entity, f"get_dofs_{stem}")(
                    dofs_idx_local=self._leg_dof_idxs
                )
            )
            if actual.shape != (12,) or not np.allclose(actual, expected, atol=1e-7):
                raise RuntimeError(f"Genesis GO2 {stem} differs from configured value")

    def _gait_time(self) -> float:
        return self._contact_gait.time

    def _walk_elapsed(self) -> float:
        return (0.0 if self._walk_started_s is None
                else max(0.0, self._sim_time - self._walk_started_s))

    def _command_scale(self) -> float:
        if self._walk_started_s is None:
            return 0.0
        if self._solver.backend == 'jax_mppi':
            # The shaper starts at physical walking, so a second multiplier
            # would bypass its acceleration bound while that multiplier rises.
            # Once braking begins, solve for rest on the confirmed contacts
            # while the existing swing finishes at its latched touchdown.
            return 0.0 if self._settling else 1.0
        ramp_s = max(1e-3, float(self._config.command_ramp_s))
        return smoothstep_quintic((self._sim_time - self._walk_started_s) / ramp_s)

    def _set_torque_actuation(self) -> None:
        self._entity.set_dofs_kp(np.zeros(12), dofs_idx_local=self._leg_dof_idxs)
        self._entity.set_dofs_kv(np.zeros(12), dofs_idx_local=self._leg_dof_idxs)
        # Genesis FORCE mode bypasses actuator KV. Use the passive term so
        # configured motor damping is evaluated at every physics substep.
        self._entity.set_dofs_damping(
            np.full(12, float(self._config.joint_damping) + float(self._config.leg_kv_damping)),
            dofs_idx_local=self._leg_dof_idxs,
        )
        self._swing_damping_mask = np.zeros(4, dtype=bool)

    def _set_swing_damping(self, free_swing: np.ndarray) -> None:
        """Keep substep damping in stance/search; track swing velocity actively."""
        free_swing = np.asarray(free_swing, dtype=bool)
        if free_swing.shape != (4,):
            raise ValueError("swing damping needs one mask value per leg")
        if np.array_equal(free_swing, getattr(self, "_swing_damping_mask", None)):
            return
        damping = (float(self._config.joint_damping)
                   + float(self._config.leg_kv_damping) * np.repeat(~free_swing, 3))
        self._entity.set_dofs_damping(damping, dofs_idx_local=self._leg_dof_idxs)
        self._swing_damping_mask = free_swing.copy()

    def set_command(self, cmd: Go2Command) -> None:
        self._command_shaper.set_target(cmd)

    def set_arm_q(self, arm_q: tuple[float, float, float, float]) -> None:
        self._arm_q = tuple(float(x) for x in arm_q)

    def reset(self) -> None:
        self._stand_recovery = False
        reader = getattr(self, '_state_reader', None)
        if reader is not None:
            reader.clear_physics_contacts()
        self._contact_gait = ContactGatedGait()
        self._recovery_stable_since = None
        self._walking_recovery = False
        self._brake_step = None
        self._brake_support_lost = False
        self._was_searching.fill(False)
        self._search_targets.fill(0.0)
        self._search_min_z.fill(0.0)
        self._touchdown_depths.fill(0.0)
        self._cmd = Go2Command()
        self._command_shaper.reset()
        self._sim_time = 0.0
        if self._contact_diagnostics is not None:
            self._contact_diagnostics.reset()
        self._active = False
        self._ready_until = 0.0
        self._walk_started_s = None
        self._settling = False
        self._braking_supported_since = None
        self._final_transfer_until = None
        self._brake_force_pending = False
        self._stand_check_started = None
        self._stand_quiet_since = None
        self._stand_releveled = False
        self._torque_mode_active = False
        self._pose_stage = "stand"
        self._stand_trim_anchor=None;self._trim_since=None;self._trim_needs_step=False
        self._reverse_start = False
        self._pose_transition.reset(self._kin.stand_q)
        self._reset_standing_reference()
        if hasattr(self,'_prepared_q'):del self._prepared_q
        self._faulted = False
        self._fault_reason = ''
        self._entry_effort = None
        self._step_i = 0
        self._force_requested.fill(0.0)
        self._forces.fill(0.0)
        self._tau_filt.fill(0.0)
        self._tau_hold.fill(0.0)
        self._tau_limited.fill(0.0)
        self._tau_raw.fill(0.0)
        self._swing_starts.fill(0.0)
        self._touchdowns.fill(0.0)
        self._last_contacts.fill(1.0)
        self._set_stand_actuation()
        self._entity.set_dofs_position(self._kin.stand_q, dofs_idx_local=self._leg_dof_idxs)
        self._entity.zero_all_dofs_velocity()
        self._bridge.reset()
        if self._payload is not None:
            self._payload.reset()
        self._prediction = None
        self._solver.reset()

    def _record_contact_metrics(self, sample: PyMpcInput | _TorqueTick) -> None:
        if self._metrics is None or self._contact_diagnostics is None:
            return
        if not self._contact_diagnostics.should_sample(self._step_i):
            return
        scales = getattr(sample, 'actuation_scales', None)
        actuation = (float(scales[0]) if scales is not None else self._torque_scale()
                     ) if self._solver.backend == "jax_mppi" else 1.
        diagnostic = self._contact_diagnostics.sample(
            step_index=self._step_i,
            elapsed_s=(self._dt if self._step_i == 0 else
                       self._contact_diagnostics.cadence_steps * self._dt),
            stance={leg: bool(sample.contacts[i, 0]) for i, leg in enumerate(_LEGS)},
            desired_grf_world={leg: self._forces[i] * self._contact_gait.load[i] * actuation
                               for i, leg in enumerate(_LEGS)},
            physical_mu=float(self._config.physical_friction),
        )
        if diagnostic is not None:
            self._metrics.sample_contact(
                diagnostic, sim_time_s=self._sim_time,
                raw_grf=self._force_requested, tau_raw=self._tau_raw,
                tau_limited=self._tau_limited, tau_applied=self._tau_hold,
            )

    def step(self, snapshot=None) -> None:
        self._step(snapshot)
        if self._metrics is not None:
            torque = self._torque_mode_active and not self._faulted
            self._metrics.record_torque_step(recomputed=torque, hold=False)
            self._metrics.sample_go2(
                go2_entity=self._entity,
                go2_cmd=(self._cmd.vx, self._cmd.vy, self._cmd.yaw_rate),
                command_source=self._command_source, arm_q=self._arm_q,
                tau=self._tau_hold if torque else None,
                torque_update_flag=torque, torque_hold_flag=False,
                wall_time_s=time.time(), sim_time_s=self._sim_time,
                control_rate_info=self._rate_info,
                mpc_base_velocity_body=self._bridge.last_dq[:6] if torque else None,
            )

    def _step(self, snapshot=None) -> None:
        self._sim_time += self._dt
        self._cmd = self._command_shaper.update(self._dt)
        gpu = self._solver.backend == 'jax_mppi'
        # A small command still requests motion; finish it through planted
        # leg control instead of treating it as a released command.
        idle_threshold = 1e-9
        if gpu:
            stop_ready = self._command_shaper.braking_ready(time_s=self._sim_time,
                threshold=idle_threshold)
        else:
            stop_ready = self._command_shaper.stop_ready(
                time_s=self._sim_time,
                threshold=idle_threshold,
                gait_hz=float(self._config.gait_hz),
                gait_duty=float(self._config.gait_duty),
            )
        if self._command_shaper.target.vx >= 0.:
            self._reverse_start = False
        target_idle = self._command_shaper.target.is_idle(idle_threshold)
        if not target_idle:
            if getattr(self, '_stance_hold', None) is not None:
                self._standing_q = self._stance_hold.command.copy()
                self._stand_trim_anchor = None
            self._stance_hold = None
            self._stance_hold_sample = None
        # Finish small goal corrections by moving the supported body through
        # leg IK. Repeated full gait/stand transitions shift it centimetres.
        small_request = self._command_shaper.target.is_idle(float(self._config.command_idle_threshold))
        # A held crawl exhausts the planted workspace once. Re-enter trim on
        # release or after a faster approach, not after every supported stride.
        if target_idle or not small_request:
            self._trim_needs_step = False
        trim_requested = (gpu and not target_idle and small_request
                          and not getattr(self, '_trim_needs_step', False))
        if trim_requested and self._cmd.is_idle(float(self._config.command_idle_threshold)):
            if getattr(self,'_trim_since',None) is None:self._trim_since=self._sim_time
            trim_ready=self._sim_time-self._trim_since>=self._command_shaper.stop_dwell_s
        else:self._trim_since=None;trim_ready=False
        stop_ready=stop_ready or (trim_ready and self._pose_stage=='walk')
        if self._faulted:
            pose, _ = self._pose_transition.update(self._dt)
            self._entity.control_dofs_position(
                pose, dofs_idx_local=self._leg_control_dofs
            )
            return

        if gpu and (target_idle or trim_ready) and self._pose_stage == "walk":
            # Immediately brake. Only a release in four-foot overlap may
            # still need the next diagonal to catch the moving chassis.
            if not self._settling:
                self._final_transfer_until = None
                if (target_idle and abs(self._cmd.vx) > .35 and self._cmd.vy == 0.
                        and abs(self._cmd.yaw_rate) > 1e-9 and np.all(self._contact_gait.confirmed)):
                    self._final_transfer_until = self._sim_time + .12
                # The walking solution may still request propulsion. Solve
                # and apply a fresh braking wrench on this contact set.
                self._prediction = None
                self._solver.reset()
                self._brake_force_pending = True
            self._settling = True
            stop_ready = stop_ready and self._braking_support_stable()
        if not gpu and stop_ready and self._pose_stage == "walk":
            stop_ready = bool(np.all(self._contact_gait.confirmed)) and not self._contact_gait.blocked
        if not gpu and stop_ready and self._pose_stage == "walk":
            stop_ready = bool(np.all(contact_schedule(
                self._gait_time(), gait_hz=float(self._config.gait_hz),
                duty=float(self._config.gait_duty), dt=self._dt, horizon=2,
            )[:, 0])) if self._config.gait_duty > 0.5 else stop_ready
        if not target_idle and not trim_ready:
            self._settling = False
            self._braking_supported_since = None
            self._brake_force_pending = False
        if not gpu and stop_ready and self._pose_stage == "walk":
            # Finish the current swing, then balance on four feet while the
            # body brakes. Continuing to trot prevents a quiet stand handoff.
            self._settling = True
            stop_ready = self._body_ready_to_stand()
        if stop_ready and self._pose_stage in {"to_ready", "ready_hold", "walk"}:
            self._begin_stand_pose()
        elif self._pose_stage == "to_stand" and not target_idle and not trim_requested:
            self._begin_ready_pose()
        elif self._pose_stage == "stand" and not target_idle:
            if not trim_requested:self._begin_ready_pose()
            elif not self._trim_standing_body():
                self._trim_needs_step=True
                self._begin_ready_pose()

        if self._faulted:
            self._entity.control_dofs_position(
                self._pose_transition.current,dofs_idx_local=self._leg_control_dofs)
            return

        if self._pose_stage == "stand":
            reference = getattr(self,'_standing_q',self._kin.stand_q)
            if gpu and target_idle:
                reference = self._hold_standing_body(reference)
            self._entity.control_dofs_position(
                reference, dofs_idx_local=self._leg_control_dofs
            )
            return

        if gpu and self._pose_stage == 'to_stand' and hasattr(self, '_stand_weak'):
            self._guard_stand_return()
        if self._pose_stage in {"to_ready", "to_stand"}:
            pose, done = self._pose_transition.update(self._dt)
            if gpu and self._pose_stage == 'to_stand' and getattr(self, '_stand_recovery', False):
                try:
                    pose = self._support_stand_pose(pose)
                except ValueError:
                    self._resume_stand_balance()
        if self._pose_stage in {"to_ready", "to_stand"}:
            self._entity.control_dofs_position(pose, dofs_idx_local=self._leg_control_dofs)
            if done and self._pose_stage == "to_ready":
                self._pose_stage = "ready_hold"
                self._ready_until = self._sim_time + float(self._config.ready_pose_s)
            elif done:
                if gpu:self._check_stand_handoff()
                else:self._pose_stage = "stand"
            return

        if self._pose_stage == "ready_hold":
            self._entity.control_dofs_position(
                getattr(self,'_prepared_q',self._kin.ready_q), dofs_idx_local=self._leg_control_dofs
            )
            self._contact_gait.prime(self._normal_contact_forces(), dt=self._dt)
            if self._sim_time >= self._ready_until and not target_idle:
                self._pose_stage = "walk"
                self._walk_started_s = self._sim_time
                if self._solver.backend == 'jax_mppi':
                    held = self._command_shaper.target
                    self._command_shaper.reset()
                    self._command_shaper.set_target(held)
                    self._cmd = Go2Command()
                    if self._payload is not None:
                        self._payload.prefetch_properties()
                self._was_searching.fill(False)
                self._entry_effort = None
                self._step_i = 0
                if self._contact_diagnostics is not None:
                    self._contact_diagnostics.reset()
            return

        if self._pose_stage != "walk":
            raise RuntimeError(f"unexpected PyMPC pose stage: {self._pose_stage}")

        if not self._torque_mode_active:
            self._set_torque_actuation()
            self._torque_mode_active = True
        try:
            sample, feet, foot_vel, jacobians, joint_vel = self._sample() if snapshot is None else self._sample(snapshot)
            self._tau_hold = self._torques(sample, feet, foot_vel, jacobians, joint_vel)
            if getattr(self, "_prediction", None) is not None:
                # Overlap JAX with torque generation, but finish device work before
                # Genesis enters its rigid constraint graphs. Commit on the next tick.
                self._prediction.wait()
        except Exception as exc:
            current = self._current_leg_pose()
            target = self._kin.stand_q
            if isinstance(exc, (TouchdownTimeout, NoFiniteTrajectory)):
                gait = self._contact_gait
                if isinstance(exc, TouchdownTimeout):
                    print(f"[go2_pympc] sim_time={self._sim_time:.3f} command={self._cmd} {exc}", flush=True)
                support = gait.confirmed & (gait.observed_normal > 5.)
                target = current
                if np.count_nonzero(support) >= 3:
                    try:
                        target = self._in_place_pose(self._kin.stand_q, support=support)
                    except ValueError:
                        pass  # Hold measured angles when leveling is outside the workspace.
                # At encoder position a PD target supplies zero static torque.
                # Carry the last bounded torque only on feet still bearing load.
                if self._torque_mode_active and self._config.stand_kp > 0.:
                    preload = np.where(np.repeat(support, 3), self._tau_hold, 0.) / self._config.stand_kp
                    if np.all(np.isfinite(preload)):
                        lower, upper = self._foot_lower.ravel(), self._foot_upper.ravel()
                        current = np.clip(current + preload, lower, upper)
                        target = np.clip(target + preload, lower, upper)
                print(f"[go2_pympc] fault support={support.tolist()} "
                      f"normal_n={gait.observed_normal.tolist()} foot_z_m={gait.observed_heights.tolist()}")
            self._pose_transition.begin(current, target)
            self._faulted = True
            self._fault_reason = (str(exc) or type(exc).__name__)[:512]
            self._active = False
            self._pose_stage = "fault"
            self._walk_started_s = None
            self._settling = False
            self._torque_mode_active = False
            self._tau_hold.fill(0.0)
            self._force_requested.fill(0.0)
            self._forces.fill(0.0)
            self._tau_filt.fill(0.0)
            self._tau_limited.fill(0.0)
            self._tau_raw.fill(0.0)
            self._set_stand_actuation()
            pose, _ = self._pose_transition.update(self._dt)
            self._entity.control_dofs_position(pose, dofs_idx_local=self._leg_control_dofs)
            print(f"[go2_pympc] fault; latched safe stand until reset: {exc}")
            return
        if getattr(self, '_entry_effort', None) is not None and (self._settling or self._walking_recovery):
            self._entry_effort = None
        if getattr(self, '_entry_effort', None) is not None:
            self._tau_hold = np.clip(self._entry_effort + (self._tau_hold-self._entry_effort)/(5-self._step_i),
                                     -self._tau_lim, self._tau_lim)
            self._entry_effort = self._tau_hold.copy() if self._step_i < 3 else None
        self._entity.control_dofs_force(
            self._as_force_tensor(self._tau_hold), dofs_idx_local=self._leg_control_dofs
        )
        self._record_contact_metrics(sample)
        self._step_i += 1
