"""Thread-safe command state consumed by the Genesis runtime."""

from __future__ import annotations

from collections import deque
import math
import copy
import threading
import time
from numbers import Real
from typing import Any, Mapping, NamedTuple, Optional

import numpy as np
from elesim_protocol.messages import diagonal_direction
from elesim_protocol.hug_linear import TRAVEL_BUDGET_M

from elesim_protocol import MotionCommandRequest, SimMappingConfig, SimQ, default_start_sim_q


def _manual_home_gait(vx: float, vy: float, wz: float) -> str | None:
    if wz:
        if vx or vy or not math.isclose(abs(wz), .8, abs_tol=1e-6):
            return None
        return "ccw" if wz > 0 else "cw"
    if not vx and math.isclose(abs(vy), .35, abs_tol=1e-6):
        return "left" if vy > 0 else "right"
    if not vy and math.isclose(abs(vx), .8, abs_tol=1e-6):
        return "forward" if vx>0 else "backward"
    return diagonal_direction(vx, vy)


def _vector(raw: object, length: int, *, name: str) -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) != length:
        raise ValueError(f"{name} must contain {length} values")
    values: list[float] = []
    for raw_value in raw:
        if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
            raise ValueError(f"{name} must contain finite numbers")
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must contain finite numbers")
        values.append(value)
    return tuple(values)


class MirrorOrigin:
    """A planar display frame scoped to one measured Robot boot."""

    def __init__(self, identity: tuple[str, str]):
        self.identity = identity
        self.deadline = None
        self.reference = None

    def transform(self, position, rpy, now):
        if position is None or rpy is None:
            return position, rpy
        x, y, z = position
        roll, pitch, yaw = rpy
        if self.deadline is not None:
            if now <= self.deadline:
                self.reference = (x, y, yaw)
            self.deadline = None
        if self.reference is None:
            return position, rpy
        x0, y0, heading = self.reference
        c, s = math.cos(heading), math.sin(heading)
        dx, dy = x - x0, y - y0
        angle = math.atan2(math.sin(yaw - heading), math.cos(yaw - heading))
        return (c * dx + s * dy, -s * dx + c * dy, z), (roll, pitch, angle)


class PhysicsArmCommand(NamedTuple):
    q: SimQ
    linear_velocity_m_s: float
    roll_velocity_rad_s: float
    timed_velocity: tuple[float, ...] | None
    automatic: bool
    measured: bool


class SimulationStateSource:
    """Latest-value command mailbox shared by protocol and simulation threads."""

    def __init__(
        self,
        mapping: SimMappingConfig,
        *,
        clock=time.monotonic,
        mock_object_state: Any = None,
        home_gait_enabled: bool = False,
        linear_velocity_enabled: bool = False,
        arm_clearance=None,
    ) -> None:
        self.arm_clearance = arm_clearance
        self.mapping = mapping
        self.clock = clock
        self._lock = threading.RLock()
        self._q = default_start_sim_q(mapping)
        self._automatic_arm = False
        self.home_gait_enabled = home_gait_enabled
        self._gait_segment = None
        self._gait_brake_circle = None
        self._gait_sequence = 0
        self._gait_deadline = 0.0
        self._manual_velocity = False
        self.linear_velocity_enabled = linear_velocity_enabled
        self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
        self._linear_velocity_deadline = 0.0
        self._ik_target: Optional[np.ndarray] = None
        self._ik_direction: Optional[np.ndarray] = None
        self._claw_closed = False
        self._go2_velocity = (0.0, 0.0, 0.0)
        self._home_gait = None
        self._go2_base_pos: Optional[tuple[float, float, float]] = None
        self._go2_base_rpy: Optional[tuple[float, float, float]] = None
        self._go2_leg_q: Optional[tuple[float, ...]] = None
        self._go2_sport_pose = ""
        self._go2_sport_pose_seq = 0
        self._obstacles_avoid_enabled = False
        self._obstacles_avoid_seq = 0
        self._sim_target: Optional[np.ndarray] = None
        self._sim_reset_seq = 0
        self._debug_markers: list[dict[str, Any]] = []
        self._mock_object_state = mock_object_state
        self._last_update_at: Optional[float] = None
        self._torque_enabled = False
        self._robot_mirror_active = False
        self._timed_arm = None
        self._timed_report = dict(state='idle')
        self._hug_servo_active = False
        self._home_evaluation = False
        self._hold_evaluation = None
        self._hold_report = {}
        self._hold_sample_key = None
        self._evaluation_clock_tick = 0
        self._final_sample_pending = False
        self._timed_serial = 0
        self._physics_profile = {}

    def set_physics_profile(self,profile):
        with self._lock:
            if self._physics_profile!=profile:self._cancel_timed('physics_profile_changed')
            self._physics_profile=copy.deepcopy(profile)

    def physics_profile_status(self):
        with self._lock:return dict(copy.deepcopy(self._physics_profile),mirroring=self._robot_mirror_active)

    def poll(self) -> None:
        return None

    def close(self) -> None:
        return None

    def apply_command(self, payload: Mapping[str, Any]) -> str:
        command = str(payload.get("command", "")).strip()
        if command == "target":
            self.apply_target(payload)
            return "target"
        if command == "sim_reset":
            with self._lock:
                self._cancel_timed('scene_reset')
                self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
                # Fence the previous command before the Genesis loop observes
                # the reset sequence, so the first post-reset MPC step starts
                # with neutral locomotion input.
                self._go2_velocity = (0.0, 0.0, 0.0)
                self._home_gait = None
                self._sim_reset_seq += 1
                self._last_update_at = self.clock()
            return "sim_reset"
        if command == "torque_on":
            with self._lock:
                self._torque_enabled = True
            return "torque_on"
        if command in {"torque_off", "estop"}:
            with self._lock:
                self._cancel_timed(command)
                self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
                self._torque_enabled = False
                if command == "estop":
                    self._go2_velocity = (0.0, 0.0, 0.0)
                    self._home_gait = self._gait_segment = None
                    self._gait_brake_circle = None
            return command
        raise ValueError("unsupported_command")

    def apply_target(self, payload: Mapping[str, Any]) -> None:
        parsed = MotionCommandRequest.from_payload(payload)
        body = parsed.raw
        vectors = {
            key: np.asarray(_vector(body[key], 3, name=key), dtype=float)
            for key in ("target", "target_dir", "sim_target") if key in body
        }
        for key in ("claw_closed", "go2_obstacles_avoid_enable"):
            if key in body and not isinstance(body[key], bool):
                raise ValueError(f"{key} must be boolean")
        markers = None
        if "debug_markers" in body:
            if not isinstance(body["debug_markers"], list):
                raise ValueError("debug_markers must be a list")
            markers = [dict(marker) for marker in body["debug_markers"] if isinstance(marker, Mapping)]
        pose = None
        if "go2_sport_pose" in body:
            pose = str(body["go2_sport_pose"]).strip().lower()
            if not pose:
                raise ValueError("go2_sport_pose must not be empty")
        with self._lock:
            if 'timed_arm' in body:
                self._accept_timed(body['timed_arm'])
                self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
                self._last_update_at = self.clock()
                return
            velocity = parsed.linear_velocity_m_s
            if velocity is not None and (not self.linear_velocity_enabled or not self._torque_enabled
                                         or self._robot_mirror_active):
                raise ValueError('linear velocity needs an active simulated position actuator')
            if self._timed_arm is not None or self._final_sample_pending:
                raise ValueError('timed arm owns motion; cancel it first')
            if parsed.q is not None and self.arm_clearance is not None:
                self.arm_clearance.check_target(self._q, parsed.q)
            if parsed.mock_hug is not None:
                if self._mock_object_state is None:
                    raise ValueError("mock hug support is unavailable")
                self._mock_object_state.accept_execution(
                    parsed.mock_hug.solution_id,
                    parsed.mock_hug.object_revision,
                    parsed.mock_hug.object_sha256,
                    parsed.mock_hug.final_q,
                )
            self._robot_mirror_active = False
            if parsed.q is not None:
                self._q = SimQ(*parsed.q)
                self._automatic_arm = body.get("source") in ("curobo", "ik", "object_scan", "reconstructed_hug")
                self._linear_velocity_m_s = velocity or 0.0
                self._linear_velocity_deadline = self.clock() + 0.5
            if parsed.go2_velocity is not None:
                self._go2_velocity = tuple(parsed.go2_velocity)
                self._gait_brake_circle = tuple(body["home_gait_brake_circle"]) if "home_gait_brake_circle" in body else None
                self._manual_velocity = body.get("source") == "go2_teleop"
                previous_segment = self._gait_segment
                self._home_gait = body.get("home_gait") if self.home_gait_enabled else None
                self._gait_segment = body.get("home_gait_segment")
                if self.home_gait_enabled and self._manual_velocity:
                    direction = _manual_home_gait(*self._go2_velocity)
                    if direction or (previous_segment or "").startswith("teleop-"):
                        self._home_gait = direction or "brake"
                        self._gait_segment = "teleop-" + self._home_gait
                if (self.home_gait_enabled and
                        body.get("source") in ("teleop-shift_left","teleop-shift_right",
                                               "teleop-shift_forward","teleop-shift_backward")
                        and self._go2_velocity == (0.,0.,0.)):
                    self._gait_segment = body["source"]
                    self._home_gait = self._gait_segment.removeprefix("teleop-")
                self._gait_sequence += 1
                self._gait_deadline = self.clock() + .5
            if "target" in vectors:
                self._ik_target = vectors["target"]
            if "target_dir" in vectors:
                self._ik_direction = vectors["target_dir"]
            if "claw_closed" in body:
                self._claw_closed = body["claw_closed"]
            if "sim_target" in vectors:
                self._sim_target = vectors["sim_target"]
            if markers is not None:
                self._debug_markers = markers
            if pose is not None:
                if parsed.go2_velocity is None:
                    self._go2_velocity = (0.0, 0.0, 0.0)
                    self._home_gait = None
                    self._gait_segment = None
                    self._gait_brake_circle = None
                self._go2_sport_pose = pose
                self._go2_sport_pose_seq += 1
            if "go2_obstacles_avoid_enable" in body:
                self._obstacles_avoid_enabled = body["go2_obstacles_avoid_enable"]
                self._obstacles_avoid_seq += 1
            self._last_update_at = self.clock()

    def revoke_control(self) -> None:
        with self._lock:
            self._cancel_timed('lease_revoked')
            self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
            self._robot_mirror_active = False
            self._go2_velocity = (0.0, 0.0, 0.0)
            self._home_gait = None
            if (
                self._mock_object_state is not None
                and self._mock_object_state.state == "executing"
            ):
                self._mock_object_state.fail("motion lease revoked")

    def estimate_q(self) -> SimQ:
        with self._lock:
            return self._q

    def arm_reference(self) -> tuple[SimQ, float]:
        q, linear, _ = self.arm_motion_reference()
        return q, linear

    def arm_motion_reference(self) -> tuple[SimQ, float, float]:
        q, linear, roll, _ = self.physics_arm_reference()
        return q, linear, roll

    def physics_arm_reference(self):
        return self.physics_arm_command()[:4]

    def physics_arm_command(self) -> PhysicsArmCommand:
        """Snapshot the target, its drive profile and mirror status under one lock."""
        with self._lock:
            if self.clock() >= self._linear_velocity_deadline:
                self._linear_velocity_m_s = 0.
                self._roll_velocity_rad_s = 0.
            timed_velocity = None
            if self._timed_arm is not None and self.clock() < self._linear_velocity_deadline:
                timed_velocity = self._timed_arm.get('velocity')
            return PhysicsArmCommand(self._q, self._linear_velocity_m_s, self._roll_velocity_rad_s,
                                     timed_velocity, self._automatic_arm, self._robot_mirror_active)

    def _cancel_timed(self, reason, *, invalidate_completed=False):
        self._automatic_arm = False
        if self._timed_arm is not None or (
            (invalidate_completed or self._final_sample_pending) and self._timed_report.get("state") == "completed"
        ):
            self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
            self._timed_report.update(state='cancelled', reason=reason)
            self._hold_evaluation = None
            self._final_sample_pending = False
        self._timed_arm = None

    def _accept_timed(self, raw):
        from elesim_protocol.timed_arm import validate
        raw = validate(raw)
        if raw['operation'] not in {'start','start_home','start_hug'}:
            if self._timed_report.get('id') != raw['id']:
                raise ValueError('timed arm id mismatch')
            if raw['operation'] == 'cancel':
                if self._timed_arm is not None or self._final_sample_pending:
                    self._cancel_timed('operator_cancelled')
            elif self._timed_arm is not None:self._timed_arm['heartbeat'] = self.clock()
            return
        if self._timed_arm is not None or self._final_sample_pending:raise ValueError('timed arm already active')
        if self._physics_profile.get('arm_control_mode') not in {'position', 'ideal'} or self._robot_mirror_active:
            raise ValueError('timed arm requires an ideal or position actuator without Robot mirroring')
        if not self._torque_enabled or self._claw_closed or any(abs(v)>1e-6 for v in self._go2_velocity):
            raise ValueError('timed arm requires torque, open claws and stationary base command')
        m = self.mapping
        from elesim_protocol import linear_effective_q_bounds
        bounds = np.array([linear_effective_q_bounds(m), [m.roll_q_min_rad,m.roll_q_max_rad],
            [m.seg1_q_min_rad,m.seg1_q_max_rad],[m.seg2_q_min_rad,m.seg2_q_max_rad]])
        q=np.asarray(raw['q'])
        if np.any(q<bounds[:,0]-1e-7) or np.any(q>bounds[:,1]+1e-7):raise ValueError('timed arm exceeds mapped bounds')
        if self.arm_clearance is not None:
            self.arm_clearance.check(q)
        from .simulation.physics_profile import SUPPORTED_SLEW
        slew=np.minimum(SUPPORTED_SLEW,self._physics_profile.get('command_slew_per_s',SUPPORTED_SLEW))
        if np.any(abs(np.diff(q,axis=0))>slew*raw['dt_s']+1e-6):
            raise ValueError('timed arm exceeds supported actuator slew')
        if np.abs(np.diff(q[:,0])).sum()>TRAVEL_BUDGET_M+1e-9:
            raise ValueError('timed arm exceeds linear motor travel budget')
        self._timed_serial += 1
        self._automatic_arm = False
        self._home_evaluation = raw['operation'] == 'start_home'
        self._hold_evaluation = None
        self._hold_report = {}
        self._hold_sample_key = None
        self._evaluated_timed_report = None
        self._final_sample_pending = False
        self._evaluation_clock_tick = 0
        self._timed_arm=dict(raw,started=None,heartbeat=self.clock(),commands=q)
        self._timed_report=dict(id=raw['id'],state='pending',tick=0,duration_s=(len(q)-1)*raw['dt_s'])

    def _timed_clearance_ok(self, measured_q, target):
        # The base may have tilted or lowered since admission of the full path.
        if self.arm_clearance is not None:
            try:
                self.arm_clearance.check_target(measured_q, target)
            except ValueError as exc:
                self._cancel_timed("arm_clearance")
                self._timed_report["detail"] = str(exc)
                self._q = measured_q
                return False
        return True

    def _check_hug_stand(self, task, read_body):
        from scipy.spatial.transform import Rotation
        from elesim_protocol.timed_arm import STAND_SPEED_LIMITS

        position, quat, linear, angular = read_body()
        if not np.isfinite(np.concatenate((position, quat, linear, angular))).all():
            raise ValueError("Invalid Go2 body measurement")
        rotation = Rotation.from_quat(np.roll(quat, -1))
        mount = position + rotation.apply(self.arm_clearance.mount)
        start, attitude = task.setdefault('stand_reference', (mount, rotation))
        if (np.linalg.norm(mount - start) > .002
                or (attitude.inv() * rotation).magnitude() > np.deg2rad(.25)):
            raise ValueError("Hug arm base moved beyond 2 mm or 0.25 degrees")
        # Sample on the physics thread. DDS is latest-only and may see either
        # the peak or the trough of a brief reaction to cylinder contact.
        squares = task.setdefault('stand_squares', deque(maxlen=5))
        squares.append((np.dot(linear, linear), np.dot(angular, angular)))
        speeds = np.sqrt(np.mean(squares, axis=0))
        self._timed_report['stand_rms_50ms'] = speeds.tolist()
        if np.any(speeds > STAND_SPEED_LIMITS):
            raise ValueError("Go2 speed exceeded stationary limits during Hug")

    def advance_sim_time(self, sim_time_s, measured_q, physics_dt, *, begin_hug=None, hold_for_hug=None,
                         read_body=None):
        """Called before physics commands, never from the DDS thread."""
        with self._lock:
            task=self._timed_arm
            if task is None:return
            if self.clock()-task['heartbeat']>.5:
                self._cancel_timed('heartbeat_expired');self._q=measured_q;return
            if not math.isfinite(physics_dt) or abs(task['dt_s']-physics_dt)>1e-9:
                self._cancel_timed('physics_dt_mismatch');self._q=measured_q;return
            actual=np.array([measured_q.linear_m,measured_q.roll_rad,measured_q.theta1_rad,measured_q.theta2_rad])
            if not np.isfinite(actual).all() or not math.isfinite(sim_time_s):
                self._cancel_timed('invalid_physics_feedback');return
            first_sample = task['started'] is None
            if first_sample:
                if np.any(abs(actual-task['commands'][0])>[.001,.015,.015,.015]):
                    self._cancel_timed('start_not_measured_home');self._q=measured_q;return
                task['started']=sim_time_s
            elapsed=sim_time_s-task['started']
            index=int(round(elapsed/task['dt_s']))
            self._evaluation_clock_tick = index
            if index<self._timed_report['tick']:
                self._cancel_timed('simulation_clock_reset');self._q=measured_q;return
            if task['operation']=='start_home':
                previous=task.get('clock_index',0)
                if index < previous or index > previous+1:
                    self._cancel_timed('simulation_clock_jump');self._q=measured_q;return
                task['clock_index']=index
                current=self._timed_report['tick']
                tol=np.array([.001,.015,.015,.015])
                if np.any(abs(actual-task['commands'][current])>tol):
                    self._cancel_timed('home_tracking_error');self._q=measured_q;return
                candidate=min(current+int(index>previous),len(task['commands'])-1)
                blocked = abs(actual-task['commands'][candidate]) > tol*.95
                if not blocked.any():
                    current = candidate
                elif candidate > current:
                    task['blocked_ticks'] = task.get('blocked_ticks', 0) + 1
                    task.setdefault('axis_blocks', np.zeros(4, dtype=int))[:] += blocked
                    if blocked[1]:
                        key = 'roll_only' if np.count_nonzero(blocked) == 1 else 'roll_and_other'
                        task[key] = task.get(key, 0) + 1
                if not self._timed_clearance_ok(measured_q, task['commands'][current]):
                    return
                self._q=SimQ(*task['commands'][current])
                self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
                if self.linear_velocity_enabled and 0 < current < len(task['commands'])-1:
                    slope = (task['commands'][current] - task['commands'][current-1]) / physics_dt
                    # Brake for a hold or reversal. The next admitted position
                    # bounds the velocity and the final sample always holds.
                    following = (task['commands'][current+1] - task['commands'][current]) / physics_dt
                    remaining_steps = len(task['commands']) - 1 - current
                    taper = min(1., remaining_steps * physics_dt / .05)
                    velocity = np.sign(slope) * np.minimum(abs(slope), abs(following))
                    velocity *= (slope * following > 0) * taper
                    # A different joint can hold the shared clock on the
                    # next tick. Leave braking room on axes already leading.
                    lag = (task['commands'][current] - actual) * np.sign(slope) / tol
                    velocity *= np.clip(.35 + lag, 0., 1.)
                    if blocked.any():
                        velocity = np.sign(slope) * np.minimum(
                            abs(velocity), np.maximum(lag, 0.) * tol / .05)
                    task['velocity'] = tuple(velocity)
                    self._linear_velocity_m_s = float(velocity[0])
                    self._roll_velocity_rad_s = float(velocity[1])
                    self._linear_velocity_deadline = self.clock() + .5
                self._timed_report.update(state='executing',tick=current)
                if current==len(task['commands'])-1:
                    print(f"[sim] Home {task['id']} blocked_ticks={task.get('blocked_ticks',0)} "
                          f"roll_only={task.get('roll_only',0)} roll_and_other={task.get('roll_and_other',0)} "
                          f"axis_blocks={list(map(int, task.get('axis_blocks',(0,0,0,0))))}",
                          flush=True)
                    self._timed_report['state']='completed';self._timed_arm=None
                    self._final_sample_pending = True
                return
            if index>self._timed_report['tick']+1:
                self._cancel_timed('simulation_clock_jump');self._q=measured_q;return
            index=min(index,len(task['commands'])-1)
            if np.any(abs(actual-np.array([self._q.linear_m,self._q.roll_rad,self._q.theta1_rad,self._q.theta2_rad]))>[.008,.12,.12,.12]):
                self._timed_report['tracking_error']=dict(actual=actual.tolist(),command=[
                    self._q.linear_m,self._q.roll_rad,self._q.theta1_rad,self._q.theta2_rad])
                self._cancel_timed('tracking_error');self._q=measured_q;return
            if not self._timed_clearance_ok(measured_q, task['commands'][index]):
                return
            if (task['operation'] == 'start_hug' and read_body is not None
                    and self.arm_clearance is not None and physics_dt == .01
                    and self._physics_profile.get('gains', {}).get('automatic_goal') == 'step_ticks_v1'):
                try:
                    self._check_hug_stand(task, read_body)
                except (RuntimeError, ValueError) as exc:
                    self._cancel_timed('go2_not_stationary')
                    self._timed_report['detail'] = str(exc)
                    self._q = measured_q
                    return
            if first_sample and task['operation'] == 'start_hug' and self._physics_profile['arm_control_mode'] == 'ideal':
                if begin_hug is None:
                    self._cancel_timed('hug_actuator_unavailable')
                    return
                begin_hug()
                self._hug_servo_active = True
            if first_sample and task['operation'] == 'start_hug' and hold_for_hug is not None:
                hold_for_hug()
            # Bind the profile when the sample is admitted, including the last
            # one which detaches the timed task before the physics step.
            self._automatic_arm = True
            self._q=SimQ(*task['commands'][index]);self._timed_report.update(state='executing',tick=index)
            if index==len(task['commands'])-1:
                self._timed_report['state']='completed';self._timed_arm=None
                self._final_sample_pending = True

    def finish_hug_servo(self):
        with self._lock:
            self._hug_servo_active = False

    def timed_arm_status(self):
        with self._lock:return dict(self._timed_report)

    def timed_arm_active(self):
        with self._lock:return self._timed_arm is not None

    def manipulation_evaluation_due(self, *, object_present=True):
        with self._lock:
            if self._timed_report.get('state') not in {'executing', 'completed'}:
                return False
            key = self._timed_serial, self._evaluation_clock_tick
            if not object_present:
                # A cylinder added later cannot provide evidence for an earlier tick.
                self._hold_sample_key = key
                if self._final_sample_pending:
                    self._automatic_arm = False
                self._final_sample_pending = False
                return False
            return key != self._hold_sample_key

    def sample_manipulation_evaluation(self, robot, obj, actual, dt, measured_joints=None, *, mover=None, radius_m=.05):
        """Physics-only evidence; exposes no object pose to the controller."""
        with self._lock:
            report = dict(self._timed_report)
            command = [self._q.linear_m,self._q.roll_rad,self._q.theta1_rad,self._q.theta2_rad]
            if report.get('state') not in {'executing','completed'} or obj is None:return
            key=(self._timed_serial,self._evaluation_clock_tick)
            if key==self._hold_sample_key:return
            self._hold_sample_key=key
            from .simulation.hold_evaluation import HoldEvaluation
            if self._hold_evaluation is None:
                self._hold_evaluation = HoldEvaluation(
                    radius_m=radius_m, roll_bounds=(self.mapping.roll_q_min_rad, self.mapping.roll_q_max_rad))
                self._hold_evaluation.reset(report['id'])
            evaluation=self._hold_evaluation
            home = self._home_evaluation
            # Contact forces are sampled before the ideal joints are restored.
            # A stop holds the pose that will be present at the step boundary.
            ideal = self._physics_profile.get('arm_control_mode') == 'ideal' and not self._hug_servo_active
            stop_pose = self._q
        try:
            solved = None
            if mover is not None:
                positions, solved = evaluation.measure_arm(mover, obj)
                q = mover.four_dof_q(positions)
                actual = [q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad]
                measured_joints = dict(zip(mover.joint_names, positions, strict=True))
            if not ideal:
                stop_pose = SimQ(*actual)
            if home:
                result = evaluation.sample_home(robot, obj, measured_joints, solved)
            else:
                result = evaluation.sample(robot, obj, actual, command, dt, measured_joints, solved)
        except Exception as exc:
            # A failed graph read must still stop a servo at its measured
            # pose. Never perform the slow fallback while holding the lock.
            if not ideal and mover is not None and actual is None:
                try:
                    stop_pose = mover.measured_4dof_q()
                except Exception as read_error:
                    exc = RuntimeError(f"{exc}; joint read failed: {read_error}")
            with self._lock:
                if (key == (self._timed_serial, self._evaluation_clock_tick)
                        and self._timed_report.get('state') in {'executing', 'completed'}):
                    self._hold_report=dict(id=report['id'],tick=report['tick'],success=False,error=str(exc)[:256])
                    self._cancel_timed('physical_evaluation_failed');self._q=stop_pose
            return
        result['tick']=report['tick']
        with self._lock:
            if (key!=(self._timed_serial,self._evaluation_clock_tick)
                    or self._timed_report.get('state') not in {'executing','completed'}):return
            if result.get('success') and not self._hold_report.get('success'):
                print(f"[sim] measured hold reached at tick {report['tick']} id={report['id']}", flush=True)
            self._hold_report=result
            self._evaluated_timed_report = report
            if self._timed_report['state'] == 'completed':
                self._hold_evaluation = None
                if self._final_sample_pending:
                    self._automatic_arm = False
            if result.get('forbidden'):
                self._cancel_timed('physical_contact_fault' if result.get('physical_fault') else 'forbidden_object_contact')
                self._q=stop_pose
            self._final_sample_pending = False

    def timed_feedback(self):
        """Publish the most recent physically evaluated tick while hug is running."""
        with self._lock:
            report = self._timed_report
            evidence = self._hold_report
            evaluated = getattr(self, '_evaluated_timed_report', None)
            if self._final_sample_pending:
                # The terminal contact sample is taken after scene.step().
                # A DDS flush in between cannot authorize the next motion.
                report = dict(report, state='executing')
            if (report.get('state') == 'executing' and not self._home_evaluation
                    and evaluated and evaluated.get('id') == report.get('id')
                    and evidence.get('tick') == evaluated.get('tick')):
                report = evaluated
            return dict(report), dict(evidence)

    def manipulation_evaluation_status(self):
        with self._lock:return dict(self._hold_report)

    def reset_arm_for_scene(self, q: SimQ) -> None:
        # UI scene resets can bypass the Pilot's sim_reset command. Discard
        # the old trajectory before the next physics tick can overwrite Home.
        with self._lock:
            self._cancel_timed('scene_reset', invalidate_completed=True)
            self._hold_evaluation = None
            self._hold_report = {}
            self._claw_closed = False
            self.seed_estimate_q(q)

    def seed_estimate_q(self, q: SimQ) -> None:
        with self._lock:
            self._automatic_arm = False
            self._robot_mirror_active = False
            self._hug_servo_active = False
            self._q = q
            self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0

    def hold_for_scene_rebuild(self, q: SimQ) -> None:
        with self._lock:
            self._cancel_timed("scene_rebuild", invalidate_completed=True)
            self._hold_evaluation = None
            self._go2_velocity = (0.0, 0.0, 0.0)
            self._home_gait = None
            if not self._robot_mirror_active:
                self._q = q
            self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0

    def ik_target_xyz(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._ik_target is None else self._ik_target.copy()

    def ik_target_dir(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._ik_direction is None else self._ik_direction.copy()

    def claw_closed(self) -> bool:
        with self._lock:
            return bool(self._claw_closed)

    def control_feedback(self) -> dict[str, bool]:
        """Report the virtual actuator state applied by this Sim process."""
        with self._lock:
            return {'torque_enabled':self._torque_enabled, 'claw_closed':self._claw_closed}

    def gait_motion(self):
        with self._lock:
            # Key release is a single neutral command. It may finish the local
            # bounded landing while the motion lease remains valid. Revocation,
            # E-stop and scene reset independently clear _home_gait.
            teleop_stop = (self._home_gait == "brake" and self._gait_segment == "teleop-brake"
                           and self._go2_velocity == (0., 0., 0.))
            # Plain MPC teleop needs the same expiry even without a Home policy.
            if ((self._manual_velocity or self._home_gait is not None)
                    and not teleop_stop and self.clock() >= self._gait_deadline):
                return (0., 0., 0.), None, self._gait_sequence, None, None
            return (self._go2_velocity, self._home_gait, self._gait_sequence,
                    self._gait_segment if self._home_gait else None,
                    self._gait_brake_circle if self._home_gait else None)

    def go2_vel(self) -> tuple[float, float, float]:
        return self.gait_motion()[0]

    def update_go2_mirror(
        self,
        *,
        base_pos: Optional[tuple[float, float, float]] = None,
        base_rpy: Optional[tuple[float, float, float]] = None,
        leg_q: Optional[tuple[float, ...]] = None,
    ) -> None:
        with self._lock:
            if base_pos is not None:
                self._go2_base_pos = tuple(_vector(base_pos, 3, name="go2 base pos"))
            if base_rpy is not None:
                self._go2_base_rpy = tuple(_vector(base_rpy, 3, name="go2 base rpy"))
            if leg_q is not None:
                self._go2_leg_q = tuple(_vector(leg_q, 12, name="go2 leg q"))

    def apply_robot_telemetry(self, payload: Mapping[str, Any], *, origin: MirrorOrigin | None = None) -> None:
        """Replace presentation state without creating a motion command."""
        q = _vector(payload.get("q"), 4, name="measured robot q")
        claw_closed = payload.get("claw_closed")
        if claw_closed is not None and type(claw_closed) is not bool:
            raise ValueError("measured claw_closed must be boolean")
        go2 = payload.get("go2", {})
        if not isinstance(go2, Mapping):
            raise ValueError("go2 telemetry must be an object")
        optional = {}
        for key, nested, length in (
            ("go2_base_pos", "position", 3),
            ("go2_base_rpy", "rpy", 3),
            ("go2_leg_q", "leg_q", 12),
        ):
            value = payload.get(key, go2.get(nested))
            optional[key] = None if value is None else tuple(_vector(value, length, name=key))
        # All fields must validate before a sample can consume a pending reset.
        if origin is not None and payload.get("go2_pose_source", "measured") == "measured":
            optional["go2_base_pos"], optional["go2_base_rpy"] = origin.transform(
                optional["go2_base_pos"], optional["go2_base_rpy"], self.clock())
        with self._lock:
            self._hug_servo_active = False
            self._cancel_timed("robot_mirror", invalidate_completed=True)
            self._q = SimQ(*q)
            self._robot_mirror_active = True
            self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
            self._go2_velocity = (0.0, 0.0, 0.0)
            self._home_gait = None
            if claw_closed is not None:
                self._claw_closed = claw_closed
            self._go2_base_pos = optional["go2_base_pos"]
            self._go2_base_rpy = optional["go2_base_rpy"]
            self._go2_leg_q = optional["go2_leg_q"]
            self._last_update_at = self.clock()

    @property
    def robot_mirror_active(self) -> bool:
        with self._lock:
            return self._robot_mirror_active

    def go2_base_pos(self) -> Optional[tuple[float, float, float]]:
        with self._lock:
            return self._go2_base_pos

    def go2_base_rpy(self) -> Optional[tuple[float, float, float]]:
        with self._lock:
            return self._go2_base_rpy

    def go2_leg_q(self) -> Optional[tuple[float, ...]]:
        with self._lock:
            return self._go2_leg_q

    def go2_sport_pose(self) -> str:
        with self._lock:
            return self._go2_sport_pose

    def go2_sport_pose_seq(self) -> int:
        with self._lock:
            return self._go2_sport_pose_seq

    def go2_obstacles_avoid_enabled(self) -> bool:
        with self._lock:
            return self._obstacles_avoid_enabled

    def go2_obstacles_avoid_seq(self) -> int:
        with self._lock:
            return self._obstacles_avoid_seq

    def sim_reset_seq(self) -> int:
        with self._lock:
            return self._sim_reset_seq

    def sim_target_xyz(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._sim_target is None else self._sim_target.copy()

    def debug_markers(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(marker) for marker in self._debug_markers]

    def host_state_age_s(self) -> Optional[float]:
        with self._lock:
            if self._last_update_at is None:
                return None
            return max(0.0, float(self.clock() - self._last_update_at))


__all__ = ["SimulationStateSource"]
