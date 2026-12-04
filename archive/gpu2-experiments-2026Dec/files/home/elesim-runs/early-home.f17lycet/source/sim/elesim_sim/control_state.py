"""Thread-safe command state consumed by the Genesis runtime."""

from __future__ import annotations

import math
import copy
import threading
import time
from numbers import Real
from typing import Any, Mapping, Optional

import numpy as np
from elesim_protocol.hug_linear import TRAVEL_BUDGET_M

from elesim_protocol import MotionCommandRequest, SimMappingConfig, SimQ, default_start_sim_q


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


class SimulationStateSource:
    """Latest-value command mailbox shared by protocol and simulation threads."""

    def __init__(
        self,
        mapping: SimMappingConfig,
        *,
        clock=time.monotonic,
        mock_object_state: Any = None,
        linear_velocity_enabled: bool = False,
    ) -> None:
        self.mapping = mapping
        self.clock = clock
        self._lock = threading.RLock()
        self._q = default_start_sim_q(mapping)
        self.linear_velocity_enabled = linear_velocity_enabled
        self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
        self._linear_velocity_deadline = 0.0
        self._ik_target: Optional[np.ndarray] = None
        self._ik_direction: Optional[np.ndarray] = None
        self._claw_closed = False
        self._go2_velocity = (0.0, 0.0, 0.0)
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
        self._hold_evaluation = None
        self._hold_report = {}
        self._hold_sample_key = None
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
                self._go2_velocity = (0.0, 0.0, 0.0)
            return command
        raise ValueError("unsupported_command")

    def apply_target(self, payload: Mapping[str, Any]) -> None:
        parsed = MotionCommandRequest.from_payload(payload)
        body = parsed.raw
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
            self._robot_mirror_active = False
            if self._timed_arm is not None:
                raise ValueError('timed arm owns motion; cancel it first')
            if parsed.mock_hug is not None:
                if self._mock_object_state is None:
                    raise ValueError("mock hug support is unavailable")
                self._mock_object_state.accept_execution(
                    parsed.mock_hug.solution_id,
                    parsed.mock_hug.object_revision,
                    parsed.mock_hug.object_sha256,
                    parsed.mock_hug.final_q,
                )
            if parsed.q is not None:
                self._q = SimQ(*parsed.q)
                self._linear_velocity_m_s = velocity or 0.0
                self._linear_velocity_deadline = self.clock() + 0.5
            if parsed.go2_velocity is not None:
                self._go2_velocity = tuple(parsed.go2_velocity)
            if "target" in body:
                self._ik_target = np.asarray(_vector(body["target"], 3, name="target"), dtype=float)
            if "target_dir" in body:
                self._ik_direction = np.asarray(
                    _vector(body["target_dir"], 3, name="target_dir"),
                    dtype=float,
                )
            if "claw_closed" in body:
                if not isinstance(body["claw_closed"], bool):
                    raise ValueError("claw_closed must be boolean")
                self._claw_closed = body["claw_closed"]
            if "sim_target" in body:
                self._sim_target = np.asarray(
                    _vector(body["sim_target"], 3, name="sim_target"),
                    dtype=float,
                )
            if "debug_markers" in body:
                if not isinstance(body["debug_markers"], list):
                    raise ValueError("debug_markers must be a list")
                self._debug_markers = [
                    dict(marker) for marker in body["debug_markers"] if isinstance(marker, Mapping)
                ]
            if "go2_sport_pose" in body:
                pose = str(body["go2_sport_pose"]).strip().lower()
                if not pose:
                    raise ValueError("go2_sport_pose must not be empty")
                self._go2_sport_pose = pose
                self._go2_sport_pose_seq += 1
            if "go2_obstacles_avoid_enable" in body:
                enabled = body["go2_obstacles_avoid_enable"]
                if not isinstance(enabled, bool):
                    raise ValueError("go2_obstacles_avoid_enable must be boolean")
                self._obstacles_avoid_enabled = enabled
                self._obstacles_avoid_seq += 1
            self._last_update_at = self.clock()

    def revoke_control(self) -> None:
        with self._lock:
            self._cancel_timed('lease_revoked')
            self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
            self._robot_mirror_active = False
            self._go2_velocity = (0.0, 0.0, 0.0)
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
        """Atomic position and velocity feed-forward for the local physics step."""
        with self._lock:
            if self.clock() >= self._linear_velocity_deadline:
                self._linear_velocity_m_s = 0.
                self._roll_velocity_rad_s = 0.
            return self._q, self._linear_velocity_m_s, self._roll_velocity_rad_s

    def _cancel_timed(self, reason):
        if self._timed_arm is not None:
            self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
            self._timed_report.update(state='cancelled', reason=reason)
        self._timed_arm = None

    def _accept_timed(self, raw):
        from elesim_protocol.timed_arm import validate
        raw = validate(raw)
        if raw['operation'] not in {'start','start_home'}:
            if self._timed_report.get('id') != raw['id']:
                raise ValueError('timed arm id mismatch')
            if raw['operation'] == 'cancel':self._cancel_timed('operator_cancelled')
            elif self._timed_arm is not None:self._timed_arm['heartbeat'] = self.clock()
            return
        if self._timed_arm is not None:raise ValueError('timed arm already active')
        if self._physics_profile.get('arm_control_mode')!='position' or self._robot_mirror_active:
            raise ValueError('timed arm requires physical position actuators without Robot mirroring')
        if not self._torque_enabled or self._claw_closed or any(abs(v)>1e-6 for v in self._go2_velocity):
            raise ValueError('timed arm requires torque, open claws and stationary base command')
        m = self.mapping
        from elesim_protocol import linear_effective_q_bounds
        bounds = np.array([linear_effective_q_bounds(m), [m.roll_q_min_rad,m.roll_q_max_rad],
            [m.seg1_q_min_rad,m.seg1_q_max_rad],[m.seg2_q_min_rad,m.seg2_q_max_rad]])
        q=np.asarray(raw['q'])
        if np.any(q<bounds[:,0]-1e-7) or np.any(q>bounds[:,1]+1e-7):raise ValueError('timed arm exceeds mapped bounds')
        from .simulation.physics_profile import SUPPORTED_SLEW
        slew=np.minimum(SUPPORTED_SLEW,self._physics_profile.get('command_slew_per_s',SUPPORTED_SLEW))
        if np.any(abs(np.diff(q,axis=0))>slew*raw['dt_s']+1e-6):
            raise ValueError('timed arm exceeds supported actuator slew')
        if np.abs(np.diff(q[:,0])).sum()>TRAVEL_BUDGET_M+1e-9:
            raise ValueError('timed arm exceeds linear motor travel budget')
        self._timed_serial += 1
        self._hold_evaluation = None
        self._hold_report = {}
        self._hold_sample_key = None
        self._timed_arm=dict(raw,started=None,heartbeat=self.clock(),commands=q)
        self._timed_report=dict(id=raw['id'],state='pending',tick=0,duration_s=(len(q)-1)*raw['dt_s'])

    def advance_sim_time(self, sim_time_s, measured_q, physics_dt):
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
            if task['started'] is None:
                if np.any(abs(actual-task['commands'][0])>[.001,.015,.015,.015]):
                    self._cancel_timed('start_not_measured_home');self._q=measured_q;return
                task['started']=sim_time_s
            elapsed=sim_time_s-task['started']
            index=int(round(elapsed/task['dt_s']))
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
                    if blocked[1]:
                        key = 'roll_only' if np.count_nonzero(blocked) == 1 else 'roll_and_other'
                        task[key] = task.get(key, 0) + 1
                self._q=SimQ(*task['commands'][current])
                self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
                if self.linear_velocity_enabled and 0 < current < len(task['commands'])-1:
                    # Use the admitted segment's slope, including when the
                    # tracking guard is waiting at this sample. The actuator
                    # tapers assistance to zero at the measured setpoint.
                    slope = (task['commands'][current, 0] - task['commands'][current-1, 0]) / physics_dt
                    self._linear_velocity_m_s = float(slope)
                    self._roll_velocity_rad_s = float(
                        (task['commands'][current, 1] - task['commands'][current-1, 1]) / physics_dt)
                    self._linear_velocity_deadline = self.clock() + .5
                self._timed_report.update(state='executing',tick=current)
                if current==len(task['commands'])-1:
                    print(f"[sim] Home {task['id']} blocked_ticks={task.get('blocked_ticks',0)} "
                          f"roll_only={task.get('roll_only',0)} roll_and_other={task.get('roll_and_other',0)}",
                          flush=True)
                    self._timed_report['state']='completed';self._timed_arm=None
                return
            if index>self._timed_report['tick']+1:
                self._cancel_timed('simulation_clock_jump');self._q=measured_q;return
            index=min(index,len(task['commands'])-1)
            if np.any(abs(actual-np.array([self._q.linear_m,self._q.roll_rad,self._q.theta1_rad,self._q.theta2_rad]))>[.008,.12,.12,.12]):
                self._timed_report['tracking_error']=dict(actual=actual.tolist(),command=[
                    self._q.linear_m,self._q.roll_rad,self._q.theta1_rad,self._q.theta2_rad])
                self._cancel_timed('tracking_error');self._q=measured_q;return
            self._q=SimQ(*task['commands'][index]);self._timed_report.update(state='executing',tick=index)
            if index==len(task['commands'])-1:
                self._timed_report['state']='completed';self._timed_arm=None

    def timed_arm_status(self):
        with self._lock:return dict(self._timed_report)

    def timed_arm_active(self):
        with self._lock:return self._timed_arm is not None

    def manipulation_evaluation_due(self):
        with self._lock:
            return (self._timed_report.get('state') in {'executing','completed'}
                and (self._timed_serial,self._timed_report['tick'])!=self._hold_sample_key)

    def sample_manipulation_evaluation(self, robot, obj, actual, dt):
        """Physics-only evidence; exposes no object pose to the controller."""
        with self._lock:
            report = dict(self._timed_report)
            command = [self._q.linear_m,self._q.roll_rad,self._q.theta1_rad,self._q.theta2_rad]
            if report.get('state') not in {'executing','completed'} or obj is None:return
            key=(self._timed_serial,report['tick'])
            if key==self._hold_sample_key:return
            self._hold_sample_key=key
            from .simulation.hold_evaluation import HoldEvaluation
            if self._hold_evaluation is None:
                self._hold_evaluation=HoldEvaluation()
                self._hold_evaluation.reset(report['id'])
            evaluation=self._hold_evaluation
        try:result=evaluation.sample(robot,obj,actual,command,dt)
        except Exception as exc:
            with self._lock:
                if key[0]==self._timed_serial:
                    self._hold_report=dict(id=report['id'],tick=report['tick'],success=False,error=str(exc)[:256])
                    self._cancel_timed('physical_evaluation_failed');self._q=SimQ(*actual)
            return
        result['tick']=report['tick']
        with self._lock:
            if (key!=(self._timed_serial,self._timed_report.get('tick'))
                    or self._timed_report.get('state') not in {'executing','completed'}):return
            self._hold_report=result
            if result.get('forbidden') and self._timed_arm is not None:
                self._cancel_timed('physical_contact_fault' if result.get('physical_fault') else 'forbidden_object_contact')
                self._q=SimQ(*actual)

    def manipulation_evaluation_status(self):
        with self._lock:return dict(self._hold_report)

    def seed_estimate_q(self, q: SimQ) -> None:
        with self._lock:
            self._robot_mirror_active = False
            self._q = q
            self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0

    def hold_for_scene_rebuild(self, q: SimQ) -> None:
        with self._lock:
            self._go2_velocity = (0.0, 0.0, 0.0)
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

    def go2_vel(self) -> tuple[float, float, float]:
        with self._lock:
            return tuple(self._go2_velocity)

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

    def apply_robot_telemetry(self, payload: Mapping[str, Any]) -> None:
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
        with self._lock:
            self._q = SimQ(*q)
            self._robot_mirror_active = True
            self._linear_velocity_m_s = self._roll_velocity_rad_s = 0.0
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
