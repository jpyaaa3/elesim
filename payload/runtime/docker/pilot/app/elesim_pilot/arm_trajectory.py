"""Pilot-owned cuRobo planning and measured-state-gated path execution.

CUDA work stays off the DDS thread. Only tick/execute/cancel on that thread
may send samples. No automatic torque-on, gripper command or replanning.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import asdict, dataclass
import os
import multiprocessing
from multiprocessing.connection import wait
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import yaml

from elesim_protocol import CAPABILITY_ARM_WITHOUT_CLAW, linear_effective_q_bounds
from elesim_protocol.timed_arm import STAND_SPEED_LIMITS
from elesim_protocol.payloads import ARM_PATH_CAPABILITY, ARM_PATH_CHUNK_SIZE, ARM_STREAM_CAPABILITY
from elesim_pilot.operator import current_request_id
from elesim_pilot.trajectory_store import TrajectoryStore, validate_replay
from elesim_pilot.robot.arm.iklib.kinematics import _ReachModel, base_world_transform_from_context

_GO2_STATIONARY_LINEAR_SPEED_MPS, _GO2_STATIONARY_ANGULAR_SPEED_RADPS = STAND_SPEED_LIMITS
# The GO2 pose estimate jitters by roughly 0.6 mm / 0.1 deg while standing
# still. A 10 um element-wise matrix comparison treated that sensor noise as
# real base motion and made every prepared path unexecutable.
_ARM_BASE_POSITION_TOLERANCE_M = 0.002
_ARM_BASE_ANGLE_TOLERANCE_RAD = np.deg2rad(0.25)
_TRAJECTORY_REBASE_AFTER_S = 0.1
_TRAJECTORY_MAX_TICK_STALL_S = 0.25
_TRAJECTORY_GOAL_SETTLE_STABLE_SAMPLES = 3
_CUROBO_STAGE_TIMEOUTS_S = {
    "Starting CUDA worker": 30.0,
    "Loading CUDA and collision model": 900.0,
    "Initializing CUDA position IK solver": 900.0,
    "Solving position IK": 180.0,
    "Planning collision-checked joint path": 180.0,
    "Validating path and grasp FK": 180.0,
}


class StaleArmMeasurement(RuntimeError):
    """The selected endpoint is connected but its sample needs refreshing."""


@dataclass
class _RobotPath:
    """Upload progress is distinct from execution progress (ArmTrajectory._index)."""

    id: str
    progress_at: float
    sent: int = 0
    received: int = 0
    started: bool = False
    ready: bool = False

    def observe(self, runner: ArmTrajectory, now, measured):
        raw = runner.connection.trajectory_telemetry
        positions, _ = runner._plan
        if raw.get("arm_profile") != "normal":
            raise RuntimeError("Robot changed arm profile during trajectory")
        if runner._manual_hug_plan:
            measured_planning_start(measured, runner._robot_hug.bounds)
        if not self.started and np.any(np.abs(measured-runner._start) > [.001, .015, .015, .015]):
            raise RuntimeError("measured start moved during upload; replan")
        if now-self.progress_at > 3.:
            raise RuntimeError("Robot did not confirm path progress within 3 seconds")
        report = raw.get("arm_path", {})
        if report.get("id") != self.id:
            if self.received:
                raise RuntimeError("Robot lost the prepared path")
            return  # Telemetry from a previous run cannot authorize a start.
        state = report["state"]
        received, consumed = report["received"], report["consumed"]
        if state == "aborted":
            raise RuntimeError("Robot aborted the prepared path")
        if (not self.received <= received <= self.sent or not runner._index <= consumed <= received
                or (state != "loading" and received != len(positions))
                or (state in ("running", "completed") and not self.started)
                or (state == "loading" and self.ready)
                or (runner._phase == "settling" and state != "completed")):
            raise RuntimeError("inconsistent Robot path progress")
        if received > self.received or consumed > runner._index:
            self.progress_at = now
        self.received = received
        if state == "ready":
            self.ready = True
        if consumed > runner._index:
            # Compare this measurement with the Robot's actual progress,
            # never the end of a chunk or a prediction from the Pilot clock.
            runner._index = consumed
            runner._last = positions[consumed-1].copy()
            runner.state.set_q(*map(float, runner._last))
            runner.connection.state_sink.remember_trajectory_q(runner._last.tolist())
        if state == "completed" and runner._phase == "executing":
            runner._phase, runner._settling_at = "settling", now
            runner._next_at = min(now, runner._next_at)

    def tick(self, runner: ArmTrajectory, now, measured, base):
        positions, dt = runner._plan
        if not self.ready:
            # Yield to DDS at least every four chunks to bound the backlog
            # ahead of an operator stop or lease release.
            while self.sent < min(len(positions), self.received + 4*ARM_PATH_CHUNK_SIZE):
                if runner._consume_cancel():
                    return
                runner._feedback(torque=True)
                points = positions[self.sent:self.sent+ARM_PATH_CHUNK_SIZE].tolist()
                runner.connection.send_arm_path(dict(
                    op="chunk", id=self.id, offset=self.sent, count=len(positions),
                    period_us=round(dt*1e6), points=points), runner._route)
                self.sent += len(points)
            runner._stage = f"Robot received {self.received}/{len(positions)} samples"
            runner._next_at = now
            return
        if not self.started:
            if runner._manual_hug_plan:
                from .robot_hug import require_home
                require_home(measured, positions[0])
                runner._robot_hug.validate(base, before_start=True)
            if (runner._digest() != runner._digest_at_plan or runner.clock()-runner._prepared_at > 120
                    or runner._busy()):
                raise RuntimeError("plan expired or changed during upload; replan")
            operation = dict(op="start", id=self.id, start_q=runner._start.tolist())
        else:
            operation = dict(op="keepalive", id=self.id)
        runner._feedback(torque=True)
        if runner.clock() - runner._next_at > _TRAJECTORY_MAX_TICK_STALL_S:
            raise RuntimeError("Arm trajectory missed the control deadline")
        if runner._consume_cancel():
            return
        runner.connection.send_arm_path(operation, runner._route)
        if not self.started:
            self.started = True
            runner._execution_started_at = self.progress_at = runner.clock()
        runner._next_at = runner.clock() + .025
        runner._stage = "Robot executing prepared trajectory"


def _planning_world(path, digest):
    # Parse the bytes checked against the request. A later reread could cache
    # a different collision environment under the original plan's key.
    data = Path(path).read_bytes()
    if not digest or hashlib.sha256(data).hexdigest() != digest[-1]:
        raise RuntimeError("cuRobo world changed before loading, replan with the current world")
    world = yaml.safe_load(data)
    if not isinstance(world, dict):
        raise ValueError("cuRobo world must be a mapping; {} explicitly means empty")
    return world


def _curobo_worker_process(connection, model_dir: str, world_path: str, startup_digest=None, see_channel=None,
                           body_from_plate=None, startup_channel=None) -> None:
    """Keep the CUDA context in an isolated, restartable process.

    cuRobo/Torch calls can block inside native CUDA code, where Python thread
    cancellation cannot run. The Pilot can terminate this process without
    disturbing its DDS thread or the Robot lease.
    """
    planner = None
    planner_digest = None
    empty_world = False

    def send_stage(stage):
        connection.send({"type": "stage", "stage": stage})

    def load(digest):
        world = _planning_world(world_path, digest)
        from elesim_pilot.robot.arm.curobo import CuRoboPlanner
        return CuRoboPlanner(model_dir, world=world, body_from_plate=body_from_plate), not bool(world)

    from elesim_pilot.curobo_warmup import restore
    # Startup events use a separate, one-way pipe. They cannot be confused
    # with replies to queued plan, SEE or Home requests.
    cache = None

    def startup(stage, reason=""):
        if startup_channel is not None:
            startup_channel.send((stage, time.monotonic(), cache, reason[:240]))

    try:
        startup("cache")
        cache = restore(Path(model_dir), Path(world_path))
        if startup_digest is not None:
            startup("loading")
            planner, empty_world = load(startup_digest)
            if startup_channel is None:
                planner.warmup()
            else:
                planner.warmup(progress=startup)
            planner_digest = startup_digest
            startup("ready")
            print("[pilot] cuRobo planner ready", flush=True)
    except Exception as exc:
        startup("failed", str(exc))
        print(f"[pilot] cuRobo startup failed: {exc}", flush=True)
        return
    finally:
        if startup_channel is not None:
            startup_channel.close()

    while True:
        try:
            if see_channel is not None and connection not in wait([connection, see_channel]):
                query = see_channel.recv()
                try:
                    if planner is None:
                        raise RuntimeError("cuRobo not initialized")
                    result = planner.see_segments(**query["arguments"])
                    see_channel.send((query["id"], result))
                except Exception as exc:
                    see_channel.send((query["id"], str(exc)))
                continue
            request = connection.recv()
        except (EOFError, OSError):
            return
        if request.get("type") == "stop":
            return
        try:
            digest = tuple(request["digest"])
            if planner is None or planner_digest != digest:
                send_stage("Loading CUDA and collision model")
                planner, empty_world = load(digest)
                planner_digest = digest

            if body_from_plate is not None:
                planner.set_base(request["base"])
            if request.get("type") == "home":
                path = planner.plan_joint(request["start"], request["goal"])
                connection.send(dict(type="home", positions=path.positions))
                continue

            expected_bounds = np.asarray(request["expected_bounds"], dtype=float)
            if not np.allclose(planner.bounds, expected_bounds, atol=1e-9, rtol=0):
                raise RuntimeError("planning model differs from configured joint bounds")

            if request.get("type") == "validate_hug":
                if body_from_plate is None or not empty_world:
                    raise RuntimeError("Robot Hug requires the mounted empty file world")
                send_stage("Checking Robot Hug with cuRobo")
                planner.validate_hug_path(request["positions"], start=request["start"],
                                          max_step=request["max_step"])
                connection.send({"type": "validate_hug", "ok": True})
                continue

            start = np.asarray(request["start"], dtype=float)
            target = np.asarray(request["target"], dtype=float)
            base = np.asarray(request["base"], dtype=float)
            local = base[:3, :3].T @ (target-base[:3, 3])
            if request.get("saved") is not None:
                send_stage("Validating saved trajectory")
                replay = validate_replay(planner, request["saved"], start, local)
                connection.send(dict(type="result", ok=True, replay=replay, empty_world=empty_world))
                continue
            send_stage("Solving position IK")
            goal, path, goal_local = planner.plan_to_target(
                start, local, direction=_plate_direction(base, request.get("target_dir")),
                progress=send_stage)
            goal = np.asarray(goal, dtype=float)
            goal_local = np.asarray(goal_local, dtype=float)
            if (goal_local.shape != (3,) or not np.isfinite(goal_local).all()
                    or np.linalg.norm(goal_local-local) > 1e-6):
                raise RuntimeError("cuRobo goal differs from the target object centre")

            send_stage("Validating path and grasp FK")
            positions = np.asarray(path.positions, dtype=float)
            dt = float(path.dt_s)
            if (positions.ndim != 2 or positions.shape[1] != 4
                    or not 2 <= len(positions) <= 4000
                    or not np.isfinite(positions).all()
                    or not np.isfinite(dt) or not 0.03 <= dt <= 0.1
                    or (len(positions)-1)*dt > 120):
                raise RuntimeError("invalid or oversized timed trajectory")
            subdivisions = max(1, int(np.ceil(dt / 0.025)))
            if subdivisions > 1:
                dense = [positions[0]]
                for left, right in zip(positions[:-1], positions[1:]):
                    dense.extend(left + (right-left) * (step/subdivisions)
                                 for step in range(1, subdivisions+1))
                positions = np.asarray(dense, dtype=float)
                dt /= subdivisions
            if len(positions) > 5000:
                raise RuntimeError("resampled trajectory exceeds 5000 waypoints")
            planner.validate_path(positions, target_sphere_center=local)
            if not np.allclose(positions[0], start, atol=1e-4, rtol=0):
                raise RuntimeError("trajectory start differs from measured start")
            fk = [planner.forward(q)["position"] for q in (start, positions[-1])]
            if np.linalg.norm(np.asarray(fk[-1])-local) > 0.001:
                raise RuntimeError("trajectory endpoint does not place the target between the claws")
            response = {
                "type": "result", "ok": True, "goal": goal.tolist(),
                "positions": positions.tolist(), "dt": dt,
                "fk": fk, "goal_xyz": goal_local.tolist(),
                "empty_world": empty_world,
            }
        except Exception as exc:
            response = {"type": "result", "ok": False, "error": str(exc)}
        try:
            connection.send(response)
        except (BrokenPipeError, EOFError, OSError):
            return


def arm_base_pose_delta(reference, current):
    """Return translation and geodesic rotation delta for two world poses."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if (reference.shape != (4, 4) or current.shape != (4, 4)
            or not np.isfinite(reference).all() or not np.isfinite(current).all()):
        raise RuntimeError("invalid measured arm base transform")
    position_m = float(np.linalg.norm(reference[:3, 3] - current[:3, 3]))
    relative = reference[:3, :3].T @ current[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.) / 2., -1., 1.))
    angle_rad = float(np.arccos(cosine))
    return position_m, angle_rad


class ArmBaseMoved(RuntimeError):
    """A valid plan no longer starts in the measured arm-base frame."""


def arm_base_clearance_reserve(*, reconstruction_only=False):
    if reconstruction_only:
        return .010, np.deg2rad(1.)
    return _ARM_BASE_POSITION_TOLERANCE_M, _ARM_BASE_ANGLE_TOLERANCE_RAD


def require_stable_arm_base(reference, current, *, reconstruction_only=False):
    """Reject meaningful base motion while tolerating measured pose jitter."""
    position_m, angle_rad = arm_base_pose_delta(reference, current)
    if reconstruction_only:
        # The camera uses measured world poses. Path clearance is checked separately.
        return
    position_limit, angle_limit = arm_base_clearance_reserve()
    if (position_m > position_limit + 1e-12
            or angle_rad > angle_limit + 1e-12):
        raise ArmBaseMoved(
            "arm base moved; replan "
            f"(translation {position_m * 1000:.2f} mm / "
            f"{position_limit * 1000:.2f} mm, "
            f"rotation {np.rad2deg(angle_rad):.3f} deg / "
            f"{np.rad2deg(angle_limit):.3f} deg)"
        )


def q_values(q):
    return np.array([q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad], dtype=float)


def measured_planning_start(measured, bounds):
    """Project only sub-millimetre encoder/servo error at a joint boundary.

    Model limits, IK goals and every generated waypoint stay strictly bounded.
    Keep measured feedback unchanged for execution's start/route checks.
    """
    q = np.asarray(measured, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    if q.shape != (4,) or bounds.shape != (4, 2) or not np.isfinite(q).all():
        raise RuntimeError("invalid measured planning start or joint bounds")
    projected = np.clip(q, bounds[:, 0], bounds[:, 1])
    # Linear: 0.20 mm; rotary: 0.001 rad (~0.057 degrees).
    tolerance = np.array([0.0002, 0.001, 0.001, 0.001])
    excess = np.abs(q-projected)
    for i, name in enumerate(("Linear", "Roll", "Bend1", "Bend2")):
        if excess[i] > tolerance[i] + 1e-12:
            unit, scale = ("mm", 1000.) if i == 0 else ("rad", 1.)
            raise RuntimeError(f"Measured start {name}={q[i]*scale:.6f} {unit} outside "
                               f"[{bounds[i,0]*scale:.6f}, {bounds[i,1]*scale:.6f}]; "
                               f"excess {excess[i]*scale:.6f} {unit} exceeds "
                               f"boundary tolerance {tolerance[i]*scale:.6f} {unit}")
    return projected


def _target_direction(state):
    vector = np.asarray([state.target_vx, state.target_vy, state.target_vz], dtype=float)
    if not np.isfinite(vector).all():
        raise ValueError("Target dir must be a finite world direction")
    scale = np.max(np.abs(vector))
    if scale == 0:
        return vector
    vector /= scale
    return vector / np.linalg.norm(vector)


def _plate_direction(base, direction):
    if direction is None or not np.any(direction):
        return None
    return base[:3, :3].T @ direction


class _ResidentPlanner:
    """Manage the cuRobo process, its channels and nonblocking planning requests."""

    def resident_home_path(self, start, goal):
        """Poll joint planning from the DDS tick without blocking on CUDA."""
        process, channel = self._cuda_process, self._cuda_connection
        if self.active or (self._worker and self._worker.is_alive()):
            raise RuntimeError("cuRobo planner busy")
        if process is None or not process.is_alive() or channel is None:
            raise RuntimeError("resident cuRobo Home worker unavailable")
        pending = False
        try:
            base = None
            if self._body_from_plate() is not None:
                base = base_world_transform_from_context(self._context(self._measured_state())).tolist()
            digest = self._digest()
            channel.send(dict(type="home", digest=digest, base=base,
                              start=start.tolist(), goal=goal.tolist()))
            pending = True
            while process.is_alive():
                if not channel.poll():
                    yield None
                    continue
                reply = channel.recv()
                if reply.get("type") == "stage":
                    continue
                pending = False
                if reply.get("type") != "home":
                    raise RuntimeError(reply.get("error", "invalid cuRobo Home response"))
                points = np.asarray(reply["positions"], dtype=float)
                if (points.ndim != 2 or points.shape[1] != 4 or not 2 <= len(points) <= 20000
                        or not np.isfinite(points).all()
                        or not np.allclose(points[0], start, atol=1e-4, rtol=0)
                        or not np.allclose(points[-1], goal, atol=1e-3, rtol=0)):
                    raise RuntimeError("invalid cuRobo Home path")
                if self._digest() != digest:
                    raise RuntimeError("cuRobo Home model or world changed during planning, request Home again")
                return points
            raise RuntimeError("cuRobo Home worker exited")
        except (EOFError, OSError) as exc:
            raise RuntimeError("cuRobo Home connection lost") from exc
        finally:
            if pending:
                self._terminate_curobo_process(expected=process)

    def see_segments(self, starts, goals, arm):
        channel = self._see_channel
        if not self.resident_available or channel is None or not self._see_lock.acquire(blocking=False):
            return None
        try:
            request_id = uuid.uuid4().hex
            channel.send(dict(id=request_id, arguments=dict(starts=starts, goals=goals, artifacts=arm.artifacts,
                              uncertainty=arm.uncertainty, margin=arm.margin_m, cover_claw_travel=arm.cover_claw_travel)))
            deadline = time.monotonic() + 10.
            while channel.poll(max(0., deadline-time.monotonic())):
                token, result = channel.recv()
                if token == request_id:
                    if isinstance(result, str):
                        raise RuntimeError(result)
                    certificates, edges, budget = result
                    if len(certificates) != len(goals) or any(
                        type(c.get('accepted')) is not bool or not np.isfinite(c['minimum_margin_m'])
                        or c['accepted'] != (c['minimum_margin_m'] > 0)
                        or not 1 <= c['checked_configurations'] <= 4096 for c in certificates
                    ):
                        raise RuntimeError("invalid SEE segment certificates")
                    return certificates, edges, budget
                if time.monotonic() >= deadline:
                    break
            raise RuntimeError("SEE collision worker timed out")
        finally:
            self._see_lock.release()

    @property
    def resident_available(self):
        return self._cuda_process is not None and self._cuda_process.is_alive()

    def _startup_snapshot(self):
        # UI reads must not wait for process termination on the control thread.
        if not self._cuda_process_lock.acquire(blocking=False):
            return None
        try:
            if self._startup is None:
                return None
            record = self._startup
            pipe = self._startup_channel
            if pipe is not None:
                try:
                    while pipe.poll():
                        stage, stamp, cache, reason = pipe.recv()
                        record['phases_s'][stage] = max(0., stamp-record['start'])
                        record.update(stage=stage, cache=cache, reason=reason)
                except (EOFError, OSError):
                    pipe.close()
                    self._startup_channel = None
            stage = record['stage']
            if (stage not in ('failed', 'stopped') and self._startup_process is not None
                    and not self._startup_process.is_alive()):
                stage = 'stopped' if stage == 'ready' else 'failed'
                record.update(stage=stage, reason='cuRobo worker exited')
                record['phases_s'][stage] = time.monotonic()-record['start']
            elapsed = (record['phases_s'][stage] if stage in ('ready', 'failed', 'stopped')
                       else time.monotonic()-record['start'])
            return dict(stage=stage, elapsed_s=elapsed, phases_s=dict(record['phases_s']),
                        cache=record['cache'], reason=record['reason'])
        finally:
            self._cuda_process_lock.release()

    def start_resident_planner(self):
        try:
            if self.world_path is None:
                reason = "Configure curobo_world in Pilot"
            elif os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
                reason = "CUDA disabled by Pilot device selection"
            elif importlib.util.find_spec("curobo") is None:
                reason = "cuRobo missing from Pilot image"
            else:
                self._ensure_curobo_process(startup_digest=self._digest())
                return
        except (OSError, RuntimeError) as exc:
            reason = str(exc)[:240]
        with self._cuda_process_lock:
            if self._startup_process is None:
                self._startup = dict(stage="failed", start=time.monotonic(),
                                     phases_s={"failed": 0.}, cache=None, reason=reason)
        print(f"[pilot] cuRobo startup unavailable: {reason}", flush=True)

    def _ensure_curobo_process(self, *, startup_digest=None):
        with self._cuda_process_lock:
            process, channel = self._cuda_process, self._cuda_connection
            if self._cuda_terminating:
                if process is not None and process.is_alive():
                    raise RuntimeError(
                        "CUDA worker has not exited after cancellation; restart Pilot before planning"
                    )
                self._close_curobo_process_locked()
                process, channel = None, None
            if process is not None and process.is_alive() and channel is not None:
                return process, channel
            self._close_curobo_process_locked()
            parent, child = multiprocessing.get_context("spawn").Pipe(duplex=True)
            see_parent, see_child = multiprocessing.get_context("spawn").Pipe(duplex=True)
            startup_read = startup_write = None
            if startup_digest is not None:
                startup_read, startup_write = multiprocessing.get_context("spawn").Pipe(duplex=False)
            started = time.monotonic()
            process = multiprocessing.get_context("spawn").Process(
                target=_curobo_worker_process,
                args=(child, str(self.model_dir), str(self.world_path), startup_digest, see_child,
                      self._body_from_plate(), startup_write),
                name="elesim-curobo-cuda",
                daemon=True,
            )
            try:
                process.start()
            except Exception:
                parent.close()
                child.close()
                see_parent.close()
                see_child.close()
                if startup_read is not None:
                    startup_read.close()
                    startup_write.close()
                raise
            if startup_read is not None:
                startup_write.close()
                self._startup_channel = startup_read
                self._startup = dict(stage="starting", start=started, phases_s={}, cache=None, reason="")
            child.close()
            see_child.close()
            self._see_channel = see_parent
            self._startup_process = process if startup_digest is not None else None
            self._cuda_process, self._cuda_connection = process, parent
            self._cuda_terminating = False
            return process, parent

    def _close_curobo_process_locked(self):
        if self._startup_channel is not None:
            self._startup_channel.close()
            self._startup_channel = None
        self._startup_process = None
        self._startup = None
        if self._see_channel is not None:
            self._see_channel.close()
            self._see_channel = None
        channel, process = self._cuda_connection, self._cuda_process
        self._cuda_connection = self._cuda_process = None
        self._cuda_terminating = False
        if channel is not None:
            try:
                channel.close()
            except OSError:
                pass
        if process is not None:
            try:
                process.close()
            except (OSError, ValueError):
                pass

    def _refresh_cuda_process_state(self):
        with self._cuda_process_lock:
            if (self._cuda_terminating and self._cuda_process is not None
                    and not self._cuda_process.is_alive()):
                self._close_curobo_process_locked()

    def _terminate_curobo_process(self, *, expected=None):
        with self._cuda_process_lock:
            process = self._cuda_process
            channel = self._cuda_connection
            if process is None or (expected is not None and process is not expected):
                return
            if channel is not None:
                try:
                    channel.close()
                except OSError:
                    pass
            if process.is_alive():
                process.terminate()
                process.join(timeout=0.5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=0.5)
            if process.is_alive():
                self._cuda_connection = None
                self._cuda_terminating = True
            else:
                self._close_curobo_process_locked()


class ArmTrajectory(_ResidentPlanner):
    def __init__(self, connection, service, state, *, model_dir, world_path,
                 clock=time.monotonic, planner_factory=None, store_dir=None):
        self.store = TrajectoryStore(store_dir) if store_dir else None
        self._completion_id = ""
        self._returning = False
        self._target_dir = self._direction_error_deg = None
        self.connection, self.service, self.state = connection, service, state
        self.model_dir = Path(model_dir).resolve()
        self.world_path = Path(world_path).resolve() if world_path else None
        self.clock, self.planner_factory = clock, planner_factory
        self._planner = None
        self._planner_digest = None
        self._worker = None
        self._cuda_process = None
        self._cuda_connection = None
        self._see_channel = None
        self._see_lock = threading.Lock()
        self._startup_process = None
        self._startup_channel = None
        self._startup = None
        self._cuda_terminating = False
        self._cuda_process_lock = threading.Lock()
        self._generation = 0
        self._result = None
        self._lock = threading.Lock()
        self._cancel_requested = threading.Event()
        self._phase, self._reason = "idle", ""
        self._request_id = ""
        self._failure_origin = None
        self._plan_id, self._plan = "", None
        self._index = 0
        self._route = None
        self._last = None
        self._stage = "idle"
        self._started_at = None
        self._finished_at = None
        self._execution_started_at = None
        self._wait_started_at = None
        self._settle_stable_samples = 0
        self._tracking = None
        self._plan_validator = None
        self._plan_kind = 'curobo'
        self._hug_diameter_mm = None
        self._completed_sim_hug_id = ""
        self._robot_hug = None
        self._path: _RobotPath | None = None

    @property
    def _manual_hug_plan(self):
        return self._plan_kind in ("robot-hug", "wrap-demo-sim")

    def plan_robot_hug(self, root, target, diameter, *, demo=False, validate_scene=None):
        from .robot_hug import RobotHug

        if (self.active or self._phase == "ready" or self._busy()
                or (self._worker and self._worker.is_alive()) or self.state.controls_locked):
            raise RuntimeError("Stop other workflows and unlock manual controls before Robot Hug")
        if self.world_path is None:
            raise RuntimeError("Robot Hug requires a configured world")
        simulation = validate_scene is not None
        kind = "wrap-demo-sim" if simulation else "robot-hug"
        if simulation and not demo:
            raise ValueError("Sim wrap requires the fixed demo preset")
        route = self.route(plan_kind=kind)
        host = self._feedback(plan_kind=kind)
        hug = RobotHug(self, root, host, target, diameter, demo=demo, simulation=simulation)
        start = q_values(host.q)
        digest = self._digest()
        self.connection.clear_pending_motion()
        self._generation += 1
        generation = self._generation
        self._robot_hug = hug
        self._plan_kind, self._plan_validator = kind, validate_scene
        self._route, self._digest_at_plan = route, digest
        self._target, self._base, self._start = hug.target.tolist(), hug.base, start
        self._plan, self._plan_id, self._completion_id = None, "", ""
        self._target_dir = self._direction_error_deg = self._planned_xyz = None
        self._returning, self._index, self._tracking = False, 0, None
        self._started_at, self._finished_at, self._execution_started_at = self.clock(), None, None
        self._phase, self._reason, self._hug_diameter_mm = "planning", "", diameter
        self._request_id = current_request_id.get()
        self._stage = "Checking Robot Hug clearance (no movement)"

        def worker():
            try:
                result = hug.prepare(
                    start, lambda: generation != self._generation,
                    lambda path, *, start, max_step: self._check_hug_path(
                        hug, path, digest, generation, start=start, max_step=max_step))
            except Exception as exc:
                result = str(exc) or type(exc).__name__
            with self._lock:
                if generation == self._generation:
                    self._result = generation, result

        self._worker = threading.Thread(target=worker, name="robot-hug-plan", daemon=True)
        self._worker.start()
        return {"phase": "planning", "diameter_mm": diameter}

    def _check_hug_path(self, hug, path, digest, generation, *, start, max_step):
        """Run on the preparation thread. Never leave an unread reply after cancel."""
        if self.planner_factory is not None:
            planner = self.planner_factory(self.model_dir, world={}, body_from_plate=hug.body)
            planner.set_base(hug.base)
            if not np.allclose(planner.bounds, hug.bounds, atol=1e-9, rtol=0):
                raise RuntimeError("Robot Hug model bounds mismatch")
            planner.validate_hug_path(path.copy(), start=start, max_step=max_step)
            return

        process, channel = self._ensure_curobo_process()
        pending = True
        try:
            channel.send(dict(type="validate_hug", digest=digest, base=hug.base,
                              expected_bounds=hug.bounds, positions=path, start=start, max_step=max_step))
            deadline = time.monotonic() + 90.
            while generation == self._generation:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Robot Hug cuRobo validation timed out")
                if channel.poll(.1):
                    reply = channel.recv()
                    if reply.get("type") == "stage":
                        self._progress(str(reply["stage"]), generation)
                        continue
                    if reply.get("type") == "result" and reply.get("ok") is False:
                        pending = False
                        raise RuntimeError(reply.get("error") or "cuRobo rejected Robot Hug")
                    if reply.get("type") != "validate_hug" or reply.get("ok") is not True:
                        raise RuntimeError("invalid cuRobo Hug response")
                    pending = False
                    return
                if not process.is_alive():
                    raise RuntimeError("cuRobo Hug worker exited")
            raise RuntimeError("Robot Hug cancelled")
        finally:
            if pending:
                self._terminate_curobo_process(expected=process)

    def start_sim_hug(self, solve, dt, target, base, validator, diameter):
        """Run the bounded geometry solver off the receive loop. No worker may send motion."""
        if self.active or self._busy() or (self._worker and self._worker.is_alive()):
            raise RuntimeError('Stop other workflows before preparing hug')
        kind = 'reconstructed-hug'
        route = self.route(plan_kind=kind)
        self._feedback(plan_kind=kind, torque=True)
        digest = self._hug_digest()
        self.connection.clear_pending_motion()
        self._generation += 1
        generation = self._generation
        self._plan_kind, self._plan_validator = kind, validator
        self._route, self._digest_at_plan = route, digest
        self._target, self._base = list(target), np.array(base, copy=True)
        self._plan, self._plan_id, self._completion_id = None, uuid.uuid4().hex, ""
        self._target_dir = self._direction_error_deg = self._planned_xyz = None
        self._returning, self._index, self._tracking = False, 0, None
        self._started_at, self._finished_at, self._execution_started_at = self.clock(), None, None
        self._phase, self._reason, self._hug_diameter_mm = "planning", "", diameter
        self._request_id = current_request_id.get()
        self._stage = "Checking Sim D100 capture"

        def worker():
            try:
                result = solve(), dt
            except Exception as exc:
                result = str(exc) or type(exc).__name__
            with self._lock:
                if generation == self._generation:
                    self._result = generation, result

        self._worker = threading.Thread(target=worker, name="sim-hug-plan", daemon=True)
        self._worker.start()
        return dict(phase=self._phase, plan_id=self._plan_id, diameter_mm=diameter)

    def _admit_sim_hug(self, positions, dt):
        # A pending click is bound to the original frame, target and lease.
        # Check them before prepare_hug_trajectory sets the operator target.
        if self.route() != self._route or self._hug_digest() != self._digest_at_plan:
            raise RuntimeError("Sim route or model changed during Hug preparation")
        current = [self.state.target_x, self.state.target_y, self.state.target_z]
        if not np.allclose(current, self._target, atol=1e-7, rtol=0):
            raise RuntimeError("Target XYZ changed during Hug preparation")
        host = self._feedback(torque=True)
        require_stable_arm_base(self._base, base_world_transform_from_context(self._context(host)))
        self._worker = None
        self._phase = "idle"
        self.prepare_hug_trajectory(positions, dt, self._target, self._plan_validator,
                                    diameter_mm=self._hug_diameter_mm, plan_id=self._plan_id)
        self.execute_arm_trajectory(self._plan_id)

    def prepare_hug_trajectory(self, positions, dt, target, validator, *, diameter_mm=None, plan_id=None):
        """Admit a reconstructed-target path to the existing measured executor."""
        if self.active or self._busy() or (self._worker and self._worker.is_alive()):
            raise RuntimeError('Stop other workflows before preparing hug')
        descriptor = next((d for d in self.connection.endpoints
                           if d.get('endpoint_id') == self.connection.active_target), {})
        if descriptor.get('role') != 'sim':
            raise RuntimeError('Reconstructed hug is simulation-only')
        route = self.route(plan_kind='reconstructed-hug')
        host = self._feedback(plan_kind='reconstructed-hug')
        positions = np.asarray(positions, float)
        mapping = self.connection.mapping
        bounds = np.array([linear_effective_q_bounds(mapping),
            [mapping.roll_q_min_rad, mapping.roll_q_max_rad],
            [mapping.seg1_q_min_rad, mapping.seg1_q_max_rad],
            [mapping.seg2_q_min_rad, mapping.seg2_q_max_rad]])
        from .reconstruction.hug import UPPER_179_COMMANDS, UPPER_179_SAMPLES
        valid_shape = positions.shape == (2001, 4) or (
            positions.shape == (UPPER_179_SAMPLES, 4) and diameter_mm == 100
            and hashlib.sha256(positions.astype('<f8').tobytes()).hexdigest() == UPPER_179_COMMANDS)
        if (not valid_shape or dt != .01 or not np.isfinite(positions).all()
                or np.any(positions < bounds[:, 0]-1e-8) or np.any(positions > bounds[:, 1]+1e-8)):
            raise ValueError('Hug path does not match configured limits / qualified replay contract')
        if np.any(np.abs(q_values(host.q)-positions[0]) > [.001, .015, .015, .015]):
            raise RuntimeError('Return to Home before preparing the hug; no scripted connector is added')
        validator()
        self._route, self._digest_at_plan = route, self._hug_digest()
        self._base = base_world_transform_from_context(self._context(host))
        self._target_dir = self._direction_error_deg = None
        self._target, self._start = list(target), q_values(host.q).copy()
        self.state.set_target(*map(float, target))
        self._plan = positions.copy(), dt
        self._completion_id, self._returning = "", False
        self._plan_validator, self._plan_kind = validator, 'reconstructed-hug'
        self._hug_diameter_mm = diameter_mm
        self._tracking = None
        self._index = 0
        self._started_at = self._finished_at = None
        self._phase, self._plan_id = 'ready', plan_id or uuid.uuid4().hex
        self._stage = 'Reconstructed hug ready; grasp outcome unverified'
        self._prepared_at = self.clock()
        self._planned_xyz = list(target)
        self._current_xyz = None
        self._reason = ''
        return self.status()

    def _progress(self, stage, generation):
        with self._lock:
            if generation != self._generation:
                return
            self._stage = stage
        print(f"[curobo-plan] stage={stage}", flush=True)

    @property
    def active(self):
        return self._phase in {"planning", "executing", "settling"}

    def _record_failure(self, stage, reason):
        self._phase, self._stage, self._reason = "failed", stage, str(reason)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._failure_origin = (dict(request_id=self._request_id, failed_utc=stamp)
                                if self._request_id else None)
        print(f"[curobo] {stamp} request={self._request_id!r} {stage}: {self._reason}", flush=True)

    def _sim_hold(self):
        """Only the same Sim's final evaluated sample can attest to the hold."""
        if (self._phase != "completed" or self._plan_kind != "reconstructed-hug"
                or not self._completed_sim_hug_id):
            return None
        try:
            if self.route() != self._route:
                return None
        except RuntimeError:
            return None
        packet = self.connection.trajectory_telemetry
        playback, evidence = packet.get("timed_arm"), packet.get("manipulation_evaluation")
        if (not isinstance(playback, dict) or not isinstance(evidence, dict)
                or playback.get("state") != "completed"
                or playback.get("id") != self._completed_sim_hug_id
                or evidence.get("id") != self._completed_sim_hug_id
                or playback.get("tick") != self._index or evidence.get("tick") != self._index):
            return None
        seconds = evidence.get("hold_s")
        if (type(seconds) not in (int, float) or not np.isfinite(seconds) or seconds < 0
                or type(evidence.get("success")) is not bool):
            return None
        return dict(success=evidence["success"] and seconds >= 5., hold_s=seconds)

    def status(self):
        plan = self._plan
        blocked = ""
        try:
            # Plan always asks for a new cuRobo path, even after a Sim Hug.
            self.route(plan_kind="curobo")
            self._feedback(plan_kind="curobo")
        except RuntimeError as exc:
            blocked = str(exc)
        if self.world_path is None:
            blocked = "Configure curobo_world on the Pilot host."
        elif not blocked and not self.active:
            self._refresh_cuda_process_state()
            if self._cuda_terminating:
                blocked = "CUDA worker has not exited after cancellation; restart Pilot before planning."
            elif self._worker is not None and self._worker.is_alive():
                blocked = "Previous CUDA task is still stopping; wait before planning again."
            elif self._busy():
                blocked = "Another arm workflow is active. Stop it before planning."
        try:
            # Reporting the measured end-effector pose is a read-only FK
            # operation. It needs fresh joint feedback and, for a mounted
            # arm, the measured base pose, but it must not inherit planning
            # interlocks such as open claws or a stationary GO2.
            host = self._measured_state()
            context = self._context(host)
            current = _ReachModel(context=context, limit=context["limit"]).grasp_position(q_values(host.q))
            self._current_xyz = current.tolist()
        except (KeyError, TypeError, ValueError, RuntimeError, AttributeError):
            self._current_xyz = None
        sim_selected = any(d.get('role') == 'sim' and d.get('endpoint_id') == self.connection.active_target
                           for d in self.connection.endpoints)
        robot_selected = any(d.get('role') == 'robot' and d.get('endpoint_id') == self.connection.active_target
                             for d in self.connection.endpoints)
        hold = self._sim_hold()
        return dict(available=self.world_path is not None, phase=self._phase,
                    **({"sim_hold": hold} if hold is not None else {}),
                    **({"failure_origin": dict(self._failure_origin)}
                       if self._phase == "failed" and self._failure_origin else {}),
                    planner_startup=self._startup_snapshot(),
                    can_hug=(sim_selected or (robot_selected and not blocked)) and not self.active and self._phase != 'ready',
                    robot_hug_target=robot_selected, hug_demo_available=True,
                    hug_demo=self._manual_hug_plan and self._robot_hug.demo,
                    robot_hug_plan=self._plan_kind == 'robot-hug',
                    hug_demo_sim=self._plan_kind == 'wrap-demo-sim',
                    hug_diameter_mm=self._hug_diameter_mm,
                    stage=self._stage,
                    saved_paths=self.store.catalog() if self.store else [],
                    storage_error=self.store.error if self.store else "",
                    completion_id=self._completion_id if self._phase == "completed" and self.store else "",
                    returning_to_start=self._returning,
                    elapsed_s=(0.0 if self._started_at is None else max(0.0,
                        (self.clock() if self._finished_at is None else self._finished_at)-self._started_at)),
                    blocked_reason=blocked,
                    can_plan=not sim_selected and not blocked and not self.active and not self._busy() and
                        not (self._worker is not None and self._worker.is_alive()),
                    reason=self._reason, plan_id=self._plan_id, waypoint=self._index,
                    waypoints=0 if plan is None else len(plan[0]),
                    duration_s=0.0 if plan is None else (len(plan[0])-1)*plan[1],
                    preview=self.preview(),
                    tracking=self._tracking,
                    execution_elapsed_s=(0. if self._execution_started_at is None else
                        max(0., self.clock()-self._execution_started_at)) if self.active else 0.,
                    target_xyz=getattr(self, "_target", None),
                    direction_error_deg=self._direction_error_deg if self._plan is not None else None,
                    planned_xyz=getattr(self, "_planned_xyz", None),
                    current_xyz=self._current_xyz,
                    goal_q=None if plan is None else plan[0][-1].tolist(),
                    world="Robot Hug: self, floor and Go2 body. Clear the workspace." if self._plan_kind == 'robot-hug' else
                    "Sim C-hug. Playback and contact evaluation are separate." if self._plan_kind == 'reconstructed-hug' else "unconfigured" if self.world_path is None else (
                        "Go2 body + floor + 20 mm target + self collision"
                        + ("" if getattr(self, "_empty_world", False) else " + static file")
                        if getattr(self.service, "_go2_arm_mount", None) is not None else
                        "20 mm target + self collision; no other world obstacles"
                        if getattr(self, "_empty_world", False)
                        else "static file + 20 mm target; no live Genesis sync"))

    def preview(self):
        if (self._phase != "ready" or not self._plan_id or self._plan is None
                or self.clock()-self._prepared_at > 120):
            return None
        positions, dt = self._plan
        # Only a bounded visual sample is published to the UI.
        indices = np.unique(np.linspace(0, len(positions)-1, min(96, len(positions))).astype(int))
        return {"plan_id": self._plan_id,
                "times_s": (indices*dt).tolist(),
                "positions": positions[indices].tolist(), "base": self._base.tolist()}

    def route(self, *, plan_kind=None):
        c = self.connection
        if not c.active_target:
            raise RuntimeError("Robot is not connected. Start Robot and select its endpoint.")
        d = next((v for v in c.endpoints if v.get("endpoint_id") == c.active_target), {})
        expected_role = 'sim' if (plan_kind or self._plan_kind) in ('reconstructed-hug', 'wrap-demo-sim') else 'robot'
        if d.get("role") != expected_role or not d.get("instance_id") or not c.lease_id:
            raise RuntimeError(f"trajectory requires an exact live {expected_role.title()} boot and motion lease")
        return c.active_target, d["instance_id"], c.lease_id

    def _measured_state(self):
        s = self.connection.state_sink.get_state()
        received = self.connection.telemetry_received_at
        if s.connected and (received is None or self.clock()-received > 0.35):
            raise StaleArmMeasurement("fresh measured joint telemetry required (<=350 ms)")
        if not s.connected or s.q is None or not np.isfinite(q_values(s.q)).all():
            raise RuntimeError("fresh measured joint telemetry required (<=350 ms)")
        return s

    def _feedback(self, *, torque=False, plan_kind=None):
        """Return fresh measured state only when arm-only planning is valid."""
        s = self._measured_state()
        if s.safety_fault or not s.reply_ok:
            raise RuntimeError(s.safety_fault or s.reply_reason or "Robot rejected a command")
        raw = self.connection.trajectory_telemetry
        kind = plan_kind or self._plan_kind
        if kind == "robot-hug":
            from .robot_hug import require_measurements
            require_measurements(s, raw)
            if self.state.controls_locked or self.service.sim_reset_in_progress:
                raise RuntimeError("Manual arm controls locked")
        if kind in ('reconstructed-hug', 'wrap-demo-sim') and raw.get('q_source') != 'simulated':
            raise RuntimeError('Hug requires simulated joint feedback')
        if kind not in ('reconstructed-hug', 'wrap-demo-sim') and raw.get("imu_model") != {"id": "identity", "version": 1}:
            raise RuntimeError("trajectory requires Robot identity/v1 correction model")
        if raw.get("hardware_read_failures", 0) or raw.get("read_error"):
            raise RuntimeError("Robot hardware read failure")
        if torque and not s.torque_enabled:
            raise RuntimeError("Torque must already be ON; executor never enables it")
        without_claw = any(
            d.get("role") == "robot" and d.get("endpoint_id") == self.connection.active_target
            and CAPABILITY_ARM_WITHOUT_CLAW in d.get("capabilities", ())
            for d in getattr(self.connection, "endpoints", ())
        )
        if s.claw_closed is not False and not (without_claw and s.claw_closed is None):
            raise RuntimeError("planning model requires measured open claws")
        if max(abs(float(v)) for v in s.go2_vel) > 1e-4:
            raise RuntimeError("GO2 must be stationary for arm-only planning")
        if raw.get("go2_pose_source", "measured") != "measured":
            raise RuntimeError("GO2 pose unavailable for planning: " + str(raw["go2_pose_source"]))
        if getattr(self.service, "_go2_arm_mount", None) is not None:
            base_pos = getattr(s, "go2_base_pos", None)
            base_rpy = getattr(s, "go2_base_rpy", None)
            if base_pos is None or base_rpy is None:
                raise RuntimeError(
                    "measured GO2 body position and orientation are required for arm planning"
                )
            leg_q = getattr(s, "go2_leg_q", None)
            if leg_q is None or len(leg_q) != 12:
                raise RuntimeError("measured 12-joint GO2 state is required for arm planning")
        # Only a matching, locally guarded Sim replay supplies a physics-rate
        # window. Planning, initial dispatch and Robot still use instantaneous speeds.
        report = raw.get("timed_arm")
        rms = None
        if (kind == "reconstructed-hug" and self._phase == "executing"
                and self._timed_hug_sent and isinstance(report, dict)
                and report.get("id") == self._plan_id and report.get("state") == "executing"):
            rms = report.get("stand_rms_50ms")
        for axis, (key, label, limit, unit) in enumerate((
            ("go2_base_lin_vel_body", "linear", _GO2_STATIONARY_LINEAR_SPEED_MPS, "m/s"),
            ("go2_base_ang_vel", "angular", _GO2_STATIONARY_ANGULAR_SPEED_RADPS, "rad/s"),
        )):
            values = getattr(s, key, None)
            if values is not None or rms is not None:
                speed = float(np.linalg.norm(values)) if rms is None else float(rms[axis])
                if speed > limit:
                    raise RuntimeError(
                        f"measured GO2 base {label} speed {speed:.4f} {unit} "
                        f"exceeds stationary limit {limit:.4f} {unit}"
                    )
        return s

    def _hug_digest(self):
        # Timed Sim policies bind to the arm model without requiring a cuRobo world.
        if self.world_path is not None:
            return self._digest()
        return (hashlib.sha256((self.model_dir / "arm.urdf").read_bytes()).hexdigest(),)

    def _digest(self):
        if self.world_path is None:
            raise RuntimeError("configure an explicit curobo_world file on the Pilot host")
        return tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            self.model_dir/"metadata.json", self.model_dir/"arm.urdf",
            self.model_dir/"robot.yml", self.world_path))

    def _body_from_plate(self):
        mount = getattr(self.service, "_go2_arm_mount", None)
        return None if mount is None else mount.arm_base_world_transform((0.,)*3, (0.,)*3)

    def _context(self, host):
        return self.service._ik_context_for_host(host)

    def _busy(self):
        return (self.service._visual_busy() or self.service._pick_busy()
                or self.service._gaze_busy() or self.service.pick_e2e_running()
                or self.service.wrap_grasp_running() or bool(self.state.ik_running)
                or bool(self.service.sim_reset_in_progress))

    def plan_arm_to_target(self):
        return self._prepare_plan()

    def _prepare_plan(self, load_saved=None):
        stage = "saved path preflight" if load_saved is not None else "preflight"
        if not self.active:
            self._request_id = current_request_id.get()
            self._started_at, self._finished_at, self._stage = self.clock(), None, stage
        try:
            saved = load_saved() if load_saved is not None else None
            return self._plan_arm_to_target(saved)
        except Exception as exc:
            if not self.active:
                self._record_failure(f"{stage} failed", exc)
                self._plan, self._plan_id = None, ""
                self._finished_at = self.clock()
            raise

    def _mapping_record(self):
        return json.loads(json.dumps(asdict(self.connection.mapping), allow_nan=False))

    def save_arm_trajectory(self, name, completion_id):
        if (not self.store or self._phase != "completed" or not self._completion_id
                or completion_id != self._completion_id or self._plan_kind != "curobo"
                or self._returning or self.route() != self._route):
            raise RuntimeError("no matching completed Robot path")
        positions, dt = self._plan
        local = self._base[:3, :3].T @ (self._target-self._base[:3, 3])
        return self.store.save(name, dict(positions=positions.tolist(), dt_s=dt,
            target_local_xyz=local.tolist(), digests=list(self._digest_at_plan),
            mapping=self._mapping_record()))

    def load_arm_trajectory(self, identifier):
        if self.active or not self.store:
            raise RuntimeError("trajectory active or storage unavailable")
        self._phase, self._plan_id, self._plan = "idle", "", None
        self._plan_kind, self._hug_diameter_mm = "curobo", None
        return self._prepare_plan(lambda: self.store.load(identifier))

    def _plan_arm_to_target(self, saved=None):
        if self.active or (self._worker is not None and self._worker.is_alive()) or self._busy():
            raise RuntimeError("another arm workflow is active or still stopping")
        self._plan_validator, self._plan_kind = None, 'curobo'
        self._hug_diameter_mm = None
        host = self._feedback()
        route, digest = self.route(), self._digest()
        context = self._context(host)
        body_from_plate = self._body_from_plate()
        base = base_world_transform_from_context(context)
        target = np.array([self.state.target_x, self.state.target_y, self.state.target_z], dtype=float)
        if saved is not None:
            if tuple(saved["digests"]) != digest or saved["mapping"] != self._mapping_record():
                raise RuntimeError("saved model, world or motor mapping differs from current configuration")
            target = base[:3, :3] @ saved["target_local_xyz"] + base[:3, 3]
        if not np.isfinite(target).all():
            raise ValueError("Target XYZ must be finite world coordinates in metres")
        direction = _target_direction(self.state) if saved is None else None
        measured = q_values(host.q)
        limit = context["limit"]
        expected_bounds = [linear_effective_q_bounds(self.connection.mapping),
                           (limit.roll_min_rad(), limit.roll_max_rad()),
                           (-limit.bend_lim_rad(), limit.bend_lim_rad()),
                           (-limit.bend_lim_rad(), limit.bend_lim_rad())]
        start = measured_planning_start(measured, expected_bounds)
        self._completion_id, self._returning = "", False
        if saved is not None:
            self.state.set_target(*target)
        self._target_dir, self._direction_error_deg = direction, None
        self._target, self._start, self._base = target.tolist(), measured.copy(), base
        model = _ReachModel(context=context, limit=context["limit"])
        self._current_xyz = model.grasp_position(start).tolist()
        self._route, self._digest_at_plan = route, digest
        self._generation += 1
        generation = self._generation
        self._phase, self._reason, self._plan, self._plan_id = "planning", "", None, ""
        self._planned_xyz = None
        self._index = 0
        self._tracking = None
        self._execution_started_at = None
        self.connection.clear_pending_motion()

        def checked_replay(replay):
            path = replay["positions"]
            goal = np.asarray(saved["positions"][-1])
            for q, point in zip((start, path[-1], goal), replay["fk"], strict=True):
                xyz = base[:3, :3] @ point + base[:3, 3]
                if not np.isfinite(xyz).all() or np.linalg.norm(xyz-model.grasp_position(q)) > 1e-4:
                    raise RuntimeError("cuRobo/Pilot FK calibration mismatch")
            if np.linalg.norm(model.error_vec(goal, target)) > .001:
                raise RuntimeError("saved target differs from Pilot FK")
            return path, replay["dt"], model.grasp_position(path[-1]).tolist(), replay["returning"]

        def thread_plan():
            try:
                if self._planner is None or self._planner_digest != digest:
                    self._progress("Loading CUDA and collision model (first run may take 2-3 minutes)", generation)
                    from elesim_pilot.robot.arm.curobo import CuRoboPlanner
                    world = _planning_world(self.world_path, digest)
                    self._empty_world = not bool(world)
                    factory = self.planner_factory or CuRoboPlanner
                    self._planner = factory(self.model_dir, world=world, body_from_plate=body_from_plate)
                    self._planner_digest = digest
                planner = self._planner
                if body_from_plate is not None:
                    planner.set_base(base)
                expected_linear = linear_effective_q_bounds(self.connection.mapping)
                limit = context["limit"]
                expected_bounds = [expected_linear, (limit.roll_min_rad(), limit.roll_max_rad()),
                                   (-limit.bend_lim_rad(), limit.bend_lim_rad()),
                                   (-limit.bend_lim_rad(), limit.bend_lim_rad())]
                if not np.allclose(planner.bounds, expected_bounds, atol=1e-9, rtol=0):
                    raise RuntimeError("planning model differs from configured joint bounds")
                local = base[:3, :3].T @ (target-base[:3, 3])
                if saved is not None:
                    return checked_replay(validate_replay(planner, saved, start, local))
                self._progress("Solving position IK", generation)
                goal, path, goal_local = planner.plan_to_target(
                    start, local, direction=_plate_direction(base, direction),
                    progress=lambda stage: self._progress(stage, generation))
                goal, goal_local = np.asarray(goal, dtype=float), np.asarray(goal_local, dtype=float)
                if (goal_local.shape != (3,) or not np.isfinite(goal_local).all()
                        or np.linalg.norm(goal_local-local) > 1e-6):
                    raise RuntimeError("cuRobo goal differs from the target object centre")
                goal_world = base[:3, :3] @ goal_local + base[:3, 3]
                if np.linalg.norm(model.error_vec(goal, target)) > 0.001:
                    raise RuntimeError("cuRobo/Pilot grasp goal FK mismatch")
                self._progress("Validating path and grasp FK", generation)
                positions, dt = np.asarray(path.positions, dtype=float), float(path.dt_s)
                if (positions.ndim != 2 or positions.shape[1] != 4 or not 2 <= len(positions) <= 4000
                        or not np.isfinite(positions).all() or not np.isfinite(dt) or not 0.03 <= dt <= 0.1
                        or (len(positions)-1)*dt > 120):
                    raise RuntimeError("invalid or oversized timed trajectory")
                # Re-sample to <=25 ms so full Robot speed caps do not produce
                # one-step jumps larger than the measured-following window.
                subdivisions = max(1, int(np.ceil(dt / 0.025)))
                if subdivisions > 1:
                    dense = [positions[0]]
                    for left, right in zip(positions[:-1], positions[1:]):
                        dense.extend(left + (right-left) * (step/subdivisions)
                                     for step in range(1, subdivisions+1))
                    positions = np.asarray(dense, dtype=float)
                    dt /= subdivisions
                if len(positions) > 5000:
                    raise RuntimeError("resampled trajectory exceeds 5000 waypoints")
                # Recheck collision and limits at every interpolated sample.
                planner.validate_path(positions, target_sphere_center=local)
                # Repeat endpoint parity before making a live execution available.
                if not np.allclose(positions[0], start, atol=1e-4, rtol=0):
                    raise RuntimeError("trajectory start differs from measured start")
                for q in (start, positions[-1]):
                    gpu_world = base[:3, :3] @ np.asarray(planner.forward(q)["position"])+base[:3, 3]
                    if np.linalg.norm(gpu_world-model.grasp_position(q)) > 1e-4:
                        raise RuntimeError("cuRobo/Pilot FK calibration mismatch")
                if np.linalg.norm(model.error_vec(positions[-1], target)) > 0.001:
                    raise RuntimeError("trajectory endpoint does not place the target between the claws")
                result = (positions, dt, goal_world.tolist())
            except Exception as exc:
                result = str(exc)
            return result

        def process_plan():
            process, channel = self._ensure_curobo_process()
            channel.send({
                "type": "plan", "digest": digest, "saved": saved,
                "expected_bounds": expected_bounds,
                "start": start.tolist(), "target": target.tolist(),
                "base": base.tolist(), "target_dir": None if direction is None else direction.tolist(),
            })
            stage = ("Loading CUDA and collision model" if process is self._startup_process
                     else "Starting CUDA worker")
            stage_started = time.monotonic()
            while generation == self._generation:
                if channel.poll(0.2):
                    message = channel.recv()
                    if message.get("type") == "stage":
                        stage = str(message["stage"])
                        stage_started = time.monotonic()
                        self._progress(stage, generation)
                        continue
                    if message.get("type") != "result":
                        raise RuntimeError("invalid response from isolated cuRobo worker")
                    if not message.get("ok"):
                        return str(message.get("error", "cuRobo planning failed"))
                    if saved is not None:
                        self._empty_world = bool(message["empty_world"])
                        return checked_replay(message["replay"])
                    positions = np.asarray(message["positions"], dtype=float)
                    dt = float(message["dt"])
                    goal = np.asarray(message["goal"], dtype=float)
                    goal_local = np.asarray(message.get("goal_xyz"), dtype=float)
                    if (goal_local.shape != (3,) or not np.isfinite(goal_local).all()
                            or np.linalg.norm(base[:3, :3] @ goal_local + base[:3, 3] - target) > 1e-6):
                        raise RuntimeError("cuRobo worker omitted its grasp goal")
                    goal_world = base[:3, :3] @ goal_local + base[:3, 3]
                    if np.linalg.norm(model.error_vec(goal, target)) > 0.001:
                        raise RuntimeError("cuRobo/Pilot grasp goal FK mismatch")
                    gpu_fk = message.get("fk")
                    if not isinstance(gpu_fk, list) or len(gpu_fk) != 2:
                        raise RuntimeError("cuRobo worker omitted FK parity checks")
                    for q, fk_position in zip((start, positions[-1]), gpu_fk):
                        gpu_world = base[:3, :3] @ np.asarray(fk_position, dtype=float)+base[:3, 3]
                        if np.linalg.norm(gpu_world-model.grasp_position(q)) > 1e-4:
                            raise RuntimeError("cuRobo/Pilot FK calibration mismatch")
                    if np.linalg.norm(model.error_vec(positions[-1], target)) > 0.001:
                        raise RuntimeError("trajectory endpoint does not place the target between the claws")
                    self._empty_world = bool(message.get("empty_world"))
                    return positions, dt, goal_world.tolist()

                if not process.is_alive():
                    raise RuntimeError(
                        f"cuRobo worker exited during {stage} (exit code {process.exitcode})"
                    )
                timeout = _CUROBO_STAGE_TIMEOUTS_S.get(stage, 180.0)
                elapsed = time.monotonic()-stage_started
                if elapsed > timeout:
                    self._terminate_curobo_process(expected=process)
                    return (f"cuRobo timed out during {stage} after {timeout:.0f} s; "
                            "the CUDA worker was terminated. Plan again to start a fresh worker.")
            return "cuRobo plan cancelled"

        def worker():
            angle = None
            try:
                result = thread_plan() if self.planner_factory is not None else process_plan()
                if not isinstance(result, str) and direction is not None and np.any(direction):
                    approach = model.grasp_direction(result[0][-1])
                    angle = float(np.degrees(np.arccos(np.clip(approach @ direction, -1., 1.))))
            except Exception as exc:
                result = str(exc)
            with self._lock:
                if generation == self._generation:
                    self._direction_error_deg = angle
                    self._result = generation, result

        self._worker = threading.Thread(target=worker, name="curobo-plan", daemon=True)
        self._worker.start()
        return self.status()

    def execute_arm_trajectory(self, plan_id, robot_hug_diameter=None):
        if self._phase != "ready" or not plan_id or plan_id != self._plan_id:
            raise RuntimeError("no matching unconsumed prepared trajectory")
        if self._manual_hug_plan:
            if type(robot_hug_diameter) is not int or robot_hug_diameter != self._hug_diameter_mm:
                raise RuntimeError("Confirm the planned diameter with Execute Hug")
        elif robot_hug_diameter is not None:
            raise RuntimeError("Execute Hug requires a Robot Hug plan")
        host = self._feedback(torque=True)
        if self._plan_kind not in ("reconstructed-hug", "wrap-demo-sim"):
            if np.any(np.abs(self._plan[0][:, 1]) > np.pi/2 + 1e-9):
                raise RuntimeError("Multi-turn Roll requires a Sim target")
        if self._manual_hug_plan:
            from .robot_hug import require_home
            require_home(q_values(host.q), self._plan[0][0])
            self._robot_hug.validate(base_world_transform_from_context(self._context(host)), before_start=True)
        if self._plan_validator is not None:
            self._plan_validator()
        digest = self._hug_digest() if self._plan_kind == "reconstructed-hug" else self._digest()
        if (self.route() != self._route or digest != self._digest_at_plan
                or self.clock()-self._prepared_at > 120 or self._busy()):
            raise RuntimeError("plan expired, route/model/world changed or arm workflow busy; replan")
        if not self._manual_hug_plan:
            require_stable_arm_base(
                self._base, base_world_transform_from_context(self._context(host)))
        if np.any(np.abs(q_values(host.q)-self._start) > [0.001, 0.015, 0.015, 0.015]):
            raise RuntimeError("measured start moved; replan from the current posture")
        current_target = [self.state.target_x, self.state.target_y, self.state.target_z]
        fixed_demo = self._manual_hug_plan and self._robot_hug.demo
        if not fixed_demo and not np.allclose(current_target, self._target, atol=1e-7, rtol=0):
            raise RuntimeError("Target XYZ changed; replan")
        if self._target_dir is not None and not np.allclose(
                _target_direction(self.state), self._target_dir, atol=1e-7, rtol=0):
            raise RuntimeError("Target dir changed; replan")
        self.connection.clear_pending_motion()
        self._phase, self._index, self._last = "executing", 0, self._start.copy()
        self._request_id = current_request_id.get()
        self._stage = "Streaming timed path"
        self._next_at = self.clock()
        self._execution_started_at = self._next_at
        self._timed_hug_sent = False
        self._stream_id = ""
        self._path = None
        positions, dt = self._plan
        capabilities = next((d.get("capabilities", ()) for d in self.connection.endpoints
                             if d.get("endpoint_id") == self._route[0]), ())
        if (self._plan_kind in ("robot-hug", "curobo")
                and not (self._manual_hug_plan and self._robot_hug.demo)
                and self.connection.trajectory_telemetry.get("arm_profile") == "normal"
                and 10000 <= round(dt * 1e6) <= 100000 and 1 <= len(positions) <= 100000):
            if ARM_PATH_CAPABILITY in capabilities:
                self._path = _RobotPath(uuid.uuid4().hex, self._next_at)
                self._stage = "Uploading prepared Robot trajectory"
                self.connection.arm_stream_active = True
            elif ARM_STREAM_CAPABILITY in capabilities:
                self._stream_id = uuid.uuid4().hex
                self._stream_report = 0
                self.connection.arm_stream_active = True
        self._last_settle_feedback = None
        self._wait_started_at = None
        self._settle_stable_samples = 0
        self._tracking = None
        return self.status()

    def cancel_arm_trajectory(self):
        return self._cancel("operator cancelled")

    def request_cancel(self):
        """Lifecycle thread requests; DDS thread owns lease release."""
        self._cancel_requested.set()
        self._terminate_curobo_process()

    def _consume_cancel(self):
        if not self._cancel_requested.is_set():
            return False
        self._cancel_requested.clear()
        self._cancel("Pilot stopping")
        return True

    def _cancel(self, reason, *, release=True):
        if getattr(self, "_stream_id", "") or self._path:
            self.connection.arm_stream_active = False
            self._stream_id = ""
            self._path = None
        moving = self._phase in {"executing", "settling"}
        planning = self._phase == "planning"
        self._generation += 1
        self._phase, self._reason, self._plan_id = "cancelled", str(reason), ""
        self._direction_error_deg = None
        self._planned_xyz = None
        self._stage = "cancelled"
        if planning:
            self._finished_at = self.clock()
        self.connection.clear_pending_motion()
        if planning and self._plan_kind == "curobo":
            self._terminate_curobo_process()
            # The isolated worker has been killed and its channel closed, so
            # do not make the operator wait for the monitor thread's next poll.
            if self.planner_factory is None:
                self._worker = None
        if moving and release:
            # Releasing the exact lease invokes Robot's local measured safe hold.
            # Do not replace a stale/lost target with a newly selected target.
            self.connection.release_trajectory_route(self._route)
        return self.status()

    def guard_operator(self, operation, name):
        if self.active and operation != "view_snapshot":
            if operation == "service_call" and name in {
                "cancel_arm_trajectory", "torque_off", "clear_safety_fault",
                "reboot_faulted_motor",
            }:
                self._cancel(
                    name,
                    release=name not in {
                        "torque_off", "clear_safety_fault", "reboot_faulted_motor",
                    },
                )
            else:
                raise RuntimeError("cuRobo workflow active; cancel it before other operator changes")

    def allow_motion(self, payload):
        if not self.active:
            return True
        if payload.get("command") in {"estop", "torque_off"}:
            self._cancel(payload["command"], release=False)
            return True
        return False

    def _tick_reconstructed_hug(self, now, measured):
        positions, dt = self._plan
        def send(operation, **fields):
            command = dict(id=self._plan_id, operation=operation, **fields)
            self.connection.send_workflow_motion(dict(command="target", timed_arm=command), self._route)

        if not self._timed_hug_sent:
            send("start_hug", dt_s=dt, q=positions.tolist())
            self._timed_hug_sent = True
            self._next_at = now + .1
            self._stage = "Waiting for Sim to accept hug"
            return
        report = self.connection.trajectory_telemetry.get("timed_arm", {})
        if report.get("id") != self._plan_id:
            if now-self._execution_started_at > 1.:
                raise RuntimeError("Sim did not acknowledge the hug")
            return
        if report["state"] == "cancelled":
            raise RuntimeError("Sim stopped the hug: " + (report.get("detail") or report.get("reason", "cancelled")))
        if now-self._execution_started_at > (len(positions)-1)*dt*4+8:
            raise RuntimeError("Sim hug exceeded playback timeout")
        index = report["tick"]
        if not 0 <= index < len(positions):
            raise RuntimeError("Invalid Sim hug playback index")
        self._index = index
        self._last = positions[index]
        self.state.set_q(*map(float, self._last))
        self._stage = "Sim executing hug"
        if report["state"] == "completed":
            if index != len(positions)-1:
                raise RuntimeError("Incomplete Sim hug playback")
            if np.any(abs(measured-self._last) > [.008,.12,.12,.12]):
                self._settle_stable_samples = 0
                return
            stamp = self.connection.telemetry_received_at
            if stamp == self._last_settle_feedback:
                return
            self._last_settle_feedback = stamp
            self._settle_stable_samples += 1
            if self._settle_stable_samples >= _TRAJECTORY_GOAL_SETTLE_STABLE_SAMPLES:
                self._completed_sim_hug_id = self._plan_id
                self._phase, self._plan_id = "completed", ""
                self._stage = "Sim hug trajectory completed"
            return
        if now >= self._next_at:
            send("keepalive")
            self._next_at = now + .1

    def tick(self):
        if self._consume_cancel():
            return
        with self._lock:
            result, self._result = self._result, None
        if result is not None and result[0] == self._generation:
            self._finished_at = self.clock()
            if isinstance(result[1], str):
                self._record_failure(f"Planning failed during {self._stage or 'preflight'}", result[1])
            elif self._plan_kind == 'reconstructed-hug':
                request = self._request_id
                try:
                    self._admit_sim_hug(*result[1])
                except Exception as exc:
                    self._record_failure("Sim Hug preflight failed", exc)
                finally:
                    self._request_id = request
            else:
                if len(result[1]) in (3, 4):
                    self._returning = len(result[1]) == 4 and result[1][3]
                    positions, dt, self._planned_xyz = result[1][:3]
                    self._plan = positions, dt
                else:
                    self._plan = result[1]
                self._phase, self._plan_id = "ready", uuid.uuid4().hex
                self._stage = ("Return to saved start only. Reload after return." if self._returning
                               else "Ready to execute (no movement sent)")
                if self._plan_kind == "robot-hug" and self._hug_diameter_mm == 100 and not self._robot_hug.demo:
                    self._stage = f"Robot D100 servo path #{self._robot_hug.point} ready (no movement sent)"
                self._prepared_at = self.clock()
        if self._phase not in {"executing", "settling"}:
            return
        try:
            now = self.clock()
            if self.route() != self._route:
                raise RuntimeError("target boot/lease changed")
            host = self._feedback(torque=True)
            if self._plan_validator is not None:
                self._plan_validator()
            base = base_world_transform_from_context(self._context(host))
            if self._manual_hug_plan:
                if self.state.controls_locked or self.service.sim_reset_in_progress:
                    raise RuntimeError("Manual arm controls locked")
                self._robot_hug.validate(base)
            else:
                require_stable_arm_base(self._base, base)
            measured = q_values(host.q)
            if self._plan_kind == "reconstructed-hug":
                self._tick_reconstructed_hug(now, measured)
                return
            if self._path:
                self._path.observe(self, now, measured)
            error = np.abs(measured-self._last)
            self._tracking = {"measured_q":measured.tolist(), "commanded_q":self._last.tolist(),
                              "error":error.tolist(), "waiting":False}
            limits = np.array([0.008, 0.12, 0.12, 0.12])
            positions, dt = self._plan
            demo = self._manual_hug_plan and self._robot_hug.demo
            if demo:
                currents = self._robot_hug.checked_currents(host)
            self._tracking["goal_error"] = np.abs(measured-positions[-1]).tolist()
            if np.any(error > limits):
                i = int(np.argmax(error/limits))
                axis = ("Linear", "Roll", "Bend1", "Bend2")[i]
                scale, unit = (1000., "mm") if i == 0 else (1., "rad")
                raise RuntimeError(f"measured tracking error: {axis} {error[i]*scale:.6f} {unit} "
                                   f"exceeds {limits[i]*scale:.6f}; measured={measured.tolist()}, "
                                   f"commanded={self._last.tolist()}")
            if now < self._next_at:
                return
            lateness = max(0.0, now-self._next_at)
            if lateness > _TRAJECTORY_MAX_TICK_STALL_S:
                raise RuntimeError(
                    f"Pilot control loop stalled for {lateness*1000:.1f} ms "
                    f"(limit {_TRAJECTORY_MAX_TICK_STALL_S*1000:.0f} ms); "
                    "path stopped without skipping waypoints"
                )
            if lateness > _TRAJECTORY_REBASE_AFTER_S:
                # Preserve the current waypoint and pause the trajectory clock.
                # Sending a burst of stale samples would create a catch-up jump.
                print(
                    f"[curobo-execute] scheduler delayed {lateness*1000:.1f} ms; "
                    "rebasing path clock without skipping a waypoint",
                    flush=True,
                )
                self._next_at = now
            duration = (len(positions)-1)*dt
            # Real feedback-paced hardware can take several times the nominal
            # cuRobo duration. Keep a firm whole-path bound with headroom for
            # measured-following pauses; each individual waypoint still has
            # its separate 2 s follow timeout above.
            if now-self._execution_started_at > max(20., duration*4+8):
                raise RuntimeError("execution exceeded bounded feedback-following timeout")
            advance = True
            stream_id = getattr(self, "_stream_id", "")
            settling = self._phase == "settling"
            if self._path and not settling:
                self._path.tick(self, now, measured, base)
                return
            if stream_id:
                report = self.connection.trajectory_telemetry.get("arm_stream", {})
                if report.get("id") == stream_id and report["received"] > self._stream_report:
                    self._stream_report = report["received"]
                    # Robot skips late clock slots. Let excess queued samples drain
                    # without losing a waypoint or speeding up after the pause.
                    depth = report["received"] - report["consumed"]
                    if not settling and depth > 6:
                        self._next_at = now + min(.06, (depth - 4) * dt)
                        return
            if settling:
                if stream_id:
                    if report.get("id") != stream_id or report.get("consumed") != len(positions):
                        if now - self._settling_at > 3.:
                            raise RuntimeError("Robot did not confirm the final arm stream sample")
                        self._next_at = now + dt
                        return
                if np.all(self._tracking["goal_error"] <= limits):
                    stamp = self.connection.telemetry_received_at
                    if stamp != self._last_settle_feedback:
                        self._last_settle_feedback = stamp
                        self._settle_stable_samples += 1
                    if self._settle_stable_samples >= _TRAJECTORY_GOAL_SETTLE_STABLE_SAMPLES:
                        self._phase, self._plan_id = "completed", ""
                        if stream_id or self._path:
                            self.connection.arm_stream_active = False
                            self._stream_id = ""
                            self._path = None
                        self._completion_id = "" if self._returning or self._plan_kind != "curobo" else uuid.uuid4().hex
                        self._stage = ("Returned to start. Load the saved path again." if self._returning
                                       else "Measured goal stable within tracking tolerance")
                        self.state.set_q(*map(float, measured))
                        return
                    self._stage = (
                        "Confirming measured goal "
                        f"({self._settle_stable_samples}/"
                        f"{_TRAJECTORY_GOAL_SETTLE_STABLE_SAMPLES} stable samples)"
                    )
                else:
                    self._settle_stable_samples = 0
                    self._stage = "Settling measured goal within tracking tolerance"
                if self._path:
                    # Robot holds the final command. No servo goal replay.
                    self._next_at = now + dt
                    return
                q = positions[-1]
            else:
                if demo:
                    hug = self._robot_hug
                    candidate = hug.next_demo_target(currents, measured, self._last)
                else:
                    candidate = positions[self._index]
                # Keep headroom under the unchanged hard tracking bound. A
                # delayed servo/telemetry sample must not make the command run
                # farther ahead. Resend the existing goal to maintain deadman.
                if np.any(np.abs(candidate-measured) > limits*.90):
                    if self._wait_started_at is None:
                        self._wait_started_at = now
                    if now-self._wait_started_at > 3.:
                        raise RuntimeError(f"Robot did not follow waypoint {self._index} within 3 seconds; "
                                           f"measured={measured.tolist()}, commanded={self._last.tolist()}")
                    q, advance = self._last.copy(), False
                    self._tracking["waiting"] = True
                    self._stage = "Waiting for measured Robot feedback (path clock paused)"
                else:
                    self._wait_started_at = None
                    self._stage = ("Oct 27 Wrap policy with live feedback" if demo
                                   else "Streaming path with measured feedback")
                    q = candidate
                if advance:
                    self._index += 1
                    if demo:
                        if np.allclose(q, hug.pending, rtol=0, atol=1e-9):
                            hug.pending = None
                        if hug.policy.done and np.allclose(q, hug.policy.last, rtol=0, atol=1e-9):
                            # Settle against the actual closed-loop goal, not the preview.
                            positions[-1] = q
                            self._phase, self._settling_at = "settling", now
                    elif self._index == len(positions):
                        self._phase, self._settling_at = "settling", now
            if self._manual_hug_plan:
                hug = self._robot_hug
                # Keep the measured joint-limit breaker for both modes. Only
                # feedback-driven Wrap synthesizes targets outside its preview.
                start = measured_planning_start(measured, hug.bounds)
                if demo:
                    hug.guard.require_path(start, q, base, hug.body, previous=self._last)
            # Context checks and policy evaluation can outlive the feedback
            # or the remaining tick budget. Recheck before every streamed goal.
            self._feedback(torque=True)
            if self.clock() - self._next_at > _TRAJECTORY_MAX_TICK_STALL_S:
                raise RuntimeError("Arm trajectory missed the control deadline")
            if self._consume_cancel():
                return
            if stream_id:
                # Pauses and settling must not append duplicates or override the FIFO.
                if not advance or settling:
                    self._next_at += dt
                    return
                self.connection.send_trajectory_q(q.tolist(), self._route, stream={
                    "id": stream_id, "index": self._index - 1, "count": len(positions),
                    "period_us": round(dt * 1e6),
                })
            else:
                self.connection.send_trajectory_q(q.tolist(), self._route)
            self._last = q.copy()
            self.state.set_q(*map(float, q))
            self._next_at += dt
        except Exception as exc:
            print(f"[curobo-execute] waypoint={self._index} failed: {exc}; tracking={self._tracking}", flush=True)
            failed_stage = self._stage or self._phase
            self._cancel(str(exc))
            self._record_failure(f"Execution failed during {failed_stage} (waypoint {self._index})", exc)
