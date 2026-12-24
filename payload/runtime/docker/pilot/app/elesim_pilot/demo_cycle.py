"""Exhibition executor: a single arm workflow with no other planners attached."""
from __future__ import annotations

from hashlib import sha256
import time

import numpy as np

from elesim_protocol.demo import (
    D100_FORWARD as FORWARD, D100_OUTBOUND as OUTBOUND, D100_RETURN as RETURN,
    D100_STILL_FROM as STILL_FROM, D100_XY as FIXTURE_XY,
)

from .arm_trajectory import ArmTrajectory, q_values
from .robot.arm.curobo import hug_entry_samples
from .robot_hug import MAX_SHIFT_M, RobotHug, require_home


# D100 calibrated servo row 332, in the horizontal Go2 heading frame.
FIXTURE_HEIGHT = 1.1
MOUNTED_D100 = "7ca28b2239f2eb77815d6da61a4ff897c83a90e155fca7804bf36e42a6541ad1"
SERVO_332 = "be3ad262bb7b4ec1b2f1cec257bd3362acf5a2015fa67d134a4f0ef76635be6e"
MODEL_WORLD = (
    "0d12986784d2640de50a0cfca5fc05b4dc1f1f7811b490246589c916d1d286c8",
    "7b40feba09818c9fb591e619151f60f1d46fbaa52234882355c5cb9df51680d2",
    "8ed256b5397f4feb0f7bc698895786cd0d30fe3a70ea12c903c47dbfec5c2f05",
    "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356",
)


def fixture_center(host):
    x, y, _ = host.go2_base_pos
    yaw = host.go2_base_rpy[2]
    c, s = np.cos(yaw), np.sin(yaw)
    forward, left = FIXTURE_XY
    return (x + c*forward - s*left, y + s*forward + c*left, FIXTURE_HEIGHT / 2)


def require_currents(raw, *, manual=False):
    currents = raw.get("motor_currents_ma") or {}
    limits = raw.get("motor_current_limits_ma") or {}
    for axis in ("1", "2", "3", "4"):
        current, limit = currents.get(axis), limits.get(axis)
        if not manual and axis == "2" and limit == 4400:
            raise RuntimeError("Motor 2 current measurement mode is manual only")
        maximum = 4400 if manual and axis == "2" and limit == 4400 else 2500
        if (type(current) not in (int, float) or type(limit) not in (int, float)
                or not np.isfinite([current, limit]).all() or abs(current) >= min(limit, maximum)):
            raise RuntimeError(f"Motor {axis} current absent, invalid or at limit")


def upright_release(reference, max_step):
    """Close before lifting. On return, stand the cylinder up before loosening."""
    if (reference.shape != (OUTBOUND, 4)
            or sha256(reference.astype("<f4").tobytes()).hexdigest() != SERVO_332):
        raise ValueError("Unexpected D100 #332 reference")
    trajectory = reference.copy()
    # A straight replay of the research roll profile drops a tilted cylinder.
    # Only roll changes. Keep the three calibrated translations/bends.
    upright = np.deg2rad(-87.)
    trajectory[480:, 1] = np.interp(
        np.arange(480, OUTBOUND), [480, 608, 790, 995],
        [reference[480, 1], upright, upright, reference[-1, 1]])
    trajectory = trajectory.astype("<f4").astype(float)
    if (sha256(trajectory.astype("<f4").tobytes()).hexdigest() != FORWARD
            or np.any(np.abs(np.diff(trajectory, axis=0)) > np.asarray(max_step) + 1e-7)):
        raise ValueError("D100 release path identity or slew failure")
    return trajectory


class FixedHug(RobotHug):
    fixed_point = 332

    def _certify(self, start, path, dt, model, cancelled, validate_path):
        path = upright_release(path, model.meta["max_step"])
        return super()._certify(start, path, dt, model, cancelled, validate_path)

    def prepare(self, start, cancelled, validate_path):
        path, dt = super().prepare(start, cancelled, validate_path)
        reverse = np.ascontiguousarray(path[::-1])
        if (self.point != self.fixed_point or self.model.profile_hash != MOUNTED_D100
                or sha256(path.astype("<f4").tobytes()).hexdigest() != FORWARD
                or sha256(reverse.astype("<f4").tobytes()).hexdigest() != RETURN
                or not np.all(path[STILL_FROM:] == path[-1])):
            raise ValueError("Demo requires the pinned D100 #332 servo cycle")
        if cancelled():
            raise RuntimeError("Demo preparation cancelled")
        # Retain both full sweeps for the mounted 2001-sample validator.
        # Only the duplicate stationary tail of the return is elided on playback.
        validate_path(reverse, start=path[-1], max_step=self.model.meta["max_step"])
        return np.concatenate((path, reverse[-STILL_FROM:])), dt


class DemoTrajectory(ArmTrajectory):
    def _manual_hug_kind(self, simulation):
        return "demo-d100-sim" if self.connection.sim_only else "robot-hug"

    def require_sim_frame(self, host):
        c = self.connection
        raw = c.trajectory_telemetry
        if (not c.sim_only or raw.get("q_source") != "simulated"
                or not c.feedback_matches(c.motion_route()) or raw.get("demo_resetting")
                or raw.get("go2_controller_fault") or raw.get("physics_profile", {}).get("mirroring") is not False
                or host.safety_fault):
            raise RuntimeError("Waiting for fresh independent Sim feedback")
        if (host.go2_base_timestamp_s is None
                or not abs(host.go2_base_timestamp_s - raw.get("measurement_time_s", -1.)) <= .35):
            raise RuntimeError("Missing synchronized Sim body and arm")
        for field, size in (("go2_base_pos", 3), ("go2_base_rpy", 3), ("go2_leg_q", 12),
                            ("go2_base_lin_vel_body", 3), ("go2_base_ang_vel", 3)):
            v = getattr(host, field, None)
            if np.shape(v) != (size,) or not np.isfinite(v).all():
                raise RuntimeError("Invalid simulated " + field)

    def _check_hug_path(self, hug, path, digest, generation, *, start, max_step):
        # No CUDA worker or optimizer for a single, known sequence. Check the
        # same independent-axis entry grid and complete claw stroke locally.
        guard = self.mounted_guard
        if self._digest() != digest or not np.allclose(guard.arm.bounds, hug.bounds, rtol=0, atol=1e-9):
            raise RuntimeError("Mounted model or bounds changed")
        if path.shape != (OUTBOUND, 4) or not np.isfinite(path).all():
            raise ValueError("Invalid mounted path")
        deadline = time.monotonic() + 90.
        checks = 0

        def require(left, right):
            if generation != self._generation or self._cancel_requested.is_set():
                raise RuntimeError("Demo preparation cancelled")
            return guard.require_path(left, right, hug.base, hug.body, deadline=deadline)

        for sample in hug_entry_samples(start, path[0], max_step):
            checks += require(sample, sample)
        checks += require(start, path[0])
        for left, right in zip(path, path[1:]):
            if not np.array_equal(left, right):
                checks += require(left, right)
        print(f"[demo] D100 #{hug.point} mounted sweep passed ({checks} checks)", flush=True)
        # An optional second validator can veto a sweep, never replace it.
        if self.planner_factory is not None:
            super()._check_hug_path(hug, path, digest, generation, start=start, max_step=max_step)

    def _make_robot_hug(self, *args, **kwargs):
        return FixedHug(self, *args, **kwargs)

    def _goal_limits(self, tracking_limits):
        # The next cycle starts only within the same measured Home tolerance.
        return np.minimum(tracking_limits, [.001, np.deg2rad(4.), .015, .015])

    def _feedback(self, **kwargs):
        host = super()._feedback(**kwargs)
        if self.connection.sim_only:
            self.require_sim_frame(host)
        elif not self.connection.measured_arm_matches_route(self.route(plan_kind="robot-hug")):
            raise RuntimeError("Robot measurements do not match this boot and lease")
        if host.claw_closed is not False:
            raise RuntimeError("Demo requires a measured open gripper")
        if not abs(host.go2_base_pos[2] - .32) <= MAX_SHIFT_M:
            raise RuntimeError("Go2 body must be within 20 mm of the 320 mm fixture height")
        if not self.connection.sim_only:
            require_currents(self.connection.trajectory_telemetry)
        return host

    def prepare_cycle(self):
        if self._digest() != MODEL_WORLD:
            raise RuntimeError("Demo requires the pinned mounted ZED Mini model and empty world")
        host = self._feedback(plan_kind=self._manual_hug_kind(False), torque=True)
        home = q_values(self.service.home_control_goal())
        require_home(q_values(host.q), home)
        last = self.service.client.last_commanded_q
        if last is not None:
            require_home(q_values(last), home)
        target = fixture_center(host)
        self.state.set_target(*target)
        self._sim_evidence = {}
        root = self.model_dir.parents[2] / "policies/hug-d100"
        return self.plan_robot_hug(root, target, 100)

    def _tick_reconstructed_hug(self, now, measured):
        """Pilot owns one approval. Sim advances one step per physics tick."""
        c = self.connection
        if not c.sim_only or self._plan_kind != "demo-d100-sim" or len(c.motion_targets) != 1:
            raise RuntimeError("No isolated D100 Sim lease")
        positions, dt = self._plan

        def send(op, **fields):
            request = dict(id=self._plan_id, operation=op, **fields)
            c.send_workflow_motion(dict(command="target", timed_arm=request), self._route)
            self._next_at = now + .075

        if not self._timed_hug_sent:
            # The complete, checked path is installed with Sim. Serializing
            # thousands of floats on every DDS hop consumed the age budget.
            digest = sha256(positions[:OUTBOUND].astype("<f4").tobytes()).hexdigest()
            if dt != .01 or digest != FORWARD:
                raise RuntimeError("D100 approval no longer matches the pinned path")
            send("start_d100", path_sha256=digest, sample_s=c._measurement_stamp)
            self._timed_hug_sent = True
            self._stage = "Waiting for Sim to accept D100"
            return
        raw = c.trajectory_telemetry
        report = raw.get("timed_arm") or {}
        if report.get("id") != self._plan_id:
            if now - self._execution_started_at > 1.:
                raise RuntimeError("No D100 acknowledgement from Sim")
            return
        if now - self._execution_started_at > (len(positions)-1)*dt*4+8:
            raise RuntimeError("Sim exceeded the playback timeout")
        evidence = raw.get("manipulation_evaluation") or {}
        if evidence.get("id") == self._plan_id:
            self._sim_evidence = evidence
        if report.get("state") == "cancelled":
            raise RuntimeError("Sim stopped D100: " + str(evidence.get("error") or report.get("reason", "cancelled")))
        index = report.get("tick")
        if type(index) is not int or not 0 <= index < len(positions) or index + 1 < self._index:
            raise RuntimeError("Invalid simulation progress")
        self._index = index + 1
        self._last = positions[index]
        self.state.set_q(*map(float, self._last))
        self._stage = cycle_stage(index)
        if report.get("state") != "completed":
            if now >= self._next_at:
                send("keepalive")
            return
        if (index != len(positions) - 1 or evidence.get("id") != self._plan_id
                or evidence.get("tick") != index or evidence.get("forbidden") is not False):
            raise RuntimeError("Missing terminal D100 contact sample")
        if evidence.get("held") is not True or evidence.get("released") is not True:
            raise RuntimeError("Sim did not confirm both a 5 s hold and upright release on the floor")
        stamp = raw["measurement_monotonic_s"]
        if self._last_settle_feedback == stamp:
            return
        self._last_settle_feedback = stamp
        try:
            require_home(measured, self._last)
        except RuntimeError:
            self._settle_stable_samples = 0
            self._stage = "Waiting for simulated Home"
            return
        self._settle_stable_samples += 1
        if self._settle_stable_samples >= 3:
            self._phase, self._plan_id = "completed", ""
            self._stage = "Sim hold, release and Home confirmed. Torque OFF, then Reset Sim"
            c.state_sink.remember_trajectory_q(self._last.tolist())

    def tick(self):
        super().tick()
        if self._phase in {"planning", "ready"}:
            try:
                host = self._feedback(torque=True)
                require_home(q_values(host.q), q_values(self.service.home_control_goal()))
                if self.route() != self._route:
                    raise RuntimeError("Robot boot or lease changed")
                if self._phase == "ready" and self.clock() - self._prepared_at > 120:
                    raise RuntimeError("Prepared plan expired")
            except (ValueError, RuntimeError) as exc:
                self._cancel(str(exc))
                self._record_failure("Prepare again", exc)
        elif self._phase == "executing" and self._tracking and not self._tracking["waiting"]:
            self._stage = cycle_stage(self._index - 1)
        elif self._phase == "completed" and not self.connection.sim_only:
            self._stage = "Measured Home stable. Check object and prepare again"

    def confirm_sim_reset(self):
        if not self.connection.sim_only or self.active:
            raise RuntimeError("Cannot reset this trajectory")
        self._phase, self._reason, self._stage = "idle", "", "New Sim scene. Enable torque to begin"
        self._plan, self._index, self._tracking, self._sim_evidence = None, 0, None, {}

    def _busy(self):
        # Demo has no background Pick, Gaze or mobile workers. The executor
        # still applies the active, pending-worker, and controls-locked guards.
        return self.state.ik_running or self.service.sim_reset_in_progress

    @property
    def phase(self):
        return self._phase

    def status(self):
        return dict(phase=self._phase, stage=self._stage, reason=self._reason,
                    plan_id=self._plan_id if self._phase == "ready" else "",
                    waypoint=self._index, waypoints=len(self._plan[0]) if self._plan else 0,
                    tracking=self._tracking, sim_evidence=getattr(self, "_sim_evidence", {}))


def cycle_stage(index):
    # Command phases only. Contact and object motion need separate observation.
    if index < 628:
        return "Approach"
    if index < 910:
        return "Wrap and raise"
    if index < 995:
        return "Finish lift"
    if index < OUTBOUND:
        return "Hold"
    if index < OUTBOUND + STILL_FROM - 628:
        return "Lower and unwrap"
    return "Checked return to Home"
