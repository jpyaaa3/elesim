"""Stationary, measured Robot Hug. This module has no command transport."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import yaml

from elesim_protocol import linear_effective_q_bounds
from elesim_protocol.hug_linear import TRAVEL_BUDGET_M
from .reconstruction.hug import HugModel
from .reconstruction.capture import CaptureTable
from .robot.arm.iklib.kinematics import _forward_link_tf, base_world_transform_from_context
from .robot.arm.manual_collision import ManualArmCollision
from .robot.arm.hug_mesh import HugMesh



class HugCollision(ManualArmCollision):
    """Prove strict self separation over both motor travel and tracking error."""

    def __init__(self, model_dir):
        super().__init__(model_dir)
        self.mesh = HugMesh(self.geometry.arm)

    def _self_clearances(self, q, gaps, span, deadline):
        arm = self.geometry.arm
        if not np.isfinite(gaps).all():
            raise ValueError("manual arm path blocked: invalid self clearance")
        half = arm.uncertainty if span is None else arm.uncertainty + span
        unresolved = np.flatnonzero(gaps <= arm.pair_lipschitz @ half + 1e-9)
        if unresolved.size:
            self.mesh.require(q, half, unresolved, deadline)
        # Self pairs already cover the entire cell. The shared sweep still
        # needs to certify body and floor over the same travel.
        return np.full_like(gaps, np.inf)


def require_measurements(host, raw):
    if raw.get("lease_active") is not True or raw.get("hardware_read_failures") != 0:
        raise RuntimeError("Robot Hug requires an active lease and healthy motor feedback")
    if raw.get("q_source") != "measured" or raw.get("go2_pose_source") != "measured":
        raise RuntimeError("Robot Hug needs measured arm and Go2 states")
    for field, size in (("go2_base_pos", 3), ("go2_base_rpy", 3), ("go2_vel", 3),
                        ("go2_base_lin_vel_body", 3), ("go2_base_ang_vel", 3), ("go2_leg_q", 12)):
        value = np.asarray(getattr(host, field, None), dtype=float)
        if value.shape != (size,) or not np.isfinite(value).all():
            raise RuntimeError(f"Robot Hug needs fresh {field}")
    stamp = raw.get("measurement_time_s")
    base_stamp = getattr(host, "go2_base_timestamp_s", None)
    if (stamp is None or base_stamp is None or not np.isfinite([stamp, base_stamp]).all()
            or abs(stamp - base_stamp) > .35):
        raise RuntimeError("Robot Hug requires synchronized arm and Go2 measurements")


MAX_SHIFT_M = .020
MAX_ANGLE_RAD = np.deg2rad(1.)
ROBOT_D100_SHA256 = "d8e143077971ea8d74cda3ae16a83e25a69e40d4ed7cab887199197e45c13b80"
ROBOT_D100_179_CLOSURE_SHA256 = "e8fdad96808c6d3911ec1b1d70165e4cb70357d9b10c5de8d1662cbe68c7ecc4"


def bind_robot_d100(model):
    """Restrict this private plan's lookup to the tested servo paths and fans."""
    raw = Path(__file__).with_name("reconstruction").joinpath("robot_d100.json").read_bytes()
    if sha256(raw).hexdigest() != ROBOT_D100_SHA256:
        raise ValueError("Invalid Robot D100 servo capture data")
    calibration = json.loads(raw)
    if calibration["model"] != model.profile_hash:
        raise ValueError("Robot D100 servo profile differs from the replayed model")
    profiles = calibration["profiles"]
    rows = []
    for original in model.capture.rows:
        profile = profiles.get(str(original["point"]))
        if profile is not None:
            rows.append(dict(original, radii_mm=profile["radii"], servo_sha256=profile["sha256"]))
    model.capture = CaptureTable(rows, model.meta)


def _apply_d100_179_closure(path, dt):
    """Briefly increase Bend2 preload so node3 takes load earlier during the lift."""
    if path.shape != (2001, 4) or dt != .01:
        raise ValueError("D100 179 closure requires the tested 100 Hz trajectory")
    # The verified 179 profile ramps up from 11.24 to 11.92 s and releases
    # from 13.92 to 14.60 s, well before the final hold. The native mapping
    # spans 4095 ticks per shaft turn, divided over five equal hinges.
    sample = np.arange(len(path))
    phase = np.clip(np.minimum(sample - 1124, 1460 - sample) / 68., 0., 1.)
    ticks = 40. * .5 * (1. - np.cos(np.pi * phase))
    path[:, 3] -= ticks / (5 * 4095 / (2 * np.pi))
    if sha256(path.astype("<f4").tobytes()).hexdigest() != ROBOT_D100_179_CLOSURE_SHA256:
        raise ValueError("D100 179 targets differ from the tested closure profile")


def robot_d100_commands(model, row, *, apply_closure=True):
    """Convert the D100 position-servo reference into bounded Robot targets."""
    # The Genesis servo lags the closing reference under load. A Robot target
    # must remain clear even if the driver reaches it without that lag.
    path = model.commands(row)
    rounded = np.clip(path, model.meta["lower"], model.meta["upper"])
    if not np.isfinite(path).all() or np.any(abs(path - rounded) > 1e-7):
        raise ValueError("D100 reference exceeds joint limits")
    path = rounded.astype(np.float32).astype(float)
    excess = np.maximum(0., -.56 - path[:, 2] - .5 * path[:, 3])
    path[:, 2] += .5 * excess
    path[:, 3] += excess
    if "servo_sha256" in row and sha256(path.astype("<f4").tobytes()).hexdigest() != row["servo_sha256"]:
        raise ValueError("D100 targets differ from the tested Robot profile")
    # Only this bound Robot profile has been replayed with the extra preload.
    # Keep the original servo digest for reproducing the capture calibration.
    if apply_closure and row["point"] == 179 and "servo_sha256" in row:
        _apply_d100_179_closure(path, model.meta["dt_s"])
    return path


def require_frame(base):
    if (base.shape != (4, 4) or not np.isfinite(base).all()
            or not np.allclose(base[:3, :3].T @ base[:3, :3], np.eye(3), atol=1e-7)
            or np.linalg.det(base[:3, :3]) <= 0):
        raise RuntimeError("Invalid Robot Hug base transform")
    tilt = np.arctan2(np.linalg.norm(base[:2, 2]), base[2, 2])
    if tilt > MAX_ANGLE_RAD + 1e-12:
        raise RuntimeError(f"Robot Hug base tilt {np.rad2deg(tilt):.3f} deg exceeds 1 deg")


def require_home(measured, home):
    # Roll uses the joint angle. Plan-to-execute drift is checked separately.
    error = np.abs(measured - home)
    if not np.isfinite(error).all() or np.any(error > [.001, np.deg2rad(4.), .015, .015]):
        raise RuntimeError("Return to measured Home before preparing Robot Hug")


class RobotHug:
    """Bind one manual cylinder and measured mount to a single checked path."""

    def __init__(self, executor, root, host, target, diameter, *, demo=False, simulation=False):
        self.root = Path(root)
        self.demo = demo
        self.simulation = simulation
        self.diameter = diameter
        self.model_dir = executor.model_dir
        self.world_path = executor.world_path
        self.mapping = executor.connection.mapping
        self.context = executor._context(host)
        self.base = base_world_transform_from_context(self.context).copy()
        require_frame(self.base)
        mount = getattr(executor.service, "_go2_arm_mount", None)
        if mount is None:
            raise RuntimeError("Robot Hug requires the configured Go2 arm mount")
        self.body = mount.arm_base_world_transform((0.,)*3, (0.,)*3)
        self.demo_abort_roll_current_ma = None
        if demo:
            from .pick.wrap_demo import GEOMETRY
            if not simulation:
                self.demo_abort_roll_current_ma = executor.service.wrap_grasp_config().abort_roll_current_ma
            # The historical fixture is expressed relative to the Go2 body.
            world = self.base @ np.linalg.inv(self.body)
            target = (world @ [GEOMETRY[2], GEOMETRY[3], 0., 1.])[:3]
            target[2] = GEOMETRY[4]
        self.target = np.array(target, dtype=float, copy=True)
        self.guard = None

    def prepare(self, start, cancelled, validate_path):
        # Both Hug modes require the stationary Go2 scene.
        if yaml.safe_load(self.world_path.read_text()) != {}:
            raise RuntimeError("Robot Hug cannot certify a custom obstacle world")
        model = HugModel(self.root)
        model.validate_robot(self.model_dir / "arm.urdf")
        require_home(start, np.asarray(model.meta["home"]))
        if self.demo:
            from .pick.wrap_demo import WrapDemo
            self.node_from_base = np.eye(3)
            self.policy = WrapDemo(
                self.root.parent / "wrap-grasp", model.meta["home"], self.mapping,
                abort_roll_current_ma=self.demo_abort_roll_current_ma,
            )
            self.max_step = np.array(model.meta["max_step"])
            self.pending = None
            path, dt = self.policy.preview(cancelled)
            return self._certify(start, path, dt, model, cancelled, validate_path)
        origin, rotation = _forward_link_tf(self.context, [0.] * 4)["node0"]
        local = rotation.T @ (self.target - origin)
        if abs(self.target[2] - model.meta["height_m"] / 2) > .015:
            raise ValueError("Robot Hug requires the center of an upright 1.1 m cylinder on the floor")
        # Use the measured capture region also for D100, not the wider Sim interpolation.
        if self.diameter == 100:
            bind_robot_d100(model)
        xy = [-local[1] * 1000., local[0] * 1000. + 144.5]
        diagnostic = {}
        row = model.capture_solution(xy, 1., diameter=self.diameter, diagnostic=diagnostic)
        if row is None:
            # Invert the measured transform at the requested world height.
            # Report the reference only. Never move the requested target.
            ref = model.table_for(self.diameter).rows[0]["xy_mm"]
            offset = np.array([ref[1] - 144.5, -ref[0]]) / 1000
            dz = self.target[2] - origin[2]
            center = origin[:2] + np.linalg.solve(
                rotation[:2, :2].T, offset - rotation[2, :2] * dz)
            raise ValueError(
                f"No Hug capture region with 1 mm reserve ({diagnostic.get('reason')}); "
                f"D{self.diameter} target={self.target.tolist()} solver_mm={np.round(xy, 2)} "
                f"reference_world_xy={np.round(center, 5)}")
        self.model = model
        self.point = row["point"]
        self.solver_xy = np.asarray(xy)
        self.node_from_base = rotation.T @ self.base[:3, :3]
        path = robot_d100_commands(model, row) if self.diameter == 100 else model.commands(row)
        dt = model.meta["dt_s"]
        if (path.shape != (2001, 4) or dt != .01 or not np.isfinite(path).all()
                or not np.allclose(path[0], model.meta["home"], atol=1e-7, rtol=0)
                or np.any(abs(np.diff(path, axis=0)) > np.asarray(model.meta["max_step"]) + 1e-7)
                or abs(np.diff(path[:, 0])).sum() > TRAVEL_BUDGET_M + 1e-9):
            raise ValueError("Invalid Robot Hug path, joint step or linear travel")
        return self._certify(start, path, dt, model, cancelled, validate_path)

    def _certify(self, start, path, dt, model, cancelled, validate_path):
        if self.demo:
            self.guard = HugCollision(self.model_dir)
            self.bounds = self.guard.bounds.copy()
        else:
            from .robot.arm.curobo import load_planning_model
            _, self.bounds = load_planning_model(self.model_dir)
        m = self.mapping
        limits = np.array([linear_effective_q_bounds(m), (m.roll_q_min_rad, m.roll_q_max_rad),
                           (m.seg1_q_min_rad, m.seg1_q_max_rad), (m.seg2_q_min_rad, m.seg2_q_max_rad)])
        lower = np.maximum.reduce([self.bounds[:, 0], limits[:, 0], model.meta["lower"]])
        upper = np.minimum.reduce([self.bounds[:, 1], limits[:, 1], model.meta["upper"]])
        bounded = np.clip(path, lower, upper)
        if np.any(abs(path - bounded) > 1e-7):
            raise ValueError("Robot Hug exceeds arm limits")
        if not np.isfinite(start).all() or np.any(start < lower - 1e-9) or np.any(start > upper + 1e-9):
            raise ValueError("Robot Hug start exceeds arm limits")
        if cancelled():
            raise RuntimeError("Robot Hug cancelled")
        if self.demo:
            # Wrap computes new commands from live feedback. Its preview is
            # not a fixed Hug path and still needs its existing sweep.
            self.guard.require_path(start, bounded[0], self.base, self.body)
            deadline = time.monotonic() + 90
            for left, right in zip(bounded, bounded[1:]):
                if cancelled() or time.monotonic() > deadline:
                    raise RuntimeError("Robot Hug cancelled or planning timed out")
                if not np.array_equal(left, right):
                    self.guard.require_path(left, right, self.base, self.body)
        else:
            validate_path(bounded, start=start, max_step=model.meta["max_step"])
        return bounded, dt

    def validate(self, base, *, before_start=False):
        from .arm_trajectory import arm_base_pose_delta

        require_frame(base)
        translation, angle = arm_base_pose_delta(self.base, base)
        if translation > MAX_SHIFT_M + 1e-12 or angle > MAX_ANGLE_RAD + 1e-12:
            raise RuntimeError(f"Robot Hug base moved {translation*1000:.2f} mm, "
                               f"{np.rad2deg(angle):.3f} deg (limits 20 mm, 1 deg)")

        def local(frame):
            return frame[:3, :3].T @ (self.target - frame[:3, 3])

        # Always compare to the original plan, never accumulate per-tick drift.
        delta = self.node_from_base @ (local(base) - local(self.base))
        shift = np.linalg.norm(delta)
        if not np.isfinite(shift) or shift > MAX_SHIFT_M + 1e-12:
            raise RuntimeError(f"Robot Hug target drift {shift*1000:.2f} mm exceeds 20 mm")
        if self.demo:
            # The Oct 27 policy uses a fixed fixture, not a D100 capture fan.
            return
        xy = self.solver_xy + 1000 * np.array([-delta[1], delta[0]])
        # Recheck the approach before dispatch. During motion only use the
        # in-memory capture table and never switch to a different command.
        if before_start:
            row = self.model.capture_solution(xy, 1., diameter=self.diameter, planned_point=self.point)
        else:
            row = self.model.table_for(self.diameter).select(xy, 1., planned_point=self.point)
        if row is None or row["point"] != self.point:
            raise RuntimeError("Robot Hug left the planned capture region or approach clearance")

    def checked_currents(self, host):
        currents = {str(k): float(v) for k, v in (getattr(host, "motor_currents_ma", None) or {}).items()}
        if not self.simulation and not {"1", "2", "3", "4"}.issubset(currents):
            raise RuntimeError("Wrap demo needs all four arm currents")
        cfg = self.policy.cfg
        limits = getattr(host, "motor_current_limits_ma", None) or {}
        if any(not np.isfinite(current) or cfg.exceeds_abort_current(motor, current, limits.get(motor))
               for motor, current in currents.items()):
            raise RuntimeError("Wrap demo current limit or invalid reading")
        return currents

    def next_demo_target(self, currents, measured, previous):
        if self.pending is None:
            self.pending = self.policy.advance(measured, currents)
        # A paused servo must finish its outstanding sample before the
        # network advances. Keep the existing per-tick arm slew bounds.
        q = previous + np.clip(self.pending - previous, -self.max_step, self.max_step)
        return q
