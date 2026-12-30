"""Optional, local CUDA planning backend. This module never sends motor commands.

All inputs are canonical q=(linear metres, roll, bend1, bend2 radians).
World geometry and Cartesian targets are expressed in the arm's plate frame.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
import copy
import importlib.metadata
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def _place_hug_envelopes(result, left, right, offsets):
    """Apply eight slide intervals to private copies of the open FK spheres."""
    # The mounted slides have mirrored clouds. The centroid difference points
    # along the closing axis in the plate frame even as the wrist rotates.
    # Claw/claw is excluded, so each slide is covered independently.
    axis = (result[:1, :, right, :3].mean(2) - result[:1, :, left, :3].mean(2))
    axis = axis / ((axis**2).sum(2)**.5)[:, :, None]
    delta = axis[:, :, None, :] * ((offsets + .5) * .0025)
    for indices, shift in ((left, delta), (right, -delta)):
        result[:, :, indices, :3] += shift
        result[:, :, indices, 3] += .00125


class CuRoboError(RuntimeError):
    pass


_IK_SEEDS = 32
_TARGET_OBJECT_RADIUS_M = 0.01
_TARGET_CLEARANCE_MARGIN_M = 0.002


def _world_with_target_sphere(world: dict, center) -> dict:
    """Return a copy of a plate-frame world with a 20 mm target obstacle."""
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise CuRoboError("target object center must contain three finite coordinates")
    result = copy.deepcopy(world)
    spheres = result.setdefault("sphere", {})
    if not isinstance(spheres, dict):
        raise CuRoboError("cuRobo world sphere entries must be a mapping")
    name = "elesim_target_object"
    if name in spheres:
        raise CuRoboError(f"world already contains reserved obstacle name {name!r}")
    spheres[name] = {
        "pose": [*map(float, center), 1.0, 0.0, 0.0, 0.0],
        "radius": _TARGET_OBJECT_RADIUS_M,
    }
    return result


@dataclass(frozen=True)
class JointTrajectory:
    positions: tuple[tuple[float, float, float, float], ...]
    dt_s: float


def load_planning_model(model_dir: Path):
    """Read the same verified model limits in Pilot and the CUDA worker."""
    metadata = json.loads((model_dir / "metadata.json").read_text())
    if metadata.get("schema_version") != 1:
        raise CuRoboError("unsupported cuRobo model schema")
    for name in ("arm.urdf", "robot.yml"):
        if hashlib.sha256((model_dir / name).read_bytes()).hexdigest() != metadata.get("artifacts", {}).get(name):
            raise CuRoboError(f"planning artifact changed; regenerate the model: {name}")
    joint_names = list(metadata["joint_names"])
    if len(joint_names) != 4 or len(set(joint_names)) != 4:
        raise CuRoboError("planning model must have exactly four independent axes")
    from .transmission import planning_joints
    try:
        planning_joints(model_dir / "arm.urdf", joint_names)
    except ValueError as exc:
        raise CuRoboError(str(exc)) from exc
    bounds = np.asarray(metadata["q_bounds"], dtype=float)
    if bounds.shape != (4, 2) or not np.isfinite(bounds).all():
        raise CuRoboError("invalid planning bounds")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise CuRoboError("planning bounds must have positive spans")
    return metadata, bounds


def hug_entry_samples(start, first, max_step):
    """Validation-only grid for axes that may reach the first target independently."""
    start, first, step = (np.asarray(v, dtype=float) for v in (start, first, max_step))
    if any(v.shape != (4,) or not np.isfinite(v).all() for v in (start, first, step)):
        raise CuRoboError("invalid or nonfinite Robot Hug entry")
    if np.any(step <= 0):
        raise CuRoboError("invalid Robot Hug step limits")
    # Include a midpoint even for sub-step travel. Fixed axes need one value.
    span = abs(first - start)
    counts = np.where(span == 0, 1, 1 + np.maximum(2, np.ceil(span / step)))
    if np.prod(counts) > 20000 - 2001:
        raise CuRoboError("Robot Hug entry exceeds path validation budget")
    axes = [np.linspace(a, b, int(n)) for a, b, n in zip(start, first, counts, strict=True)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 4)
    return grid[:-1]  # The timed path already includes the final grid corner.


class CuRoboPlanner:
    """cuRobo v0.7.8 adapter for EleSim's mechanically coupled four-axis arm.

    Construction and CUDA warmup are explicit; importing Pilot needs no cuRobo.
    Failure never silently falls back to unchecked interpolation.
    """

    _plate_boxes = None

    def __init__(self, model_dir: str | Path, *, world: dict, body_from_plate=None,
                 interpolation_dt: float = 0.05, use_cuda_graph: bool = True) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.metadata, self.bounds = load_planning_model(self.model_dir)
        self.joint_names = list(self.metadata["joint_names"])
        if not isinstance(world, dict):
            raise CuRoboError("world must be a mapping; use {} for an explicitly empty world")
        if not 0.01 <= float(interpolation_dt) <= 0.1:
            raise ValueError("interpolation_dt must be 0.01..0.1 seconds")
        try:
            version = importlib.metadata.version("nvidia-curobo")
        except importlib.metadata.PackageNotFoundError as exc:
            raise CuRoboError("install the documented Jetson cuRobo v0.7.8 environment") from exc
        if version != "0.7.8+elesim.1":
            raise CuRoboError(f"cuRobo 0.7.8+elesim.1 required (run the Jetson setup script), found {version}")
        import torch
        if not torch.cuda.is_available():
            raise CuRoboError("cuRobo requires an NVIDIA CUDA GPU")
        # Graph fallback lazily loads libtorch_cuda_linalg. Detect a mismatched
        # cuSolver before spending minutes initializing collision/IK models.
        try:
            torch.svd(torch.eye(4, device="cuda"), compute_uv=True, some=False)
        except (RuntimeError, OSError) as exc:
            raise CuRoboError(
                "cuRobo CUDA linear algebra unavailable; check PyTorch/cuSolver "
                f"compatibility: {exc}"
            ) from exc
        from curobo.types.base import TensorDeviceType
        from curobo.geom.types import WorldConfig
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
        from curobo.rollout.arm_base import ArmBase, ArmBaseConfig

        self.tensor_args = TensorDeviceType()
        raw = yaml.safe_load((self.model_dir / "robot.yml").read_text())["robot_cfg"]
        raw["kinematics"]["urdf_path"] = str(self.model_dir / "arm.urdf")
        raw["kinematics"]["asset_root_path"] = str(self.model_dir)
        self._plate_boxes = None
        fixed_probe = None
        if body_from_plate is not None and "mounted_collision" in self.metadata:
            from .go2_world import apply_mounted_geometry
            self._plate_boxes, fixed_probe = apply_mounted_geometry(
                raw["kinematics"], self.metadata["mounted_collision"])
        self.robot_config = raw
        collision_spheres = raw["kinematics"]["collision_spheres"]
        attachment = "plate" if self._plate_boxes is None else "housing"
        attachment_count = len(collision_spheres.get(attachment, []))
        sphere_count = sum(map(len, collision_spheres.values()))
        if not 0 < sphere_count < 1024:
            raise CuRoboError("cuRobo v0.7.8 requires 1..1023 collision spheres")
        self._static_world = copy.deepcopy(world)
        self.world = world
        self._world_config = WorldConfig.from_dict(world).get_collision_check_world()
        self._ik_tolerance = None
        self.use_cuda_graph = bool(use_cuda_graph)
        self._lock = threading.RLock()
        self._mounted_checker = None
        if body_from_plate is not None:
            from .go2_world import mounted_checker
            self._mounted_checker = mounted_checker(
                self.tensor_args, self._world_config, body_from_plate, self._plate_boxes,
                fixed_probe if world else None)
        self.motion = MotionGen(MotionGenConfig.load_from_robot_config(
            raw, self._world_config, world_coll_checker=self._mounted_checker,
            tensor_args=self.tensor_args, use_cuda_graph=self.use_cuda_graph,
            collision_cache={"obb": 32, "mesh": 16},
            cspace_threshold=0.0001,
            interpolation_dt=float(interpolation_dt),
        ))
        if self._mounted_checker is not None:
            self._mounted_checker.bind_attachment(
                self.motion.kinematics.kinematics_config, sphere_count, attachment_count)
        # The optimizer samples 32 knots; a zero-clearance self-collision
        # optimum can collide between knots. Give its soft cost 2 mm extra
        # radius per sphere. Keep the model and hard validators unchanged.
        seen_costs = set()
        for solver in (self.motion.js_trajopt_solver,
                       self.motion.finetune_js_trajopt_solver):
            for rollout in solver.get_all_rollout_instances():
                cost = getattr(rollout, "robot_self_collision_cost", None)
                if cost is None or id(cost) in seen_costs:
                    continue
                seen_costs.add(id(cost))
                config = cost.self_collision_kin_config
                cost.self_collision_kin_config = replace(
                    config, offset=config.offset.clone() + 0.002)
        self._order = self._joint_order(self.motion.kinematics.joint_names)
        if not self.motion.kinematics.get_self_collision_config().experimental_kernel:
            raise CuRoboError("parallel self-collision kernel required; reinstall the pinned patched cuRobo")
        # Validation changes batch/horizon shapes. Keep its tensors separate
        # from optimizer/graph-planner buffers captured by CUDA graphs.
        safety = self.motion.rollout_fn
        self._validator = ArmBase(ArmBaseConfig(**{
            field.name: getattr(safety, field.name) for field in fields(ArmBaseConfig)
        }))
        if self._mounted_checker is not None and (
                self.motion.world_coll_checker is not self._mounted_checker
                or self._validator.primitive_collision_constraint.world_coll_checker is not self._mounted_checker):
            raise CuRoboError("mounted world not shared by MotionGen and validator")
        self._ik = None

    @contextmanager
    def at_base(self, world_from_plate):
        # The optional local IK backend shares its cached planner between callers.
        with self._lock:
            self.set_base(world_from_plate)
            yield self

    def set_base(self, world_from_plate):
        """Refresh the floor before each mounted request, including saved trajectories."""
        from curobo.geom.types import WorldConfig
        from .go2_world import floor_world, plate_floor_gap

        if self._mounted_checker is None:
            raise CuRoboError("Go2 body checker missing")
        world = floor_world(self._static_world, world_from_plate)
        if self._plate_boxes is not None and plate_floor_gap(self._plate_boxes, world_from_plate) <= 0:
            raise CuRoboError("fixed plate intersects floor")
        config = WorldConfig.from_dict(world).get_collision_check_world()
        with self._lock:
            # IK, MotionGen and the independent validator share this checker.
            self.motion.update_world(config)
            self.world, self._world_config = world, config

    def warmup(self, *, progress=None) -> None:
        """Exercise only the joint planner and the position IK used by Pilot."""
        import torch
        from curobo.types.state import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

        if progress:
            progress("joint_warmup")
        start = JointState.from_position(
            self.motion.rollout_fn.dynamics_model.retract_config.view(1, -1).clone(),
            joint_names=self.motion.kinematics.joint_names,
        )
        goal = start.clone()
        goal.position[..., self.motion.kinematics.joint_names.index(self.joint_names[1])] += .01
        try:
            self.motion.plan_single_js(
                start.clone(), goal, MotionGenPlanConfig(max_attempts=1, enable_finetune_trajopt=True)
            )
        finally:
            self.motion.rollout_fn.primitive_collision_constraint.enable_cost()
            self.motion.rollout_fn.robot_self_collision_constraint.enable_cost()
        torch.cuda.synchronize()
        print("[pilot] cuRobo joint planner warm", flush=True)
        if progress:
            progress("position_ik_warmup")
        seed = start.position[0].detach().cpu().numpy()[np.argsort(self._order)]
        target = self.forward(seed)["position"]
        self._position_candidates(target, seed=seed, tolerance_m=.001,
                                  target_sphere_center=target, progress=None,
                                  count=_IK_SEEDS, warmup=True)
        torch.cuda.synchronize()
        print("[pilot] cuRobo position IK warm", flush=True)

    def _joint_order(self, names):
        if set(names) != set(self.joint_names) or len(names) != 4:
            raise CuRoboError(f"independent joint mapping mismatch: {names}")
        return [self.joint_names.index(name) for name in names]

    def _q(self, values):
        q = np.asarray(values, dtype=float)
        if q.shape != (4,) or not np.isfinite(q).all():
            raise CuRoboError("q must contain four finite canonical joint values")
        if np.any(q < self.bounds[:, 0] - 1e-7) or np.any(q > self.bounds[:, 1] + 1e-7):
            raise CuRoboError("q exceeds the model's operating limits")
        return q

    def _tensor(self, q, order):
        return self.tensor_args.to_device(np.asarray(q)[order]).reshape(1, 4).contiguous()

    def forward(self, q) -> dict[str, list[float]]:
        """Grasp-frame pose in plate coordinates, suitable for parity checks."""
        q = self._q(q)
        with self._lock:
            state = self._validator.kinematics.get_state(self._tensor(q, self._order))
        return {"position": state.ee_position[0].detach().cpu().tolist(),
                "quaternion_wxyz": state.ee_quaternion[0].detach().cpu().tolist()}

    def _sphere_center_tensor(self, center):
        center = np.asarray(center, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise CuRoboError("target object center must contain three finite coordinates")
        if self._plate_boxes is not None:
            closest = np.clip(center, self._plate_boxes[:, 0], self._plate_boxes[:, 1])
            self._require_target_gap(np.linalg.norm(closest-center, axis=1).min()-_TARGET_OBJECT_RADIUS_M)
        return self.tensor_args.to_device(center).reshape(1, 1, 1, 3)

    @staticmethod
    def _target_gap(spheres, center):
        return ((spheres[..., :3] - center).norm(dim=-1)
                - spheres[..., 3] - _TARGET_OBJECT_RADIUS_M).amin()

    @staticmethod
    def _require_target_gap(minimum):
        if not np.isfinite(minimum) or minimum <= _TARGET_CLEARANCE_MARGIN_M:
            raise CuRoboError(
                "robot body/gripper enters the 20 mm target sphere "
                f"(minimum modeled clearance {minimum * 1000:.1f} mm; "
                f"required {_TARGET_CLEARANCE_MARGIN_M * 1000:.1f} mm)"
            )

    def see_segments(self, starts, goals, artifacts, uncertainty, margin, cover_claw_travel):
        from .see_segment_cuda import SegmentBatch
        if artifacts != self.metadata['artifacts']:
            raise ValueError("SEE model differs from resident model")
        key = tuple(uncertainty), margin, cover_claw_travel
        if key != getattr(self, '_see_model_key', None):
            self._see_segments = SegmentBatch(self.model_dir, uncertainty, margin, cover_claw_travel)
            self._see_model_key = key
        return self._see_segments.certify(starts, goals)

    def validate_configuration(self, q, *, target_sphere_center=None) -> None:
        q = self._q(q)
        self.validate_path(q.reshape(1, 4), target_sphere_center=target_sphere_center)

    def validate_path(self, positions, *, target_sphere_center=None) -> None:
        self._validate_device_collisions(self._ordered_path(positions), target_sphere_center)

    def validate_hug_path(self, positions, *, start, max_step) -> None:
        """Check measured entry and timed targets with the complete claw stroke, without IK."""
        if self._mounted_checker is None or self._plate_boxes is None:
            raise CuRoboError("Robot Hug requires the mounted collision profile")
        if np.shape(positions) != (2001, 4):
            raise CuRoboError("Robot Hug requires 2001 four-axis targets")
        entry = hug_entry_samples(start, positions[0], max_step)
        ordered = self._ordered_path(np.vstack((entry, positions)))
        kin = self.motion.kinematics.kinematics_config
        claws = tuple(kin.get_sphere_index_from_link_name("gripper_claw_" + side)
                      for side in ("left", "right"))
        if any(index.numel() != 98 for index in claws):
            raise CuRoboError("unexpected mounted claw sphere mapping")
        self._validate_device_collisions(ordered, None, claws=claws)

    def _ordered_path(self, positions):
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 4 or not 1 <= len(positions) <= 20000:
            raise CuRoboError("path must have 1..20000 four-axis waypoints")
        if not np.isfinite(positions).all():
            raise CuRoboError("path contains nonfinite joint values")
        if np.any(positions < self.bounds[:, 0] - 1e-7) or np.any(positions > self.bounds[:, 1] + 1e-7):
            raise CuRoboError("path exceeds the model's operating limits")
        return self.tensor_args.to_device(positions[:, self._order]).contiguous()

    def _validate_device_collisions(self, ordered, target_sphere_center, *, claws=None):
        import torch
        from curobo.types.state import JointState

        center = None if target_sphere_center is None else self._sphere_center_tensor(target_sphere_center)
        with self._lock:
            # Check static poses, without the optimizer's derivative costs.
            # Retain only scalar reductions across chunks: cuRobo reuses buffers.
            summaries = []
            if claws is not None:
                offsets = torch.arange(8, dtype=ordered.dtype, device=ordered.device).view(8, 1, 1, 1)
            for chunk in ordered.split(256):
                state = self._validator.compute_kinematics(
                    JointState.from_position(chunk.unsqueeze(0), joint_names=self.motion.kinematics.joint_names))
                spheres = state.robot_spheres
                if claws is not None:
                    # Keep time separate from the claw intervals for swept world queries.
                    spheres = spheres.repeat(8, 1, 1, 1)
                    _place_hug_envelopes(spheres, *claws, offsets)
                world = self._validator.primitive_collision_constraint.forward(spheres, env_query_idx=None)
                self_cost = self._validator.robot_self_collision_constraint.forward(spheres)
                # Zero alone is admissible. abs().amax() retains NaN, infinity and either sign.
                summary = [world.abs().amax(), self_cost.abs().amax()]
                if center is not None:
                    summary.append(self._target_gap(spheres, center))
                summaries.append(torch.stack(summary))
            checks = torch.stack(summaries).detach().cpu().numpy()
        for row in checks:
            if center is not None:
                self._require_target_gap(float(row[2]))
            if np.any(row[:2] != 0):
                raise CuRoboError(f"configuration violates joint or collision constraints: "
                                  f"world={row[0]}, self_collision={row[1]}")

    def plan_joint(self, start, goal, *, target_sphere_center=None) -> JointTrajectory:
        from curobo.types.state import JointState
        from curobo.geom.types import WorldConfig
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

        left, right = self._q(start), self._q(goal)
        self.validate_configuration(left, target_sphere_center=target_sphere_center)
        self.validate_configuration(right, target_sphere_center=target_sphere_center)
        names = self.motion.kinematics.joint_names
        start_state = JointState.from_position(self._tensor(left, self._order), joint_names=names)
        goal_state = JointState.from_position(self._tensor(right, self._order), joint_names=names)
        with self._lock:
            target_world = None
            if target_sphere_center is not None:
                target_world = WorldConfig.from_dict(
                    _world_with_target_sphere(self.world, target_sphere_center)
                ).get_collision_check_world()
            try:
                if target_world is not None:
                    self.motion.update_world(target_world)
                # Both endpoints were independently checked above. The legacy
                # duplicate check can include optimizer state/derivative costs.
                # v0.7.8 otherwise defaults to a 10 s query budget, which
                # includes first-query CUDA setup and can expire before the
                # graph-seeded retries. Leave room inside the worker's 180 s
                # stage watchdog for the independent path checks below.
                started = time.monotonic()
                result = self.motion.plan_single_js(
                    start_state, goal_state,
                    MotionGenPlanConfig(max_attempts=12, timeout=120.0,
                                        enable_graph_attempt=2,
                                        check_start_validity=False),
                )
                elapsed = time.monotonic() - started
            finally:
                self.motion.rollout_fn.primitive_collision_constraint.enable_cost()
                self.motion.rollout_fn.robot_self_collision_constraint.enable_cost()
                if target_world is not None:
                    self.motion.update_world(self._world_config)
        details = {
            "status": str(result.status),
            "success": bool(result.success.item()),
            # v0.7.8 records the zero-based last attempt index.
            "attempts": int(result.attempts) + 1,
            "valid_query": bool(result.valid_query),
            "used_graph": bool(result.used_graph),
            "wall_s": round(elapsed, 3),
            "graph_s": round(float(result.graph_time), 3),
            "trajopt_s": round(float(result.trajopt_time), 3),
            "finetune_s": round(float(result.finetune_time), 3),
            "budget_s": 120.0,
        }
        print("[curobo-path] " + json.dumps(details, sort_keys=True), flush=True)
        if not details["success"]:
            raise CuRoboError("cuRobo planning failed: " + json.dumps(details, sort_keys=True))
        plan = result.get_interpolated_plan()
        positions = self._checked_plan_positions(plan, target_sphere_center)
        if not np.allclose(positions[0], left, atol=1e-4) or not np.allclose(positions[-1], right, atol=1e-3):
            raise CuRoboError("trajectory endpoints do not match the request")
        dt = float(result.interpolation_dt)
        if not np.isfinite(dt) or dt <= 0:
            raise CuRoboError("invalid trajectory timing")
        velocity = np.abs(np.diff(positions, axis=0)) / dt
        if np.any(velocity > np.asarray(self.metadata["max_velocity"]) * 1.05 + 1e-5):
            raise CuRoboError("trajectory exceeds configured Robot velocity limits")
        return JointTrajectory(tuple(tuple(map(float, q)) for q in positions), dt)

    def _checked_plan_positions(self, plan, target_sphere_center):
        import torch
        names = list(plan.joint_names)
        if len(names) != 4 or set(names) != set(self.joint_names):
            raise CuRoboError("trajectory joint names do not match the four-axis model")
        path = plan.position.detach()
        if path.ndim != 2 or path.shape[1] != 4 or not 2 <= len(path) <= 20000:
            raise CuRoboError("invalid or oversized trajectory")
        canonical = path if names == list(self.joint_names) else path[:, [names.index(j) for j in self.joint_names]]
        # Compare in float64, matching the CPU validator at the 1e-7 limit boundary.
        precise = canonical.double()
        bounds = torch.as_tensor(self.bounds, device=path.device, dtype=torch.float64)
        if not bool((precise.isfinite() & (precise >= bounds[:, 0] - 1e-7)
                     & (precise <= bounds[:, 1] + 1e-7)).all().item()):
            raise CuRoboError("path contains nonfinite joint values or exceeds the model's operating limits")
        validator_names = list(self.motion.kinematics.joint_names)
        ordered = path if names == validator_names else path[:, [names.index(j) for j in validator_names]]
        self._validate_device_collisions(ordered.contiguous(), target_sphere_center)
        return canonical.cpu().numpy()

    def plan_to_target(self, start, object_center, *, direction=None, progress=None):
        """Place the open-claw grasp centre at the 20 mm object's centre.

        The grasp frame occupies the empty space between the claws. The object
        remains an obstacle for every robot collision sphere, including both
        claws, throughout IK, joint planning and resampled path validation.
        """
        center = np.asarray(object_center, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise CuRoboError("target object center must contain three finite coordinates")
        start = self._q(start)
        self.validate_configuration(start, target_sphere_center=center)
        if direction is None:
            goals = [self.solve_position(center, seed=start, tolerance_m=0.001,
                                         target_sphere_center=center, progress=progress)]
        else:
            candidates = self._position_candidates(
                center, seed=start, tolerance_m=0.001, target_sphere_center=center,
                progress=progress, count=_IK_SEEDS)
            goals = self._direction_goals(candidates, center, direction)

        for index, goal in enumerate(goals):
            if progress is not None:
                progress("Planning collision-checked joint path" if not index
                         else "Retrying position-first path")
            try:
                self.validate_configuration(goal, target_sphere_center=center)
                if not self._within_target(goal, center, 0.001):
                    raise CuRoboError("planned grasp centre does not reach the target object centre")
                trajectory = self.plan_joint(start, goal, target_sphere_center=center)
                if not self._within_target(trajectory.positions[-1], center, 0.001):
                    raise CuRoboError("trajectory endpoint does not place the target between the claws")
                return tuple(map(float, goal)), trajectory, tuple(map(float, center))
            except CuRoboError:
                if index + 1 == len(goals):
                    raise

    def _within_target(self, q, target, tolerance_m):
        return np.linalg.norm(np.asarray(self.forward(q)["position"]) - target) <= tolerance_m

    def _direction_goals(self, candidates, center, direction):
        """Prefer the best approach, retaining cuRobo's first valid goal for a bounded retry."""
        ranked = []
        for q in candidates:
            try:
                pose = self.forward(q)
            except CuRoboError:
                continue
            error = np.linalg.norm(np.asarray(pose["position"]) - center)
            if not np.isfinite(error) or error > 0.001:
                continue
            # The generated elesim_grasp frame includes approach_rot_tip.
            w, x, y, z = pose["quaternion_wxyz"]
            approach = Rotation.from_quat([x, y, z, w]).apply([0., 0., -1.])
            ranked.append((float(approach @ direction), q))
        if not ranked:
            raise CuRoboError("no cuRobo candidate within 1 mm of target")
        # Preserve solver order as the tie-breaker and the position-only fallback.
        first = best = None
        best_score = -np.inf
        for score, q in ranked:
            if score <= best_score:
                continue
            try:
                self.validate_configuration(q, target_sphere_center=center)
            except CuRoboError:
                continue
            if first is None:
                first = q
            best, best_score = q, score
        if best is None:
            raise CuRoboError("no collision-free cuRobo candidate within 1 mm of target")
        return [best] if best is first else [best, first]

    def solve_position(self, target_base, *, seed, tolerance_m: float = 0.001,
                       target_sphere_center=None, progress=None):
        candidates = self._position_candidates(
            target_base, seed=seed, tolerance_m=tolerance_m, target_sphere_center=target_sphere_center,
            progress=progress, count=1)
        answer = self._q(candidates[0])
        if not self._within_target(answer, np.asarray(target_base), tolerance_m):
            raise CuRoboError("IK result failed independent position tolerance check")
        return tuple(map(float, answer))

    def _position_candidates(self, target_base, *, seed, tolerance_m, target_sphere_center,
                             progress, count, warmup=False):
        from curobo.rollout.cost.pose_cost import PoseCostMetric
        from curobo.types.math import Pose
        from curobo.geom.types import WorldConfig
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

        target = np.asarray(target_base, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise CuRoboError("target must contain three finite plate-frame coordinates")
        if not np.isfinite(tolerance_m) or not 1e-5 <= tolerance_m <= 0.02:
            raise ValueError("IK tolerance must be 0.00001..0.02 metres")
        q = self._q(seed)
        with self._lock:
            if self._ik is None or self._ik_tolerance != tolerance_m:
                if progress is not None:
                    progress("Initializing CUDA position IK solver")
                self._ik = IKSolver(IKSolverConfig.load_from_robot_config(
                    self.robot_config, self._world_config, tensor_args=self.tensor_args,
                    world_coll_checker=self._mounted_checker,
                    use_cuda_graph=self.use_cuda_graph, num_seeds=_IK_SEEDS, position_threshold=tolerance_m,
                    collision_cache={"obb": 32, "mesh": 16},
                    high_precision=tolerance_m < 0.001,
                ))
                if self._mounted_checker is not None and self._ik.world_coll_checker is not self._mounted_checker:
                    self._ik = None
                    raise CuRoboError("mounted world not shared by IK")
                self._ik.update_pose_cost_metric(PoseCostMetric(
                    reach_partial_pose=True,
                    reach_vec_weight=self.tensor_args.to_device([0, 0, 0, 1, 1, 1]),
                ))
                self._ik_tolerance = tolerance_m
            order = self._joint_order(self._ik.joint_names)
            if progress is not None:
                progress("Solving position IK")
            target_world = None if target_sphere_center is None else WorldConfig.from_dict(
                _world_with_target_sphere(self.world, target_sphere_center)).get_collision_check_world()
            try:
                if target_world is not None:
                    self._ik.update_world(target_world)
                result = self._ik.solve_single(Pose(
                    position=self.tensor_args.to_device(target).reshape(1, 3),
                    quaternion=self.tensor_args.to_device([1., 0., 0., 0.]).reshape(1, 4)),
                    return_seeds=count, retract_config=self._tensor(q, order),
                    seed_config=self._tensor(q, order).unsqueeze(0))
            finally:
                if target_world is not None:
                    self._ik.update_world(self._world_config)
            success = result.success.reshape(-1).detach().cpu().numpy().astype(bool)
            solutions = result.solution.reshape(-1, 4).detach().cpu().numpy()
            # A user-defined world can obstruct the synthetic retract pose.
            if not warmup and not success.any():
                raise CuRoboError("cuRobo position IK failed")
            return solutions[success][:, np.argsort(order)]


def main() -> None:
    """Offline planning entrypoint. No DDS or hardware modules are initialized."""
    import argparse
    from dataclasses import asdict
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--world", type=Path, required=True,
                        help="cuRobo world YAML in the plate frame; use {} for explicitly empty world")
    parser.add_argument("--start", type=float, nargs=4, required=True)
    parser.add_argument("--goal", type=float, nargs=4)
    parser.add_argument("--target", type=float, nargs=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.goal is not None and args.target is not None:
        parser.error("choose --goal or --target")
    planner = CuRoboPlanner(args.model, world=yaml.safe_load(args.world.read_text()))
    goal = args.goal
    if args.target is not None:
        goal, trajectory, goal_xyz = planner.plan_to_target(args.start, args.target)
    else:
        trajectory = None
    result = {"schema_version": 2, "frame": "plate", "units": ["m", "rad", "rad", "rad"],
              "joint_names": planner.joint_names,
              "model_sha256": hashlib.sha256((planner.model_dir / "metadata.json").read_bytes()).hexdigest(),
              "start_fk": planner.forward(args.start)}
    if args.target is not None:
        result["object_center_xyz"] = args.target
        result["goal_xyz"] = goal_xyz
        result["trajectory"] = asdict(trajectory)
    elif goal is not None:
        result["trajectory"] = asdict(planner.plan_joint(args.start, goal))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
