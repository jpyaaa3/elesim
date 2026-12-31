#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
import threading
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
import xml.etree.ElementTree as ET
from elesim_sim.shutdown import graceful_sigterm


from elesim_sim.cache import (
    prepare_runtime_cache,
    _ensure_genesis_cache_dir,
    _new_private_cache_root,
    _prepare_cache_dir,
    _warn_cache_fallback,
)

prepare_runtime_cache()

import numpy as np
from scipy.spatial.transform import Rotation as Rot
import genesis as gs
from genesis.utils import geom as gs_geom

import elesim_protocol.messages as proto
from elesim_sim.config import (
    ArmMappingConfig,
    Go2LocomotionConfig,
    JointLimit,
    SimConfig,
    SimParam,
    SpawnConfig,
    UrdfExportConfig,
    load_app_config,
)
from elesim_sim.robot.go2.locomotion import Go2Command
from elesim_sim.robot.go2.locomotion.controller import RaibertTrotController
from elesim_sim.robot.go2.locomotion.kinematics import (
    GO2_LEG_JOINTS,
    GO2_STAND_Q,
    Go2KinematicsModel,
)
from elesim_sim.config.defaults import build_mapping_config
from elesim_sim.config.schema import gpu_physics, static_physics_arrays
from elesim_sim.robot.arm.rates import command_rates
from elesim_sim.core.runtime_urdf import select_runtime_urdf
from elesim_protocol.tracing import configure_tracing, shutdown_tracing, span
from elesim_sim.media import FrameDispatchWorker
from elesim_sim.simulation.operator_control import SimulationOperatorController
from elesim_sim.simulation.ik_marker import IkTargetMarker
from elesim_sim.simulation.arm_ghost import ArmGhost, sample_preview
from elesim_sim.simulation.robot_colors import apply_robot_colors
from elesim_sim.simulation.mock_objects import MockObjectCatalog, cylinder_radius, resolve_mock_object_catalog_root
from elesim_sim.simulation.mock_object_state import MockObjectState
from elesim_sim.simulation.genesis.utils import to_numpy_1d_copy as _to_numpy_1d
from elesim_sim.simulation.genesis.source_cache import build_physics_scene
from elesim_sim.simulation.arm_projection import ArmProjection
from elesim_sim.vision.sim_camera.scene_snapshot import SceneCameraSnapshots
from elesim_sim.vision.sim_camera.async_worker import (
    CameraRenderSpec,
    CameraRenderWorker,
    CameraStateSnapshot,
    movable_urdf_joint_names,
)


_REPO_ROOT = Path(__file__).resolve().parents[1]


GO2_STAND_DOWN_Q: Dict[str, float] = {
    "FL_hip_joint": 0.10,
    "FL_thigh_joint": 1.35,
    "FL_calf_joint": -2.55,
    "FR_hip_joint": -0.10,
    "FR_thigh_joint": 1.35,
    "FR_calf_joint": -2.55,
    "RL_hip_joint": 0.10,
    "RL_thigh_joint": 1.35,
    "RL_calf_joint": -2.55,
    "RR_hip_joint": -0.10,
    "RR_thigh_joint": 1.35,
    "RR_calf_joint": -2.55,
}


@dataclass
class _Go2PostureTransition:
    pose: str
    elapsed_s: float
    duration_s: float
    start_pos: np.ndarray
    target_pos: np.ndarray
    start_quat: np.ndarray
    target_quat: np.ndarray
    start_q: np.ndarray
    target_q: np.ndarray
    kp: float
    kv: float
    hold_after: str = ""


def _advance_capture_deadline(previous: float, current: float, period: float) -> float:
    """Advance a simulation-time camera deadline without accumulating backlog."""

    deadline = max(0.0, float(previous))
    now = max(0.0, float(current))
    interval = max(1e-9, float(period))
    if deadline > now + 1e-9:
        return deadline
    # Match the camera due check's tolerance. A deadline a rounding error
    # ahead of now is already due; it must still advance by at least one slot.
    missed = max(1, int((now - deadline + 1e-9) // interval) + 1)
    return deadline + missed * interval


def _camera_publish_due(
    *,
    last_wall_s: float,
    next_sim_s: float,
    max_hz: float,
    sim_time_s: Optional[float],
    force: bool,
    request_wall_s: Optional[float] = None,
) -> tuple[bool, float, float]:
    """Apply the wall/simulation camera cadence shared by both streams."""

    period = 1.0 / max(1.0, float(max_hz))
    now_mono = time.monotonic() if request_wall_s is None else request_wall_s
    blocked = last_wall_s > 0.0 and now_mono < float(last_wall_s) + period
    if not force and sim_time_s is not None:
        blocked = blocked or float(sim_time_s) + 1e-9 < float(next_sim_s)
    return not blocked, period, now_mono


class PerfLogger:
    _BASE_NAMES = (
        "loop",
        "poll",
        "go2",
        "command",
        "markers",
        "tip_readback",
        "feedback",
        "physics",
        "observer_pre",
        "camera",
        "pacing",
        "status",
    )
    _GO2_DETAIL_NAMES = (
        "go2_bridge_sync",
        "go2_mpc_prepare",
        "go2_mpc_solve",
        "go2_mpc_post",
        "go2_mpc_torque",
        "go2_metrics",
    )
    _GO2_DETAIL_ALIASES = {"go2_pympc_solve": "go2_mpc_solve"}
    _CAMERA_DETAIL_NAMES = (
        "camera_render",
        "camera_rgb_convert",
        "camera_depth_convert",
        "camera_rgb_resize",
        "camera_depth_resize",
        "camera_rgb_transfer",
        "camera_depth_transfer",
        "camera_pose",
    )
    _FIELDS = (
        "wall_time_s",
        "samples",
        "fps",
        "loop_hz",
        "step_hz",
        "sim_realtime_factor",
        "steps",
        "skipped_steps",
        "process_cpu_pct",
        "loop_avg_ms",
        "loop_max_ms",
        "poll_avg_ms",
        "poll_max_ms",
        "go2_avg_ms",
        "go2_max_ms",
        "command_avg_ms",
        "command_max_ms",
        "markers_avg_ms",
        "markers_max_ms",
        "tip_readback_avg_ms",
        "tip_readback_max_ms",
        "feedback_avg_ms",
        "feedback_max_ms",
        "physics_avg_ms",
        "physics_max_ms",
        "camera_avg_ms",
        "camera_max_ms",
        "pacing_avg_ms",
        "pacing_max_ms",
        "status_avg_ms",
        "status_max_ms",
        "camera_render_avg_ms",
        "camera_render_max_ms",
        "camera_rgb_convert_avg_ms",
        "camera_rgb_convert_max_ms",
        "camera_depth_convert_avg_ms",
        "camera_depth_convert_max_ms",
        "camera_rgb_resize_avg_ms",
        "camera_rgb_resize_max_ms",
        "camera_depth_resize_avg_ms",
        "camera_depth_resize_max_ms",
        "camera_rgb_transfer_avg_ms",
        "camera_rgb_transfer_max_ms",
        "camera_depth_transfer_avg_ms",
        "camera_depth_transfer_max_ms",
        "camera_pose_avg_ms",
        "camera_pose_max_ms",
        "go2_bridge_sync_avg_ms",
        "go2_bridge_sync_max_ms",
        "go2_mpc_prepare_avg_ms",
        "go2_mpc_prepare_max_ms",
        "go2_mpc_solve_avg_ms",
        "go2_mpc_solve_max_ms",
        "go2_mpc_post_avg_ms",
        "go2_mpc_post_max_ms",
        "go2_mpc_torque_avg_ms",
        "go2_mpc_torque_max_ms",
        "go2_metrics_avg_ms",
        "go2_metrics_max_ms",
    )

    # Nested elapsed times share their parent's wall time. Counts permit
    # converting a per-capture average to its contribution per physics step.
    _SCENE_DETAIL_NAMES = (
        "observer_snapshot", "hand_eye_snapshot", "standing_or_walk_control",
        "genesis_step", "contact_capture",
    )
    _FIELDS += ("observer_pre_avg_ms", "observer_pre_max_ms") + tuple(
        f"{name}_{suffix}" for name in _SCENE_DETAIL_NAMES
        for suffix in ("avg_ms", "max_ms", "events")
    )

    def __init__(self, *, enabled: bool, interval_s: float = 2.0, log_path: str = "") -> None:
        self.enabled = bool(enabled)
        self.interval_s = max(0.25, float(interval_s))
        self._last_report_t = time.perf_counter()
        self._last_process_cpu_t = time.process_time()
        self._count = 0
        self._steps = 0
        self._skipped_steps = 0
        self._simulated_s = 0.0
        self._sum: dict[str, float] = {}
        self._max: dict[str, float] = {}
        self._events: dict[str, int] = {}
        self._t0 = self._last_report_t
        self._started_wall = time.time()
        self._log_file = None
        self._writer: Optional[csv.DictWriter] = None
        if self.enabled:
            path = self._resolve_log_path(log_path)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                self._log_file = open(path, "w", newline="", encoding="utf-8")
                self._writer = csv.DictWriter(self._log_file, fieldnames=list(self._FIELDS))
                self._writer.writeheader()
                print(f"[perf] logging to {path}")

    @staticmethod
    def _resolve_log_path(raw: str) -> Optional[Path]:
        value = str(raw or "").strip()
        if not value:
            # Empty means periodic stdout metrics only. Runtime images may
            # have a read-only working directory, so CSV output requires an
            # explicit installer-mounted writable path.
            return None
        path = Path(value).expanduser()
        if path.is_dir() or value.endswith(("/", os.sep)):
            stamp = time.strftime("sim_perf_%Y%m%d_%H%M%S.csv")
            path = path / stamp
        return path

    def reset_loop(self) -> None:
        if self.enabled:
            self._t0 = time.perf_counter()

    def section(self, name: str, t0: float) -> None:
        if not self.enabled:
            return
        dt = time.perf_counter() - float(t0)
        self._record(str(name), dt)

    def observe(self, name: str, duration_s: float) -> None:
        """Record a sub-stage measured outside the main loop section.

        Camera conversion intentionally calls this tiny callback so the
        conversion module does not depend on the runtime logger. Controller
        aliases share the existing CSV fields; unknown names are ignored to
        keep an optional metric from corrupting the fixed schema.
        """

        if not self.enabled:
            return
        key = str(name).strip().replace(".", "_")
        key = self._GO2_DETAIL_ALIASES.get(key, key)
        if key not in self._CAMERA_DETAIL_NAMES and key not in self._GO2_DETAIL_NAMES:
            if not key.startswith(("camera_", "go2_")):
                key = f"camera_{key}"
        if key not in self._CAMERA_DETAIL_NAMES and key not in self._GO2_DETAIL_NAMES:
            return
        self._record(key, max(0.0, float(duration_s)))

    def _record(self, name: str, duration_s: float) -> None:
        self._sum[name] = self._sum.get(name, 0.0) + float(duration_s)
        self._max[name] = max(self._max.get(name, 0.0), float(duration_s))
        self._events[name] = self._events.get(name, 0) + 1

    def mark_step(self, did_step: bool, sim_dt_s: float) -> None:
        """Count actual physics advances separately from outer-loop samples."""

        if not self.enabled:
            return
        if did_step:
            self._steps += 1
            self._simulated_s += max(0.0, float(sim_dt_s))
        else:
            self._skipped_steps += 1

    def report_if_due(self) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        loop_dt = now - self._t0
        self._count += 1
        self._record("loop", loop_dt)
        elapsed = now - self._last_report_t
        if elapsed < self.interval_s:
            return
        count = max(1, self._count)
        loop_hz = count / max(1e-9, elapsed)
        step_hz = self._steps / max(1e-9, elapsed)
        sim_realtime_factor = self._simulated_s / max(1e-9, elapsed)
        process_cpu_elapsed = max(0.0, time.process_time() - self._last_process_cpu_t)
        process_cpu_pct = 100.0 * process_cpu_elapsed / max(1e-9, elapsed)
        row = {
            "wall_time_s": time.time() - self._started_wall,
            "samples": count,
            "fps": loop_hz,
            "loop_hz": loop_hz,
            "step_hz": step_hz,
            "sim_realtime_factor": sim_realtime_factor,
            "steps": self._steps,
            "skipped_steps": self._skipped_steps,
            "process_cpu_pct": process_cpu_pct,
        }
        parts = [
            f"loop_hz={loop_hz:.1f}",
            f"step_hz={step_hz:.1f}",
            f"rtf={sim_realtime_factor:.3f}",
            f"steps={self._steps}",
            f"skipped={self._skipped_steps}",
            f"cpu={process_cpu_pct:.1f}%",
        ]
        for name in (*self._BASE_NAMES, *self._CAMERA_DETAIL_NAMES, *self._GO2_DETAIL_NAMES, *self._SCENE_DETAIL_NAMES):
            event_count = max(1, self._events.get(name, 0))
            avg_ms = 1000.0 * self._sum.get(name, 0.0) / event_count
            max_ms = 1000.0 * self._max.get(name, 0.0)
            row[f"{name}_avg_ms"] = avg_ms
            row[f"{name}_max_ms"] = max_ms
            if name in self._SCENE_DETAIL_NAMES:
                row[f"{name}_events"] = self._events.get(name, 0)
            if name not in self._sum:
                continue
            parts.append(f"{name}={avg_ms:.2f}/{max_ms:.2f}ms[n={event_count}]")
        print("[perf] " + " ".join(parts))
        if self._writer is not None:
            self._writer.writerow(row)
            if self._log_file is not None:
                self._log_file.flush()
        self._last_report_t = now
        self._last_process_cpu_t = time.process_time()
        self._count = 0
        self._steps = 0
        self._skipped_steps = 0
        self._simulated_s = 0.0
        self._sum.clear()
        self._max.clear()
        self._events.clear()

    def close(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None


def _as_single_dof_index(raw_idx) -> int:
    if isinstance(raw_idx, (list, tuple, np.ndarray)):
        arr = np.array(raw_idx).reshape(-1)
        if arr.size <= 0:
            raise ValueError("empty dof index list")
        return int(arr[0])
    return int(raw_idx)


def _rot_from_wxyz(q_wxyz) -> Rot:
    q = np.asarray(q_wxyz, dtype=float).reshape(4)
    return Rot.from_quat([float(q[1]), float(q[2]), float(q[3]), float(q[0])])


def _world_offset(
    pos: Tuple[float, float, float],
    euler_deg: Tuple[float, float, float],
    local_offset: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    world_off = Rot.from_euler("xyz", np.asarray(euler_deg, dtype=float), degrees=True).apply(local_offset)
    return (
        float(pos[0] + world_off[0]),
        float(pos[1] + world_off[1]),
        float(pos[2] + world_off[2]),
    )


class Go2Locomotion:
    """GO2 locomotion adapter (Raibert, convex MPC, PyMPC, or host mirror)."""

    def __init__(
        self,
        entity,
        *,
        dt: float,
        config: Go2LocomotionConfig,
        arm_entity=None,
        arm_link_names: set[str] | None = None,
        metrics=None,
        command_source: str = "teleop",
        go2_urdf_path: str | os.PathLike[str] | None = None,
        timing_sink: Optional[Any] = None,
        optimizer_factory: Callable[[], object] | None = None,
    ):
        self._metrics = metrics
        self._arm_q: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._mirror = bool(config.mirror_from_host)
        self._entity = entity
        self._kin = Go2KinematicsModel.from_entity(entity)
        self._leg_dof_idxs = list(self._kin.all_leg_dof_idx)
        self._spawn_pos = self._read_entity_pos()
        self._spawn_quat = self._read_entity_quat()
        # Camera snapshots must not read the GPU-backed Genesis state on the
        # camera deadline.  These mirrors are updated by the existing control
        # path (or by the host-pose input) and are consumed by SimScene as a
        # cheap visual-state source.
        self._camera_root_pos = self._spawn_pos.copy()
        self._camera_root_quat = self._spawn_quat.copy()
        self._camera_leg_q = np.asarray(self._kin.ready_q, dtype=float).reshape(-1).copy()
        self._posture_dt = float(dt)
        self._posture_hold: str = ""
        self._posture_transition: Optional[_Go2PostureTransition] = None
        self._obstacles_avoid_enabled: bool = False
        self._home_gait = None
        self._gait_moving = False
        self._flat_cts = None
        self._control_dt = dt
        self._configured_flat_cts = bool(getattr(config, "flat_cts_policy_path", ""))
        self._controller = None
        if self._mirror:
            self._last_mirror_pos: Optional[tuple[float, float, float]] = None
            self._last_mirror_rpy: Optional[tuple[float, float, float]] = None
            self._last_mirror_leg_q: Optional[tuple[float, ...]] = None
            self._init_mirror_kinematic()
            return

        mode = str(config.mode).strip().lower()
        if mode in {"convex_mpc", "pympc"}:
            from elesim_sim.robot.go2.mpc.config import Go2MpcConfig

            mpc_cfg = Go2MpcConfig(
                gait_hz=float(config.gait_hz),
                gait_duty=float(config.gait_duty),
                z_pos_des_m=float(config.z_pos_des_m),
                mpc_steps_per_gait=int(config.mpc_steps_per_gait),
                command_idle_threshold=float(config.command_idle_threshold),
                torque_safety_scale=float(config.torque_safety_scale),
                leg_kv_damping=float(config.mpc_leg_kv_damping),
                stand_kp=float(config.leg_kp),
                stand_kv=float(config.leg_kv),
                ctrl_hz=float(config.mpc_ctrl_hz),
                solver_backend=config.mpc_solver_backend,
                gpu_samples=config.mpc_gpu_samples,
                gpu_iterations=config.mpc_gpu_iterations,
                gpu_seed=config.mpc_gpu_seed,
                command_ramp_s=float(config.mpc_command_ramp_s),
                command_accel_mps2=float(config.mpc_command_accel_mps2),
                command_yaw_accel_radps2=float(config.mpc_command_yaw_accel_radps2),
                stop_dwell_s=float(config.mpc_stop_dwell_s),
                pose_transition_s=float(config.mpc_pose_transition_s),
                torque_ramp_s=float(config.mpc_torque_ramp_s),
                torque_warmup_s=float(config.mpc_torque_warmup_s),
                ready_pose_s=float(config.mpc_ready_pose_s),
                ready_kp=float(config.mpc_ready_kp),
                ready_kv=float(config.mpc_ready_kv),
                aux_kp=float(config.mpc_aux_kp),
                aux_kv=float(config.mpc_aux_kv),
                tau_filter_alpha=float(config.mpc_tau_filter_alpha),
                force_filter_alpha=float(config.mpc_force_filter_alpha),
                physical_friction=float(config.mpc_physical_friction),
                optimization_friction=float(config.mpc_optimization_friction),
                fz_max_n=float(config.mpc_fz_max_n),
                joint_armature=float(config.mpc_joint_armature),
                joint_damping=float(config.mpc_joint_damping),
                joint_frictionloss=float(config.mpc_joint_frictionloss),
                foot_placement_scale=float(config.mpc_foot_placement_scale),
                payload_enable=bool(config.mpc_payload_enable),
                payload_mass_kg=float(config.mpc_payload_mass_kg),
                pitch_trim_gain_x_forward=float(config.mpc_pitch_trim_gain_x_forward),
                pitch_trim_gain_x_backward=float(config.mpc_pitch_trim_gain_x_backward),
                pitch_trim_gain_z=float(config.mpc_pitch_trim_gain_z),
                pitch_trim_z_ref_m=float(config.mpc_pitch_trim_z_ref_m),
                pitch_trim_max_rad=float(config.mpc_pitch_trim_max_rad),
            )
            if mode == "pympc":
                from elesim_sim.robot.go2.pympc_controller import PyMpcGenesisController

                controller_type = PyMpcGenesisController
            else:
                from elesim_sim.robot.go2.mpc.controller import ConvexMpcGenesisController

                controller_type = ConvexMpcGenesisController
            self._controller = controller_type(
                entity,
                dt=float(dt),
                config=mpc_cfg,
                arm_entity=arm_entity,
                arm_link_names=arm_link_names,
                metrics=metrics,
                command_source=str(command_source),
                go2_urdf_path=go2_urdf_path,
                timing_sink=timing_sink,
                **({"solver_factory": optimizer_factory} if optimizer_factory is not None else {}),
            )
        else:
            self._controller = RaibertTrotController(entity, dt=float(dt), config=config)
        if self._configured_flat_cts:
            self.enable_flat_cts(config.flat_cts_policy_path)
            self.allow_flat_travel(True)
        # The controller has just installed its initial leg pose.  Seed the
        # renderer mirror once; subsequent camera submissions never perform a
        # Genesis readback.
        self._camera_leg_q = self._read_leg_q()

    def enable_flat_cts(self, path):
        """Install the optional actor. The caller must explicitly authorize flat travel."""
        from elesim_sim.robot.go2.flat_cts import FlatCts
        if self._mirror or not hasattr(self._controller, 'resume_from_external_gait'):
            raise ValueError('flat CTS requires local PyMPC')
        self._flat_cts = FlatCts(path, self._control_dt)

    def allow_flat_travel(self, allowed):
        if self._flat_cts is None:
            raise RuntimeError('flat CTS was not loaded')
        self._flat_cts.enabled = bool(allowed)

    def rebind_entity(self, entity, arm_entity) -> None:
        cts = self._flat_cts
        gait = getattr(self, '_home_gait', None)
        was_external = bool((cts and (cts.active or cts.landing)) or (gait and gait.phase in ('entry','travel','brake','landing')))
        from elesim_sim.robot.go2.mpc.rebind import rebind_controller

        kin = Go2KinematicsModel.from_entity(entity)
        if list(kin.all_leg_dof_idx) != self._leg_dof_idxs:
            raise ValueError("scene rebuild changed GO2 joint topology")
        self._entity, self._kin = entity, kin
        if self._controller is not None:
            rebind_controller(self._controller, entity, arm_entity)
            if cts is not None:
                cts.clear()
                cts.enabled = self._configured_flat_cts
            if was_external:
                self._controller.resume_from_external_gait()
                if cts:
                    cts.landing = True
            if gait:
                gait.rebind(entity)
                if was_external:
                    gait.phase = 'landing'
        elif self._mirror:
            self._last_mirror_pos = self._last_mirror_rpy = self._last_mirror_leg_q = None
        self._camera_root_pos = self._read_entity_pos()
        self._camera_root_quat = self._read_entity_quat()
        self._camera_leg_q = self._read_leg_q()

    def _read_entity_pos(self) -> np.ndarray:
        try:
            return _to_numpy_1d(self._entity.get_pos())[:3].astype(float).copy()
        except Exception:
            return np.array([0.0, 0.0, 0.32], dtype=float)

    def _read_entity_quat(self) -> np.ndarray:
        try:
            q = _to_numpy_1d(self._entity.get_quat())[:4].astype(float).copy()
            if float(np.linalg.norm(q)) > 1e-9:
                return q
        except Exception:
            pass
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    @property
    def leg_dof_indices(self):
        return tuple(self._leg_dof_idxs)

    def _read_leg_q(self) -> np.ndarray:
        if len(self._leg_dof_idxs) <= 0:
            return np.asarray(self._kin.stand_q, dtype=float).reshape(-1).copy()
        try:
            q = _to_numpy_1d(self._entity.get_dofs_position(dofs_idx_local=self._leg_dof_idxs)).astype(float)
            if q.size == len(self._leg_dof_idxs):
                self._camera_leg_q = q.copy()
                return q.copy()
        except Exception:
            pass
        fallback = np.asarray(self._kin.stand_q, dtype=float).reshape(-1).copy()
        self._camera_leg_q = fallback.copy()
        return fallback

    def _normalized_quat(self, quat_wxyz: np.ndarray) -> np.ndarray:
        q = np.asarray(quat_wxyz, dtype=float).reshape(4)
        norm = float(np.linalg.norm(q))
        if norm <= 1e-9:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        return q / norm

    def _interp_quat(self, q0_wxyz: np.ndarray, q1_wxyz: np.ndarray, alpha: float) -> np.ndarray:
        q0 = self._normalized_quat(q0_wxyz)
        q1 = self._normalized_quat(q1_wxyz)
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1
        a = float(np.clip(alpha, 0.0, 1.0))
        return self._normalized_quat((1.0 - a) * q0 + a * q1)

    def _pose_array(self, pose: Dict[str, float]) -> np.ndarray:
        values: list[float] = []
        for joint_name in GO2_STAND_Q.keys():
            try:
                joint = self._entity.get_joint(str(joint_name))
                raw_idxs = joint.dofs_idx_local
            except Exception:
                raw_idxs = None
            if raw_idxs is None:
                continue
            for _idx in np.asarray(raw_idxs, dtype=int).reshape(-1):
                values.append(float(pose.get(str(joint_name), GO2_STAND_Q.get(str(joint_name), 0.0))))
        return np.asarray(values, dtype=float)

    def _set_root_pose(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> None:
        self._camera_root_pos = np.asarray(pos, dtype=float).reshape(3).copy()
        self._camera_root_quat = self._normalized_quat(
            np.asarray(quat_wxyz, dtype=float).reshape(4)
        )
        try:
            self._entity.set_pos(self._camera_root_pos)
            self._entity.set_quat(self._camera_root_quat)
            self._entity.zero_all_dofs_velocity()
        except Exception:
            pass

    def _set_leg_position_hold(self, q: np.ndarray, *, kp: float = 90.0, kv: float = 6.0) -> None:
        if len(self._leg_dof_idxs) <= 0:
            return
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.size != len(self._leg_dof_idxs):
            return
        try:
            self._entity.set_dofs_kp(np.full(len(self._leg_dof_idxs), float(kp)), dofs_idx_local=self._leg_dof_idxs)
            self._entity.set_dofs_kv(np.full(len(self._leg_dof_idxs), float(kv)), dofs_idx_local=self._leg_dof_idxs)
            self._entity.set_dofs_position(q_arr, dofs_idx_local=self._leg_dof_idxs)
            self._entity.control_dofs_position(q_arr, dofs_idx_local=self._leg_dof_idxs)
        except Exception:
            pass

    def _hold_stand_down(self) -> None:
        self._set_root_pose(*self._lie_anchor)
        self._set_leg_position_hold(self._pose_array(GO2_STAND_DOWN_Q), kp=70.0, kv=5.0)

    def _zero_controller_command(self) -> None:
        if self._controller is not None and hasattr(self._controller, "set_command"):
            self._controller.set_command(Go2Command())

    def _reset_controller_for_posture(self) -> None:
        if getattr(self, '_home_gait', None):
            self._home_gait.clear()
        if getattr(self, '_flat_cts', None) is not None:
            self._flat_cts.clear()
        self._zero_controller_command()
        if self._controller is not None and hasattr(self._controller, "reset"):
            self._controller.reset()

    def _begin_posture_transition(
        self,
        *,
        pose: str,
        target_q: np.ndarray,
        duration_s: float,
        kp: float,
        kv: float,
        hold_after: str = "",
    ) -> None:
        # Read the live base before resetting MPC. Never substitute the spawn
        # XY or a fallback origin when pose feedback is unavailable.
        pos = _to_numpy_1d(self._entity.get_pos()).astype(float).reshape(3).copy()
        quat = _to_numpy_1d(self._entity.get_quat()).astype(float).reshape(4).copy()
        if not np.isfinite(pos).all() or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-9:
            raise ValueError("Go2 posture requires finite base feedback")
        w, x, y, z = self._normalized_quat(quat)
        yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        target_quat = np.array([math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)])
        target_pos = pos.copy()
        target_pos[2] = self._spawn_pos[2]
        if hold_after == "stand_down":
            target_pos[2] = max(0.12, target_pos[2] - 0.16)
            self._lie_anchor = (target_pos.copy(), target_quat.copy())
        self._posture_hold = ""
        self._reset_controller_for_posture()
        self._posture_transition = _Go2PostureTransition(
            pose=str(pose),
            elapsed_s=0.,
            duration_s=max(1e-3, float(duration_s)),
            start_pos=pos,
            target_pos=np.asarray(target_pos, dtype=float).reshape(3),
            start_quat=quat,
            target_quat=self._normalized_quat(np.asarray(target_quat, dtype=float).reshape(4)),
            start_q=self._read_leg_q(),
            target_q=np.asarray(target_q, dtype=float).reshape(-1),
            kp=float(kp),
            kv=float(kv),
            hold_after=str(hold_after),
        )

    def _advance_posture_transition(self) -> bool:
        tr = self._posture_transition
        if tr is None:
            return False
        tr.elapsed_s += self._posture_dt
        raw_alpha = tr.elapsed_s / tr.duration_s
        alpha = float(np.clip(raw_alpha, 0.0, 1.0))
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        pos = (1.0 - smooth) * np.asarray(tr.start_pos, dtype=float) + smooth * np.asarray(tr.target_pos, dtype=float)
        quat = self._interp_quat(tr.start_quat, tr.target_quat, smooth)
        start_q = np.asarray(tr.start_q, dtype=float).reshape(-1)
        target_q = np.asarray(tr.target_q, dtype=float).reshape(-1)
        if start_q.size == target_q.size:
            leg_q = (1.0 - smooth) * start_q + smooth * target_q
        else:
            leg_q = target_q
        self._camera_root_pos = np.asarray(pos, dtype=float).reshape(3).copy()
        self._camera_root_quat = self._normalized_quat(quat)
        self._camera_leg_q = np.asarray(leg_q, dtype=float).reshape(-1).copy()
        self._set_root_pose(pos, quat)
        self._set_leg_position_hold(leg_q, kp=tr.kp, kv=tr.kv)
        if alpha >= 1.0:
            self._posture_transition = None
            self._posture_hold = str(tr.hold_after)
        return True

    def apply_sport_pose(self, pose: str) -> bool:
        if self._mirror:
            return False
        key = str(pose).strip().lower().replace("-", "_")
        if key in ("balance", "balance_stand"):
            self._begin_posture_transition(
                pose="balance_stand",
                target_q=np.asarray(self._kin.stand_q, dtype=float),
                duration_s=0.7,
                kp=90.0,
                kv=6.0,
            )
            return True
        if key in ("stand", "stand_up"):
            self._begin_posture_transition(
                pose="stand_up",
                target_q=np.asarray(self._kin.stand_q, dtype=float),
                duration_s=0.7,
                kp=90.0,
                kv=6.0,
            )
            return True
        if key in ("recovery_stand", "recover", "get_up", "stand_up_from_fall"):
            self._begin_posture_transition(
                pose="recovery_stand",
                target_q=np.asarray(self._kin.ready_q, dtype=float),
                duration_s=0.9,
                kp=110.0,
                kv=7.0,
            )
            return True
        if key in ("stand_down", "lie_down", "prone"):
            self._begin_posture_transition(
                pose="stand_down",
                target_q=self._pose_array(GO2_STAND_DOWN_Q),
                duration_s=1.0,
                kp=70.0,
                kv=5.0,
                hold_after="stand_down",
            )
            return True
        return False

    def set_obstacles_avoid_enabled(self, enabled: bool) -> None:
        self._obstacles_avoid_enabled = bool(enabled)

    @property
    def obstacles_avoid_enabled(self) -> bool:
        return bool(self._obstacles_avoid_enabled)

    @property
    def mirror_mode(self) -> bool:
        return bool(self._mirror)

    def enable_robot_mirror(self) -> None:
        if self._mirror:
            return
        self._home_gait = None
        self._mirror = True
        self._last_mirror_pos = None
        self._last_mirror_rpy = None
        self._last_mirror_leg_q = None
        self._init_mirror_kinematic()
        # Hold the existing visual base until the Robot supplies a pose.
        self.apply_mirror_pose(tuple(self._camera_root_pos), (0.0, 0.0, 0.0))

    def _init_mirror_kinematic(self) -> None:
        """Mirror puppet: no PD actuation; pose is overwritten each frame."""
        n = len(self._leg_dof_idxs)
        self._entity.set_dofs_kp(np.zeros(n, dtype=float), dofs_idx_local=self._leg_dof_idxs)
        self._entity.set_dofs_kv(np.zeros(n, dtype=float), dofs_idx_local=self._leg_dof_idxs)
        self._hold_mirror_stand()

    def _hold_mirror_stand(self) -> None:
        stand_q = np.asarray(self._kin.stand_q, dtype=float)
        self._camera_leg_q = stand_q.copy()
        self._entity.set_dofs_position(stand_q, dofs_idx_local=self._leg_dof_idxs)

    def apply_mirror_pose(
        self,
        pos: tuple[float, float, float],
        rpy: tuple[float, float, float],
        leg_q: Optional[tuple[float, ...]] = None,
    ) -> None:
        if not self._mirror:
            return
        self._last_mirror_pos = (float(pos[0]), float(pos[1]), float(pos[2]))
        self._last_mirror_rpy = (float(rpy[0]), float(rpy[1]), float(rpy[2]))
        if leg_q is not None and len(leg_q) == 12:
            self._last_mirror_leg_q = tuple(float(v) for v in leg_q)
        self._camera_root_pos = np.asarray(self._last_mirror_pos, dtype=float).reshape(3).copy()
        quat_xyzw = Rot.from_euler(
            "xyz", np.asarray(self._last_mirror_rpy, dtype=float), degrees=False
        ).as_quat()
        self._camera_root_quat = np.asarray(
            [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
            dtype=float,
        )
        if self._last_mirror_leg_q is not None:
            self._camera_leg_q = np.asarray(self._last_mirror_leg_q, dtype=float).reshape(-1).copy()
        self._set_mirror_pose(self._last_mirror_pos, self._last_mirror_rpy, self._last_mirror_leg_q)

    def reapply_last_mirror_pose(self) -> bool:
        if not self._mirror or self._last_mirror_pos is None or self._last_mirror_rpy is None:
            return False
        self._set_mirror_pose(self._last_mirror_pos, self._last_mirror_rpy, self._last_mirror_leg_q)
        return True

    def _set_mirror_pose(
        self,
        pos: tuple[float, float, float],
        rpy: tuple[float, float, float],
        leg_q: Optional[tuple[float, ...]] = None,
    ) -> None:
        rot = Rot.from_euler("xyz", np.asarray(rpy, dtype=float), degrees=False)
        quat_xyzw = rot.as_quat()
        quat_wxyz = np.array(
            [float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])],
            dtype=float,
        )
        self._entity.set_pos(np.asarray(pos, dtype=float).reshape(3))
        self._entity.set_quat(quat_wxyz)
        if leg_q is not None and len(leg_q) == 12:
            self._camera_leg_q = np.asarray(leg_q, dtype=float).reshape(-1).copy()
            self._entity.set_dofs_position(np.asarray(leg_q, dtype=float), dofs_idx_local=self._leg_dof_idxs)
        else:
            self._hold_mirror_stand()
        try:
            self._entity.zero_all_dofs_velocity()
        except Exception:
            pass

    @property
    def fault_reason(self) -> str:
        return str(getattr(self._controller, 'fault_reason', ''))

    @property
    def locomotion_stage(self) -> str:
        gait = getattr(self, '_home_gait', None)
        if gait and gait.active:
            return 'walk' if gait.phase == 'travel' else 'to_stand'
        if getattr(self, '_flat_cts', None) is not None and self._flat_cts.active:
            return 'walk'
        return str(getattr(self._controller, 'locomotion_stage', 'unknown'))

    def hold_for_hug(self) -> None:
        if (self._mirror or self._posture_hold or self._posture_transition is not None
                or self.locomotion_stage != "stand"):
            return
        enable = getattr(self._controller, "enable_supported_stand", None)
        if enable is not None:
            enable()

    def hug_body_state(self):
        if self._mirror or self.fault_reason or self.locomotion_stage != "stand":
            raise ValueError("Hug requires a supported stationary Go2")
        snapshot = self.posture_feedback_snapshot()
        if snapshot is None:
            raise ValueError("Hug requires measured Go2 feedback")
        return snapshot.base_fields(self._entity)

    def set_command_source(self, source: str) -> None:
        if self._controller is not None and hasattr(self._controller, "_command_source"):
            self._controller._command_source = str(source)

    def set_arm_q_for_metrics(self, arm_q: tuple[float, float, float, float]) -> None:
        self._arm_q = tuple(float(x) for x in arm_q)

    def record_arm_q_sample(self, arm_q: tuple[float, float, float, float]) -> None:
        self._arm_q = tuple(float(x) for x in arm_q)

    def refresh_camera_feedback(self, position, quat_wxyz, *, snapshot=None) -> None:
        """Reuse bounded telemetry readbacks while MPC kinematics are idle."""
        cts = getattr(self, "_flat_cts", None)
        gait = getattr(self, "_home_gait", None)
        if not (gait and gait.active or cts and cts.active) and getattr(self._controller, "_torque_mode_active", True):
            return
        self._camera_root_pos = np.asarray(position, dtype=float).reshape(3).copy()
        self._camera_root_quat = self._normalized_quat(np.asarray(quat_wxyz, dtype=float))
        if snapshot is not None and snapshot.entity is self._entity and self._leg_dof_idxs:
            # The same tick's full DOF getter already supplied the arm and
            # base sample. List indexing owns the reordered camera joints.
            self._camera_leg_q = snapshot.position[self._leg_dof_idxs]
        else:
            self._camera_leg_q = self._read_leg_q()

    def camera_render_state(self) -> tuple[dict[str, float], tuple[float, ...], tuple[float, ...]]:
        """Return a no-readback visual state for the async camera replica."""

        positions = {
            name: float(value)
            for name, value in zip(GO2_LEG_JOINTS, self._camera_leg_q)
        }
        cts = getattr(self, "_flat_cts", None)
        gait = getattr(self, "_home_gait", None)
        controller = None if (gait and gait.active or cts and cts.active
                              or getattr(self, "_posture_transition", None)
                              or getattr(self, "_posture_hold", "")) else self._controller
        bridge = getattr(controller, "_bridge", None)
        pin_q = getattr(bridge, "last_q", None)
        if pin_q is not None and getattr(controller, "_torque_mode_active", True):
            q = np.asarray(pin_q, dtype=float).reshape(-1)
            if q.size >= 19:
                self._camera_root_pos = q[:3].copy()
                quat_xyzw = q[3:7]
                self._camera_root_quat = self._normalized_quat(
                    np.asarray(
                        [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
                        dtype=float,
                    )
                )
                self._camera_leg_q = q[7:19].copy()
        else:
            base_pos = getattr(controller, "_last_base_pos", None)
            base_quat = getattr(controller, "_last_base_quat_wxyz", None)
            leg_q = getattr(controller, "_prev_leg_q_cmd", None)
            if base_pos is not None:
                self._camera_root_pos = np.asarray(base_pos, dtype=float).reshape(3).copy()
            if base_quat is not None:
                self._camera_root_quat = self._normalized_quat(
                    np.asarray(base_quat, dtype=float).reshape(4)
                )
            if leg_q is not None:
                candidate = np.asarray(leg_q, dtype=float).reshape(-1)
                if candidate.size == len(GO2_LEG_JOINTS):
                    self._camera_leg_q = candidate.copy()
        positions.update(
            {
                name: float(value)
                for name, value in zip(GO2_LEG_JOINTS, self._camera_leg_q)
            }
        )
        return (
            positions,
            tuple(float(value) for value in self._camera_root_pos),
            tuple(float(value) for value in self._camera_root_quat),
        )

    def reset_locomotion(self) -> None:
        if getattr(self, '_home_gait', None):
            self._home_gait.clear()
        if getattr(self, '_flat_cts', None) is not None:
            self._flat_cts.clear()
            self.allow_flat_travel(self._configured_flat_cts)
        self._posture_hold = ""
        self._posture_transition = None
        if self._controller is not None and hasattr(self._controller, "reset"):
            self._controller.reset()
        self._arm_q = (0.0, 0.0, 0.0, 0.0)
        if self._mirror:
            self._init_mirror_kinematic()
        # Respawn can leave the controller idle (or the simulation paused),
        # so no new MPC sample will refresh the visual mirror. Read the reset
        # pose once now instead of retaining the last fallen/walking frame.
        self._camera_root_pos = self._read_entity_pos()
        self._camera_root_quat = self._read_entity_quat()
        self._camera_leg_q = self._read_leg_q()

    def set_planar_velocity(self, vx: float, vy: float, wz: float) -> None:
        if self._mirror or self._controller is None:
            return
        moving = max(abs(float(vx)), abs(float(vy)), abs(float(wz))) > 1e-6
        from .robot.go2.home_gait.controller import DIRECTION
        gait = getattr(self, '_home_gait', None)
        if gait and hasattr(gait, 'transfer'):
            # Preserve the current intent even while CTS owns the motors.
            gait.transfer.command = Go2Command(float(vx), float(vy), float(wz))
        if gait and (gait.phase in ('entry','travel','brake','landing') or (
                gait.phase=='idle' and gait.request in DIRECTION
                and self._controller.locomotion_stage=='stand'
                and not self._posture_hold and self._posture_transition is None)):
            self._gait_moving = moving
            self._controller.set_command(Go2Command())
            return
        if (self._posture_hold or self._posture_transition is not None) and moving:
            self.reset_locomotion()
        if self._posture_transition is not None:
            self._zero_controller_command()
            return
        if getattr(self, '_flat_cts', None) is not None:
            self._flat_cts.command = np.array([vx, vy, wz], dtype=float)
        self._gait_moving = moving
        self._controller.set_command(Go2Command(vx=float(vx), vy=float(vy), yaw_rate=float(wz)))

    def measured_camera_pose(self, entity):
        reader = getattr(self._controller, "_state_reader", None)
        if reader is None or self._mirror:
            return None
        return reader.read_camera_pose(entity)

    def posture_feedback_snapshot(self):
        # Stand does not request a gait sample. Reuse the same authored
        # getters for telemetry only, without changing controller inputs.
        reader = getattr(self._controller, "_state_reader", None)
        if reader is None or self._mirror:
            return None
        return reader.read()

    def read_walk_snapshot(self):
        if self._mirror or self._posture_hold or self._posture_transition is not None:
            return None
        read = getattr(self._controller, "read_walk_snapshot", None)
        return read() if read is not None else None

    def step(self, snapshot=None) -> None:
        if self._mirror:
            return
        if self._advance_posture_transition():
            return
        if self._posture_hold == "stand_down":
            self._hold_stand_down()
            return
        if self._controller is not None and hasattr(self._controller, "set_arm_q"):
            self._controller.set_arm_q(self._arm_q)
        if self._controller is not None:
            gait = getattr(self, '_home_gait', None)
            if gait and gait.drive(self._controller, self._gait_arm_home, self._gait_moving):
                return
            cts = getattr(self, '_flat_cts', None)
            if cts is not None and cts.drive(self._entity, self._leg_dof_idxs, self._controller):
                return
            if snapshot is None:
                self._controller.step()
            else:
                self._controller.step(snapshot)

    def capture_physics_contacts(self) -> None:
        if not self._mirror and self._controller is not None:
            gait = getattr(self, '_home_gait', None)
            if gait and (gait.phase == 'entry' or gait.active):
                gait.capture_loads()
            capture = getattr(self._controller, 'capture_physics_contacts', None)
            if callable(capture):
                capture()


def _make_urdf_morph(
    urdf_path: str,
    pos: Tuple[float, float, float],
    euler: Tuple[float, float, float],
    *,
    fixed: bool,
    merge_fixed_links: bool = True,
):
    from elesim_sim.simulation.physics_options import urdf_options
    common = dict(
        file=urdf_path,
        pos=pos,
        euler=euler,
        fixed=bool(fixed),
        prioritize_urdf_material=True,
        merge_fixed_links=bool(merge_fixed_links),
        **urdf_options(),
    )
    return gs.morphs.URDF(**common)


def _prepare_go2_urdf_with_config_colors(
    source_urdf: str,
    *,
    build_dir: str,
    colors: Dict[str, Tuple[float, float, float, float]],
) -> str:
    go2_colors = {str(k).strip(): v for k, v in (colors or {}).items() if str(k).strip().startswith("go2")}
    if not go2_colors:
        return source_urdf

    def fmt_rgba(rgba: Tuple[float, float, float, float]) -> str:
        vals = [float(x) for x in rgba]
        if len(vals) == 3:
            vals.append(1.0)
        return " ".join(f"{x:.9g}" for x in vals[:4])

    default = go2_colors.get("go2")
    group_color = {
        "base": go2_colors.get("go2_base", default),
        "hip": go2_colors.get("go2_hip", default),
        "thigh": go2_colors.get("go2_thigh", default),
        "calf": go2_colors.get("go2_calf", default),
        "foot": go2_colors.get("go2_foot", default),
    }
    tree = ET.parse(source_urdf)
    root = tree.getroot()
    source_dir = os.path.dirname(os.path.abspath(source_urdf))
    changed = 0
    for mesh in root.findall(".//mesh"):
        filename = str(mesh.attrib.get("filename", "")).strip()
        if filename and not os.path.isabs(filename):
            mesh.attrib["filename"] = os.path.abspath(os.path.join(source_dir, filename))
    for link in root.findall("link"):
        name = str(link.attrib.get("name", ""))
        lname = name.lower()
        rgba = None
        if name == "base":
            rgba = group_color["base"]
        elif "hip" in lname:
            rgba = group_color["hip"]
        elif "thigh" in lname:
            rgba = group_color["thigh"]
        elif "calf" in lname:
            rgba = group_color["calf"]
        elif "foot" in lname:
            rgba = group_color["foot"]
        if rgba is None:
            continue
        for visual in link.findall("visual"):
            material = visual.find("material")
            if material is None:
                material = ET.SubElement(visual, "material", attrib={"name": f"{name}_mat"})
            material.attrib["name"] = f"go2_{name}_mat"
            color = material.find("color")
            if color is None:
                color = ET.SubElement(material, "color")
            color.attrib["rgba"] = fmt_rgba(rgba)
            changed += 1

    if changed <= 0:
        return source_urdf
    os.makedirs(build_dir, exist_ok=True)
    out = os.path.join(build_dir, "go2_colored.urdf")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    print(f"[runtime] GO2 URDF colors applied: {out} visuals={changed}")
    return out


def _warm_ideal_substeps(scene) -> None:
    """Compile the unbatched moving-arm solve before accepting commands."""
    sim = scene.sim
    rigid = sim.rigid_solver
    if (not sim._rigid_only or sim._requires_grad or sim.substeps != 4
            or rigid.n_envs != 0 or "substep" in vars(rigid)
            or not rigid._enable_collision or rigid._disable_constraint
            or rigid._enable_mujoco_compatibility):
        return
    # The patched solver batches only when there is no instance hook.
    # Select the same kernels as step_moving_ideal_arm, without commanding
    # any joints. As in Genesis Scene.build, discard the compilation step.
    started = time.perf_counter()
    staged = hasattr(rigid, "stage_prescribed") and rigid.stage_prescribed(np.empty((14, 0)), 0, 0, False, None)
    if not staged:
        rigid.substep = rigid.substep
    try:
        sim.step()
    finally:
        if staged:
            rigid.finish_prescribed()
            rigid.write_prescribed(0, np.empty(0))
        else:
            del rigid.substep
        scene.reset()
    print(f"[sim-cache] moving arm warmup {time.perf_counter() - started:.3f}s", flush=True)


def _set_go2_initial_leg_pose(go2_entity) -> list[int]:
    """Place GO2 in its standard standing pose after the Genesis scene build."""
    kinematics = Go2KinematicsModel.from_entity(go2_entity)
    dof_idxs = kinematics.all_leg_dof_idx
    q_arr = kinematics.stand_q
    go2_entity.set_dofs_position(q_arr, dofs_idx_local=dof_idxs)
    go2_entity.control_dofs_position(q_arr, dofs_idx_local=dof_idxs)
    print(f"[runtime] GO2 initial leg pose set: stand ({len(dof_idxs)} dofs)")
    return dof_idxs


def _warm_go2_startup(go2_entity, config: Go2LocomotionConfig) -> None:
    """Exercise post-build kernels on the disposable installation scene only."""
    dofs = _set_go2_initial_leg_pose(go2_entity)
    if config.mirror_from_host or str(config.mode).strip().lower() not in {"pympc", "convex_mpc"}:
        return
    # Setting armature triggers Genesis' inverse weight and mean inertia
    # refresh. The live controller still applies and verifies its own values.
    start = time.perf_counter()
    go2_entity.set_dofs_armature(
        np.full(len(dofs), float(config.mpc_joint_armature)), dofs_idx_local=dofs
    )
    print(f"[sim-cache] GO2 armature warmup {time.perf_counter() - start:.3f}s", flush=True)


@dataclass
class JointLayout:
    linear_joint_name: str = "j_plate_housing"
    roll_joint_name: str = "base_roll_x"
    bend_joint_names: List[str] = field(default_factory=list)
    linear_axis_sign: float = 1.0
    roll_axis_sign: float = 1.0
    bend_axis_sign: float = -1.0
    chain_origin_local: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0], dtype=float))
    tip_link_name: str = ""
    tip_local_offset: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0], dtype=float))
    old_tip_local_offset: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0], dtype=float))
    tip_points: List[Tuple[str, np.ndarray]] = field(default_factory=list)
    approach_link_name: str = "gripper_base"
    approach_axis_local: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0], dtype=float))
    approach_rot_tip: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))
    control_mode: str = "commanded"
    part_control_mode: Dict[str, str] = field(default_factory=dict)
    part_pose_root: Dict[str, np.ndarray] = field(default_factory=dict)
    part_rot_root: Dict[str, np.ndarray] = field(default_factory=dict)
    fk_root_link: str = "plate"
    fk_joint_chain: List[Dict[str, object]] = field(default_factory=list)
    no_clip_pairs: List[Tuple[str, str]] = field(default_factory=list)
    arm_link_names: List[str] = field(default_factory=list)
    fk_manifest_joints: tuple[dict, ...] = ()

    def command_fk_chain(self) -> List[Dict[str, object]]:
        """Materialize reference FK only for command-based tip queries."""
        if self.fk_joint_chain or not self.fk_manifest_joints:
            return self.fk_joint_chain
        fk_chain = []
        for j in self.fk_manifest_joints:
            jn = str(j.get("name", "")).strip()
            if not jn:
                continue
            parent = str(j.get("parent", ""))
            child = str(j.get("child", ""))
            jtype = str(j.get("type", "")).strip().lower()
            anchor = j.get("anchor_root", [0.0, 0.0, 0.0])
            axis = j.get("axis_root", [1.0, 0.0, 0.0])
            p_parent = self.part_pose_root.get(parent, np.array([0.0, 0.0, 0.0], dtype=float))
            q_parent = self.part_rot_root.get(parent, np.array([0.0, 0.0, 0.0, 1.0], dtype=float))
            q_child = self.part_rot_root.get(child, np.array([0.0, 0.0, 0.0, 1.0], dtype=float))
            origin_parent = np.array(
                [float(anchor[0]) - float(p_parent[0]), float(anchor[1]) - float(p_parent[1]), float(anchor[2]) - float(p_parent[2])],
                dtype=float,
            )
            axis_parent = np.array([float(axis[0]), float(axis[1]), float(axis[2])], dtype=float)
            n = float(np.linalg.norm(axis_parent))
            if n > 1e-12:
                axis_parent /= n
            R_parent0 = Rot.from_quat(q_parent)
            R_child0 = Rot.from_quat(q_child)
            R_child_rel = (R_parent0.inv() * R_child0).as_matrix()
            fk_chain.append(
                {
                    "name": jn,
                    "type": jtype,
                    "parent": parent,
                    "child": child,
                    "origin_parent": origin_parent,
                    "axis_parent": axis_parent,
                    "child_rot_parent": R_child_rel,
                }
            )
        self.fk_joint_chain = fk_chain
        return fk_chain


@dataclass
class MarkerSet:
    _ik_target_marker: object = None
    _sim_tip_marker: object = None
    _ik_target_marker_dir: object = None
    _sim_tip_marker_dir: object = None
    _ik_target_marker_pos: Optional[np.ndarray] = None
    _sim_tip_marker_pos: Optional[np.ndarray] = None
    _ik_target_marker_dir_sig: Optional[np.ndarray] = None
    _sim_tip_marker_dir_sig: Optional[np.ndarray] = None
    _dynamic_markers: dict[str, object] = field(default_factory=dict)
    _dynamic_marker_sig: dict[str, np.ndarray] = field(default_factory=dict)

    @staticmethod
    def _clear_marker(scene, marker: object) -> None:
        if marker is None:
            return
        try:
            scene.clear_debug_object(marker)
        except Exception:
            pass

    def draw(self, scene, attr_name: str, pos: np.ndarray, color) -> None:
        pos_arr = np.asarray(pos, dtype=float).reshape(3)
        prev_pos = getattr(self, f"{attr_name}_pos", None)
        marker = getattr(self, attr_name, None)
        if marker is not None and prev_pos is not None and np.array_equal(prev_pos, pos_arr):
            return
        self._clear_marker(scene, marker)
        setattr(self, attr_name, scene.draw_debug_sphere(pos=pos_arr, radius=0.012, color=color))
        setattr(self, f"{attr_name}_pos", pos_arr.copy())

    def draw_direction(self, scene, attr_name: str, pos: np.ndarray, direction: np.ndarray, color) -> None:
        pos_arr = np.asarray(pos, dtype=float).reshape(3)
        dir_arr = np.asarray(direction, dtype=float).reshape(3)
        norm = float(np.linalg.norm(dir_arr))
        if norm <= 1e-9:
            return
        dir_arr = dir_arr / norm
        sig = np.concatenate([pos_arr, dir_arr], axis=0)
        prev_sig = getattr(self, f"{attr_name}_sig", None)
        marker = getattr(self, attr_name, None)
        if marker is not None and prev_sig is not None and np.allclose(prev_sig, sig, atol=1e-9):
            return
        self._clear_marker(scene, marker)
        arrow = scene.draw_debug_arrow(pos=pos_arr, vec=dir_arr * 0.09, radius=0.004, color=color)
        setattr(self, attr_name, arrow)
        setattr(self, f"{attr_name}_sig", sig.copy())

    def draw_dynamic_sphere(self, scene, key: str, pos: np.ndarray, color, radius: float) -> None:
        pos_arr = np.asarray(pos, dtype=float).reshape(3)
        sig = np.array([*pos_arr, radius, *color], dtype=float)
        marker = self._dynamic_markers.get(key, None)
        prev_sig = self._dynamic_marker_sig.get(key, None)
        if marker is not None and prev_sig is not None and np.array_equal(prev_sig[3:], sig[3:]):
            if np.allclose(prev_sig[:3], pos_arr, atol=1e-9):
                return
            # Replacing a mesh makes PyRender rebuild the whole scene's
            # primitive table. A translation needs only its instance matrix.
            update = getattr(scene, "update_debug_objects", None)
            if callable(update):
                pose = np.eye(4, dtype=np.float32)
                pose[:3, 3] = pos_arr
                update((marker,), (pose,))
                self._dynamic_marker_sig[key] = sig
                return
        self._clear_marker(scene, marker)
        self._dynamic_markers[key] = scene.draw_debug_sphere(pos=pos_arr, radius=float(radius), color=color)
        self._dynamic_marker_sig[key] = sig

    def draw_dynamic_arrow(
        self,
        scene,
        key: str,
        pos: np.ndarray,
        direction: np.ndarray,
        color,
        radius: float,
        length: float = 0.09,
    ) -> None:
        pos_arr = np.asarray(pos, dtype=float).reshape(3)
        dir_arr = np.asarray(direction, dtype=float).reshape(3)
        norm = float(np.linalg.norm(dir_arr))
        if norm <= 1e-9:
            return
        dir_arr = dir_arr / norm
        length_f = max(float(length), 0.0)
        sig = np.concatenate([pos_arr, dir_arr, np.array([length_f], dtype=float)], axis=0)
        marker = self._dynamic_markers.get(key, None)
        prev_sig = self._dynamic_marker_sig.get(key, None)
        if marker is not None and prev_sig is not None and np.allclose(prev_sig, sig, atol=1e-9):
            return
        self._clear_marker(scene, marker)
        self._dynamic_markers[key] = scene.draw_debug_arrow(pos=pos_arr, vec=dir_arr * length_f, radius=float(radius), color=color)
        self._dynamic_marker_sig[key] = sig

    def clear_dynamic_missing(self, scene, active_keys: set[str]) -> None:
        stale = [key for key in self._dynamic_markers.keys() if key not in active_keys]
        for key in stale:
            marker = self._dynamic_markers.pop(key, None)
            self._dynamic_marker_sig.pop(key, None)
            self._clear_marker(scene, marker)

class _SimSceneKinematicsMixin:
    """Tip-pose helpers kept outside the scene lifecycle class."""

    def actual_tip_world(self, layout: JointLayout) -> Optional[np.ndarray]:
        tip, _direction = self.actual_tip_pose_world(layout)
        return tip

    def actual_tip_pose_world(
        self, layout: JointLayout, *, snapshot=None
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Read each required Genesis link pose once for tip telemetry."""

        if self.mover is None:
            return None, None
        try:
            poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            entity = self.mover.entity

            required_names = list(
                dict.fromkeys(
                    [str(name) for name, _offset in layout.tip_points]
                    + ([str(layout.tip_link_name)] if layout.tip_link_name else [])
                )
            )
            if required_names and snapshot is not None and snapshot.entity is entity:
                # Keep writable scalar rows for the existing Genesis JIT
                # signature even when the control snapshot is read-only.
                binding = self._tip_link_binding
                if binding is None or binding[0] is not entity or binding[1] != required_names:
                    indices = tuple(int(entity.get_link(name).idx_local) for name in required_names)
                    self._tip_link_binding = (entity, required_names, indices)
                else:
                    indices = binding[2]
                for name, index in zip(required_names, indices):
                    poses[name] = (snapshot.pos[index].copy(), snapshot.quat[index].copy())
            elif required_names and all(
                hasattr(entity, method)
                for method in ("get_links_pos", "get_links_quat")
            ):
                links = [entity.get_link(name) for name in required_names]
                indices = [int(link.idx_local) for link in links]

                def numpy_rows(raw: object, width: int) -> np.ndarray:
                    if hasattr(raw, "detach"):
                        raw = raw.detach()
                    if hasattr(raw, "cpu"):
                        raw = raw.cpu()
                    if hasattr(raw, "numpy"):
                        raw = raw.numpy()
                    return np.asarray(raw, dtype=float).reshape(-1, width)

                if getattr(getattr(self.mover, "_direct_tensor_options", {}).get("device"), "type", None) == "cuda":
                    pos, quat = self._camera_vectors(entity.get_links_pos(), entity.get_links_quat())
                    positions = pos.reshape(-1, 3)[indices]
                    quaternions = quat.reshape(-1, 4)[indices]
                else:
                    positions = numpy_rows(
                        entity.get_links_pos(links_idx_local=indices), 3
                    )
                    quaternions = numpy_rows(
                        entity.get_links_quat(links_idx_local=indices), 4
                    )
                poses.update(
                    {
                        name: (positions[index], quaternions[index])
                        for index, name in enumerate(required_names)
                    }
                )

            def pose(link_name: str) -> tuple[np.ndarray, np.ndarray]:
                cached = poses.get(link_name)
                if cached is not None:
                    return cached
                link = entity.get_link(link_name)
                value = (
                    self._to_numpy_1d(link.get_pos())[:3],
                    self._to_numpy_1d(link.get_quat())[:4],
                )
                poses[link_name] = value
                return value

            tip_result: Optional[np.ndarray] = None
            if layout.tip_points:
                points: list[np.ndarray] = []
                for link_name, local_offset in layout.tip_points:
                    p, q_wxyz = pose(str(link_name))
                    local = np.asarray(local_offset, dtype=float).reshape(3)
                    points.append(
                        np.asarray(
                            gs_geom.transform_by_trans_quat(local, p, q_wxyz),
                            dtype=float,
                        )
                    )
                if len(points) == 2:
                    tip_result = (points[0] + points[1]) * .5
                elif points:
                    tip_result = np.mean(np.stack(points, axis=0), axis=0)
            elif layout.tip_link_name:
                p, q_wxyz = pose(str(layout.tip_link_name))
                local = np.asarray(layout.tip_local_offset, dtype=float).reshape(3)
                tip_result = np.asarray(
                    gs_geom.transform_by_trans_quat(local, p, q_wxyz),
                    dtype=float,
                )

            direction_result: Optional[np.ndarray] = None
            local_axis = np.asarray(layout.approach_axis_local, dtype=float).reshape(3)
            axis_norm = float(np.linalg.norm(local_axis))
            if axis_norm > 1e-9 and layout.tip_link_name:
                _p, q_wxyz = pose(str(layout.tip_link_name))
                direction = (
                    _rot_from_wxyz(q_wxyz).as_matrix()
                    @ np.asarray(layout.approach_rot_tip, dtype=float).reshape(3, 3)
                    @ (local_axis / axis_norm)
                )
                norm = float(np.linalg.norm(direction))
                if norm > 1e-9:
                    direction_result = (direction / norm).reshape(3)
            return tip_result, direction_result
        except Exception:
            return None, None

    def actual_tip_direction_world(self, layout: JointLayout) -> Optional[np.ndarray]:
        _tip, direction = self.actual_tip_pose_world(layout)
        return direction

    def _desired_link_transforms(
        self,
        layout: JointLayout,
        model: SpawnConfig,
        q_target_full: np.ndarray,
    ) -> Optional[dict[str, tuple[np.ndarray, np.ndarray]]]:
        if self.mover is None or not layout.command_fk_chain():
            return None
        try:
            q_vals = np.asarray(q_target_full, dtype=float).reshape(-1)
            q_map = {
                name: float(q_vals[index])
                for index, name in enumerate(self.mover.dof_names())
                if index < q_vals.size
            }
            spawn_pos = np.asarray(model.spawn_xyz, dtype=float).reshape(3)
            spawn_euler = np.asarray(model.spawn_euler_deg, dtype=float).reshape(3)
            spawn_rot = Rot.from_euler("xyz", spawn_euler, degrees=True).as_matrix()
            root = layout.fk_root_link
            root_local = layout.part_pose_root.get(
                root, np.zeros(3, dtype=float)
            )
            link_tf: dict[str, tuple[np.ndarray, np.ndarray]] = {
                root: (spawn_pos + spawn_rot @ root_local, spawn_rot.copy())
            }
            for meta in layout.fk_joint_chain:
                parent = str(meta["parent"])
                child = str(meta["child"])
                if parent not in link_tf:
                    continue
                p_parent, parent_rot = link_tf[parent]
                origin_parent = np.asarray(meta["origin_parent"], dtype=float).reshape(3)
                axis_parent = np.asarray(meta["axis_parent"], dtype=float).reshape(3)
                child_rot = np.asarray(
                    meta.get("child_rot_parent", np.eye(3)), dtype=float
                ).reshape(3, 3)
                q = float(q_map.get(str(meta["name"]), 0.0))
                if str(meta["type"]) == "prismatic":
                    child_pos = p_parent + parent_rot @ (origin_parent + axis_parent * q)
                    child_rot_world = parent_rot @ child_rot
                elif str(meta["type"]) == "revolute":
                    child_pos = p_parent + parent_rot @ origin_parent
                    child_rot_world = (
                        parent_rot
                        @ Rot.from_rotvec(axis_parent * q).as_matrix()
                        @ child_rot
                    )
                else:
                    child_pos = p_parent + parent_rot @ origin_parent
                    child_rot_world = parent_rot @ child_rot
                link_tf[child] = (child_pos, child_rot_world)
            return link_tf
        except Exception:
            return None

    def desired_tip_pos_from_cmd_target(
        self,
        layout: JointLayout,
        model: SpawnConfig,
        q_target_full: np.ndarray,
    ) -> Optional[np.ndarray]:
        link_tf = self._desired_link_transforms(layout, model, q_target_full)
        if link_tf is None:
            return None
        if layout.tip_points:
            points: list[np.ndarray] = []
            for link_name, local_offset in layout.tip_points:
                pose = link_tf.get(link_name)
                if pose is None:
                    continue
                p_tip, rot_tip = pose
                points.append(
                    p_tip + rot_tip @ np.asarray(local_offset, dtype=float).reshape(3)
                )
            if points:
                return np.mean(np.stack(points, axis=0), axis=0)
        if not layout.tip_link_name or layout.tip_link_name not in link_tf:
            return None
        p_tip, rot_tip = link_tf[layout.tip_link_name]
        return p_tip + rot_tip @ np.asarray(layout.tip_local_offset, dtype=float).reshape(3)

    def desired_tip_dir_from_cmd_target(
        self,
        layout: JointLayout,
        model: SpawnConfig,
        q_target_full: np.ndarray,
    ) -> Optional[np.ndarray]:
        link_tf = self._desired_link_transforms(layout, model, q_target_full)
        if link_tf is None:
            return None
        local_axis = np.asarray(layout.approach_axis_local, dtype=float).reshape(3)
        norm_local = float(np.linalg.norm(local_axis))
        if norm_local <= 1e-9 or not layout.tip_link_name:
            return None
        tip = link_tf.get(layout.tip_link_name)
        if tip is None:
            return None
        _p_tip, tip_rot = tip
        direction = (
            tip_rot
            @ np.asarray(layout.approach_rot_tip, dtype=float).reshape(3, 3)
            @ (local_axis / norm_local)
        )
        norm = float(np.linalg.norm(direction))
        return None if norm <= 1e-9 else (direction / norm).reshape(3)


@dataclass
class SimScene(_SimSceneKinematicsMixin, SceneCameraSnapshots):
    scene: object = None
    mover: Optional["SimMover"] = None
    go2: Optional[Go2Locomotion] = None
    go2_entity: object = None
    walking_metrics: object = None
    floor_link_indices: tuple = ()
    eye_camera: object = None
    hand_eye_enabled: bool = False
    camera_publisher: object = None
    observer_camera: object = None
    observer_view: object = None
    observer_enabled: bool = False
    observer_camera_publisher: object = None
    frame_hub: object = None
    video_mailboxes: object = None
    frame_dispatcher: object = None
    rgbd_dispatcher: object = None
    camera_render_worker: Optional[CameraRenderWorker] = None
    camera_render_epoch: int = 0
    lidar_worker: object = None
    robot_urdf_path: str = ""
    scene_rebuilder: object = None
    _camera_delivery_suspended: bool = False
    _staged_camera_frames: dict = field(default_factory=dict)
    _camera_delivery_lock: threading.Condition = field(default_factory=threading.Condition)
    _camera_callbacks_in_flight: int = 0
    scene_section: object = None
    sample_solved_contacts: Callable[[], None] | None = None
    camera_timing_sink: object = None
    go2_timing_sink: object = None
    camera_gpu_convert: bool = True
    update_visualizer_on_step: bool = True
    visualizer_max_hz: float = 0.0
    viewer_markers: Callable[[], None] | None = None
    _last_visualizer_update_t: float = 0.0
    hand_eye_config_path: str = ""
    sim_target_entity: object = None
    sim_target_xyz: Optional[np.ndarray] = None
    mock_object_entities: dict[str, object] = field(default_factory=dict)
    n_nodes: int = 0
    n_seg: int = 0
    sim_step_count: int = 0
    _isolated_cpu_pacing: bool = False
    _sim_wall_start_s: float = field(default_factory=time.perf_counter)
    _last_camera_publish_t: float = 0.0
    _last_observer_camera_publish_t: float = 0.0
    _next_camera_publish_sim_t: float = 0.0
    _next_observer_camera_publish_sim_t: float = 0.0
    _latest_camera_axes: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    _render_mock_snapshot: dict[str, Any] = field(default_factory=dict)
    ik_target_position: Optional[tuple[float, float, float]] = None
    ik_target_direction: Optional[tuple[float, float, float]] = None
    ik_debug_visible: bool = True
    arm_ghost_q: object = None
    arm_ghost_base: object = None
    _async_frame_seen: set[str] = field(default_factory=set)
    _camera_failures: set[str] = field(default_factory=set)
    _force_instant_arm_frames: int = 0
    _spawn_hold_q: Optional[proto.SimQ] = None
    _arm_mirror_active: bool = False
    camera_joint_names: tuple[str, ...] = ()
    camera_hand_eye_joint_names: tuple[str, ...] = ()
    _camera_dof_indices: tuple[int, ...] = ()
    _camera_measured_names: tuple[str, ...] = ()
    _pose_dispatch: Optional[FrameDispatchWorker] = None
    _pose_order: Any = field(default_factory=threading.Lock)
    _forced_pose: dict[str, tuple[int, int]] = field(default_factory=dict)
    _camera_pose_reader: Any = None
    _camera_measured_entity: Any = None
    _tip_link_binding: tuple[Any, list[str], tuple[int, ...]] | None = field(default=None, init=False, repr=False)
    _camera_joint_position_cache: dict[str, float] = field(default_factory=dict)
    _camera_root_pos_cache: Optional[tuple[float, float, float]] = None
    _camera_root_quat_cache: Optional[tuple[float, float, float, float]] = None
    _camera_hand_eye_mount_pos_body: Optional[np.ndarray] = None
    _camera_hand_eye_mount_rot_body: Optional[Rot] = None

    def configure_camera_render_worker(
        self,
        spec: CameraRenderSpec,
        streams: Mapping[str, tuple[int, int]],
        *,
        timeout_s: float = 180.0,
        wait: bool = True,
        defer_build: bool = False,
    ) -> None:
        """Start the visual-only Genesis process outside the physics loop."""

        if self.camera_render_worker is not None:
            return
        worker = CameraRenderWorker.start_for_scene(
            spec, streams, self._on_async_frame, defer_build=defer_build,
            timeout_s=float(timeout_s), wait=bool(wait),
        )
        self.camera_render_worker = worker
        self.camera_joint_names = tuple(spec.robot_joint_names)
        self.camera_hand_eye_joint_names = tuple(
            spec.hand_eye_robot_joint_names or spec.robot_joint_names
        )
        self._camera_dof_indices = ()
        self._camera_measured_names = ()
        self._camera_pose_reader = None
        self._camera_measured_entity = None
        self._tip_link_binding = None
        self._camera_joint_position_cache.clear()
        self._camera_root_pos_cache = None
        self._camera_root_quat_cache = None
        self._camera_hand_eye_mount_pos_body = None
        self._camera_hand_eye_mount_rot_body = None
        if (
            spec.hand_eye_robot_pos is not None
            and spec.hand_eye_robot_euler_deg is not None
        ):
            base_rot = Rot.from_euler(
                "xyz", np.asarray(spec.robot_euler_deg, dtype=float), degrees=True
            )
            hand_rot = Rot.from_euler(
                "xyz",
                np.asarray(spec.hand_eye_robot_euler_deg, dtype=float),
                degrees=True,
            )
            self._camera_hand_eye_mount_pos_body = base_rot.inv().apply(
                np.asarray(spec.hand_eye_robot_pos, dtype=float).reshape(3)
                - np.asarray(spec.robot_pos, dtype=float).reshape(3)
            )
            self._camera_hand_eye_mount_rot_body = base_rot.inv() * hand_rot
        if bool(wait):
            print(
                "[sim-camera] async render worker ready "
                f"streams={','.join(sorted(streams))}",
                flush=True,
            )

    def _on_async_frame(self, stream: str, frame: Any) -> None:
        """Receive a coherent frame from the render process.

        This callback runs on the worker receiver thread.  It only performs
        bounded hand-offs to the existing media/DDS dispatchers; no Genesis
        method is called in this path.
        """

        name = str(stream)
        with self._camera_delivery_lock:
            if self._camera_delivery_suspended:
                if name in {"hand_eye_preview", "observer"}:
                    self._staged_camera_frames[name] = frame
                return
            self._camera_callbacks_in_flight += 1
        try:
            self._deliver_camera_frame(name, frame)
        finally:
            with self._camera_delivery_lock:
                self._camera_callbacks_in_flight -= 1
                if not self._camera_callbacks_in_flight:
                    self._camera_delivery_lock.notify_all()

    def _deliver_camera_frame(self, name: str, frame: Any) -> None:
        # The direct diagnostic publishers may block. Keep them and all
        # dispatcher submissions outside the scene handover lock.
        if name not in self._async_frame_seen:
            self._async_frame_seen.add(name)
            intrinsics = getattr(frame, "intrinsics", None)
            size = (
                f"{int(intrinsics.width)}x{int(intrinsics.height)}"
                if intrinsics is not None
                else "?"
            )
            print(
                f"[sim-camera] async frame ready stream={name} "
                f"size={size}",
                flush=True,
            )
        if name == "hand_eye_preview":
            axes = (
                getattr(frame, "camera_world_origin", None),
                getattr(frame, "camera_world_look", None),
                getattr(frame, "camera_world_right", None),
            )
            if all(value is not None for value in axes):
                self._latest_camera_axes = tuple(
                    np.asarray(value, dtype=float).reshape(3) for value in axes
                )
        if self.frame_dispatcher is not None:
            self.frame_dispatcher.submit(name, frame)
        else:
            self._dispatch_video_frame(name, frame)
        self._submit_rgbd(name, frame)

    @staticmethod
    def _to_numpy_1d(raw) -> np.ndarray:
        if hasattr(raw, "detach"):
            raw = raw.detach()
        if hasattr(raw, "cpu"):
            raw = raw.cpu()
        if hasattr(raw, "numpy"):
            raw = raw.numpy()
        return np.asarray(raw, dtype=float).reshape(-1)

    def draw_marker(self, markers: MarkerSet, attr_name: str, pos: np.ndarray, color) -> None:
        if self.scene is None:
            return
        markers.draw(self.scene, attr_name, pos, color)

    def draw_marker_direction(self, markers: MarkerSet, attr_name: str, pos: np.ndarray, direction: np.ndarray, color) -> None:
        if self.scene is None:
            return
        markers.draw_direction(self.scene, attr_name, pos, direction, color)

    def reset_sim_target(self, xyz: np.ndarray) -> bool:
        """Put the target back where it spawned, upright and at rest.

        `set_sim_target_position` is a move, and it short-circuits when the
        requested position matches the cached one -- exactly the case after a
        reset, since the cache still holds the spawn pose while the object
        itself has rolled away or fallen over.  A restore also has to undo the
        orientation: a toppled cylinder put back at its spawn xy is still
        lying down.
        """
        target = self.sim_target_entity
        if target is None:
            print("[runtime] sim target reset skipped: no target entity", flush=True)
            return False
        pos = np.asarray(xyz, dtype=float).reshape(3)
        if not np.all(np.isfinite(pos)):
            raise ValueError("sim target reset position must be finite")
        try:
            target.set_pos(pos)
            target.set_quat(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float))
            target.zero_all_dofs_velocity()
        except Exception as exc:
            print(f"[runtime] sim target reset failed: {exc}")
            return False
        print("[runtime] sim target reset to (%.3f, %.3f, %.3f) upright"
              % (float(pos[0]), float(pos[1]), float(pos[2])), flush=True)
        self.sim_target_xyz = pos.copy()
        return True

    def set_sim_target_position(self, xyz: np.ndarray) -> bool:
        target = self.sim_target_entity
        if target is None:
            return False
        pos = np.asarray(xyz, dtype=float).reshape(3)
        prev = self.sim_target_xyz
        if prev is not None and np.allclose(prev, pos, atol=1e-9):
            return True
        try:
            target.set_pos(pos)
            zero_vel = getattr(target, "zero_all_dofs_velocity", None)
            if callable(zero_vel):
                zero_vel()
        except Exception as exc:
            print(f"[runtime] sim target move failed: {exc}")
            return False
        self.sim_target_xyz = pos.copy()
        return True

    def set_mock_object_pose(
        self,
        asset_id: str,
        position: tuple[float, float, float],
        euler_deg: tuple[float, float, float],
    ) -> None:
        for name, entity in self.mock_object_entities.items():
            parked = (100.0, 100.0, .55) if cylinder_radius(name) is not None else (0.0, 0.0, -100.0)
            entity.set_pos(position if name == asset_id else parked)
            if cylinder_radius(name) is not None:
                entity.zero_all_dofs_velocity()
            if name == asset_id:
                quat = Rot.from_euler("xyz", euler_deg, degrees=True).as_quat()
                entity.set_quat(np.array([quat[3], quat[0], quat[1], quat[2]], dtype=float))
        self._render_mock_snapshot = {
            "asset_id": str(asset_id),
            "position": tuple(float(value) for value in position),
            "euler_deg": tuple(float(value) for value in euler_deg),
        }

    def hide_mock_objects(self) -> None:
        for name, entity in self.mock_object_entities.items():
            entity.set_pos((100.0, 100.0, .55) if cylinder_radius(name) is not None else (0.0, 0.0, -100.0))
            if cylinder_radius(name) is not None:
                entity.zero_all_dofs_velocity()
        self._render_mock_snapshot = {}

    def apply_spawn_arm_pose(
        self,
        mapping_cfg: proto.SimMappingConfig,
        *,
        hold_instant_frames: int = 0,
    ) -> proto.SimQ:
        start_q = proto.default_start_sim_q(mapping_cfg)
        if self.mover is not None:
            self.mover.set_4dof_instant(
                float(start_q.linear_m),
                float(start_q.roll_rad),
                float(start_q.theta1_rad),
                float(start_q.theta2_rad),
            )
        self._spawn_hold_q = start_q
        self._force_instant_arm_frames = int(hold_instant_frames)
        return start_q

    def apply_sim_q(self, q_errmodel: proto.SimQ, *, measured: bool = False, automatic: bool = False,
                    linear_velocity_m_s: float = 0.0, roll_velocity_rad_s: float = 0.0,
                    timed_velocity=None) -> Optional[np.ndarray]:
        self._arm_mirror_active = bool(measured)
        if self.mover is None:
            return None
        linear_m = float(q_errmodel.linear_m)
        roll_rad = float(q_errmodel.roll_rad)
        theta1_rad = float(q_errmodel.theta1_rad)
        theta2_rad = float(q_errmodel.theta2_rad)
        if measured:
            if self.mover.hug_servo_active:
                self.mover.end_hug()
            return self.mover.set_4dof_instant(linear_m, roll_rad, theta1_rad, theta2_rad)
        if self._force_instant_arm_frames > 0 and getattr(self.mover, "control_mode", None) != "position" and not self.mover.hug_servo_active and q_errmodel == self._spawn_hold_q:
            target = self.mover.set_4dof_instant(linear_m, roll_rad, theta1_rad, theta2_rad)
            self._force_instant_arm_frames -= 1
            return target
        self._force_instant_arm_frames = 0
        return self.mover.control_4dof(linear_m, roll_rad, theta1_rad, theta2_rad,
            linear_velocity_m_s=linear_velocity_m_s, roll_velocity_rad_s=roll_velocity_rad_s,
            automatic=automatic,
            **({'timed_velocity': timed_velocity} if timed_velocity is not None else {}),
            transport_hold=self.go2 is not None and self.go2.locomotion_stage in
                ('to_ready', 'ready_hold', 'walk', 'to_stand'))

    def step(self, walk_snapshot=None) -> None:
        section = self.scene_section
        if self.go2 is not None:
            if section:
                started = time.perf_counter()
            if walk_snapshot is None:
                self.go2.step()
            else:
                self.go2.step(walk_snapshot)
            if section:
                section("standing_or_walk_control", started)
        if self.scene is not None:
            if int(self.sim_step_count) <= 0:
                self._sim_wall_start_s = time.perf_counter()
            mirror_go2 = self.go2 is not None and self.go2.mirror_mode
            restore_arm = self.mover is not None and (
                self._arm_mirror_active or getattr(self.mover, "control_mode", None) == "ideal"
            )
            # Physics can displace both the GO2 base and the mirrored arm.
            # Restore both before either viewer refresh path takes its snapshot,
            # so displayed claw geometry uses the same measured q as Pilot FK.
            restore_before_render = mirror_go2 or restore_arm
            refresh_on_step = bool(self.update_visualizer_on_step) and not restore_before_render
            if section:
                started = time.perf_counter()
            step_options = dict(update_visualizer=refresh_on_step, refresh_visualizer=refresh_on_step)
            if getattr(self.mover, "_ideal_step_start", None) is None:
                self.scene.step(**step_options)
            else:
                self.mover.step_moving_ideal_arm(self.scene, step_options)
            if section:
                section("genesis_step", started)
            # Genesis 1.4.5 clears every contact (including foot forces) on a
            # kinematic arm position write. Preserve the completed solve before
            # mirror restoration or the next loop's arm command can erase it.
            if self.go2 is not None and not mirror_go2:
                capture = getattr(self.go2, 'capture_physics_contacts', None)
                if callable(capture):
                    if section:
                        started = time.perf_counter()
                    capture()
                    if section:
                        section("contact_capture", started)
            if self.sample_solved_contacts is not None:
                self.sample_solved_contacts()
            self.sim_step_count += 1
            if mirror_go2:
                self.go2.reapply_last_mirror_pose()
            if restore_arm:
                self.mover.reapply_last_kinematic_pose()
            if restore_before_render and self.update_visualizer_on_step:
                self.scene.visualizer.update(force=False, auto=True)
            self.update_visualizer_if_due()

    def update_visualizer_if_due(self, *, advanced: bool = True) -> None:
        """Refresh the optional native viewer at a bounded rate.

        Genesis' default ``Scene.step`` refreshes the visualizer on every
        physics step.  That is useful for a tiny local demo but needlessly
        synchronizes the device when the physics rate is higher than the
        operator display rate.  Headless scenes have no visualizer and return
        immediately.  ``update_visualizer_on_step`` retains the legacy
        per-step behavior for direct callers and compatibility tests.
        """

        if self.update_visualizer_on_step or self.scene is None:
            return
        max_hz = float(self.visualizer_max_hz)
        if max_hz <= 0.0:
            return
        now = time.monotonic()
        period = 1.0 / max(1.0, max_hz)
        if now - float(self._last_visualizer_update_t) < period:
            return
        visualizer = getattr(self.scene, "visualizer", None)
        if getattr(visualizer, "defer_rigid_viewer_sync", False):
            # A busy render must not consume the deadline. Retry on the next
            # tick and wait after one more period so continuous draws cannot
            # starve the viewer. Paused edits still need a fresh pose.
            wait = now - self._last_visualizer_update_t >= 2 * period
            if visualizer.refresh_rigid_viewer(wait=wait, advanced=advanced, markers=self.viewer_markers):
                self._last_visualizer_update_t = now
            return
        if not advanced:
            return
        update = getattr(visualizer, "update", None)
        if not callable(update):
            return
        try:
            # ``force=False`` avoids the full visualizer reset path and lets
            # Genesis refresh an already-built native viewer in place.
            update(force=False, auto=True)
            self._last_visualizer_update_t = now
        except TypeError:
            try:
                update(False, True)
                self._last_visualizer_update_t = now
            except Exception:
                pass
        except Exception:
            pass

    def observe_go2_timing(self, name: str, duration_s: float) -> None:
        sink = self.go2_timing_sink
        if sink is None:
            return
        try:
            sink(str(name), max(0.0, float(duration_s)))
        except Exception:
            # Optional diagnostics must never affect physics or control.
            pass

    def sim_time_s(self, dt: float) -> float:
        return float(max(0, int(self.sim_step_count))) * float(dt)

    def sim_wall_elapsed_s(self) -> float:
        if int(self.sim_step_count) <= 0:
            return 0.0
        return max(0.0, float(time.perf_counter() - float(self._sim_wall_start_s)))

    def sim_realtime_factor(self, dt: float) -> float:
        wall = self.sim_wall_elapsed_s()
        if wall <= 1e-9:
            return 0.0
        return self.sim_time_s(float(dt)) / wall

    def pacing_deadline(self, dt: float, realtime_factor: float) -> float:
        factor = max(1e-6, float(realtime_factor))
        return float(self._sim_wall_start_s) + self.sim_time_s(float(dt)) / factor

    def uses_isolated_pacing(self, dt: float, realtime_factor: float) -> bool:
        return self._isolated_cpu_pacing and dt == .01 and realtime_factor == 1.0

    def throttle_realtime(self, dt: float, *, realtime_factor: float = 1.0,
                          feedback_due: bool = False) -> None:
        if self.scene is None or int(self.sim_step_count) <= 0:
            return
        target_wall = self.pacing_deadline(dt, realtime_factor)
        # A short spin absorbs ordinary sleep overshoot on the reserved core.
        # Keep the absolute deadline so the simulated clock never runs ahead.
        # Wake-up latency has a longer tail on telemetry publication steps.
        spin_s = 0.
        if self.uses_isolated_pacing(dt, realtime_factor):
            spin_s = .0007 if feedback_due else .0002
        delay_s = target_wall - time.perf_counter() - spin_s
        if delay_s > 0.0:
            time.sleep(delay_s)
        if spin_s:
            while time.perf_counter() < target_wall:
                pass

    def reset_environment(self, *, mapping_cfg: Optional[proto.SimMappingConfig] = None) -> None:
        cfg = mapping_cfg if mapping_cfg is not None else proto.SimMappingConfig()
        if self.lidar_worker is not None:
            self.lidar_worker.suspend()
        self._arm_mirror_active = False
        if self.scene is not None:
            try:
                self.scene.reset()
            except Exception as exc:
                raise RuntimeError(f"Genesis scene reset failed: {exc}") from exc
        if self.go2 is not None:
            self.go2.reset_locomotion()
        seen_entities: set[int] = set()
        for entity in (self.go2_entity, getattr(self.mover, "entity", None) if self.mover is not None else None):
            if entity is None:
                continue
            entity_id = id(entity)
            if entity_id in seen_entities:
                continue
            seen_entities.add(entity_id)
            try:
                entity.zero_all_dofs_velocity()
            except Exception:
                pass
        if self.mover is not None:
            if self.mover.hug_servo_active:
                self.mover.end_hug()
            self.mover.set_claw_closed(False)
        start_q = self.apply_spawn_arm_pose(cfg, hold_instant_frames=8)
        if self.go2 is not None:
            self.go2.set_arm_q_for_metrics(
                (
                    float(start_q.linear_m),
                    float(start_q.roll_rad),
                    float(start_q.theta1_rad),
                    float(start_q.theta2_rad),
                )
            )
        self.sim_step_count = 0
        self._sim_wall_start_s = time.perf_counter()
        self._last_camera_publish_t = 0.0
        self._last_observer_camera_publish_t = 0.0
        self._next_camera_publish_sim_t = 0.0
        self._next_observer_camera_publish_sim_t = 0.0
        self._latest_camera_axes = None
        self.viewer_markers = None
        self._last_visualizer_update_t = 0.0
        self._camera_dof_indices = ()
        self._camera_measured_names = ()
        self._camera_pose_reader = None
        self._camera_measured_entity = None
        self._tip_link_binding = None
        self._camera_joint_position_cache.clear()
        self._camera_root_pos_cache = None
        self._camera_root_quat_cache = None
        self.camera_render_epoch += 1
        if self.lidar_worker is not None:
            self.lidar_worker.reset(self.camera_render_epoch)
        if self.camera_render_worker is not None:
            self.camera_render_worker.bump_epoch()
        print(
            "[sim] environment reset | u=(%.1f, %.1f, %.1f, %.1f) q=(%.4f, %.4f, %.4f, %.4f)"
            % (
                proto.DEFAULT_START_CONTROL_U.u_linear,
                proto.DEFAULT_START_CONTROL_U.u_roll,
                proto.DEFAULT_START_CONTROL_U.u_s1,
                proto.DEFAULT_START_CONTROL_U.u_s2,
                start_q.linear_m,
                start_q.roll_rad,
                start_q.theta1_rad,
                start_q.theta2_rad,
            )
        )

    def maybe_publish_camera(
        self,
        *,
        arm_q: Optional[tuple[float, float, float, float]],
        max_hz: float,
        sim_time_s: Optional[float] = None,
        force: bool = False,
        rgb_enabled: bool = True,
        depth_enabled: bool = True,
        request_wall_s: Optional[float] = None,
        snapshot_factory: Optional[Callable[..., CameraStateSnapshot]] = None,
    ) -> bool:
        if not self.hand_eye_enabled:
            return False
        due, period, now_mono = _camera_publish_due(
            last_wall_s=float(self._last_camera_publish_t),
            request_wall_s=request_wall_s,
            next_sim_s=float(self._next_camera_publish_sim_t),
            max_hz=max_hz,
            sim_time_s=sim_time_s,
            force=force,
        )
        if not due:
            return False
        if self.camera_render_worker is not None:
            section = self.scene_section
            if section:
                started = time.perf_counter()
            snapshot = (snapshot_factory or self._capture_camera_pose)(
                arm_q=arm_q,
                sim_time_s=sim_time_s,
                mock_snapshot=self._render_mock_snapshot,
            )
            if section:
                section("hand_eye_snapshot", started)
            accepted = self._submit_camera_pose("hand_eye_preview", snapshot, force=force)
            if accepted:
                self._last_camera_publish_t = now_mono
                if sim_time_s is not None:
                    self._next_camera_publish_sim_t = _advance_capture_deadline(
                        self._next_camera_publish_sim_t,
                        float(sim_time_s),
                        period,
                    )
            return bool(accepted)
        try:
            captured_at = None
            if snapshot_factory is not None:
                # In synchronous diagnostics the scene is still at the
                # same tick as the independently scheduled LiDAR sample.
                ticket = snapshot_factory(arm_q=arm_q, sim_time_s=sim_time_s,
                                          mock_snapshot=self._render_mock_snapshot)
                captured_at = getattr(ticket, "metadata", ticket).capture_time_s
            if self.mover is not None and (arm_q is not None or snapshot_factory is not None):
                q=self.mover.measured_4dof_q()
                arm_q=(q.linear_m,q.roll_rad,q.theta1_rad,q.theta2_rad)
            frame = self.eye_camera.capture(
                arm_q=arm_q,
                ts=time.time() if captured_at is None else captured_at,
                rgb_enabled=bool(rgb_enabled),
                depth_enabled=bool(depth_enabled),
                prefer_gpu=bool(self.camera_gpu_convert),
                timing_sink=self.camera_timing_sink,
            )
            axes = (
                getattr(frame, "camera_world_origin", None),
                getattr(frame, "camera_world_look", None),
                getattr(frame, "camera_world_right", None),
            )
            if all(value is not None for value in axes):
                self._latest_camera_axes = tuple(
                    np.asarray(value, dtype=float).reshape(3) for value in axes
                )
            if self.frame_dispatcher is not None:
                self.frame_dispatcher.submit("hand_eye_preview", frame)
            else:
                if self.frame_hub is not None:
                    self.frame_hub.publish("rgbd", frame)
                    self.frame_hub.publish("hand_eye_preview", frame)
                if self.video_mailboxes is not None:
                    mailbox = self.video_mailboxes.get("hand_eye_preview")
                    if mailbox is not None and getattr(frame, "color_bgr", None) is not None:
                        try:
                            mailbox.publish(frame.color_bgr)
                        except Exception as exc:
                            print(f"[sim-media] hand-eye mailbox rejected frame: {exc}")
            self._submit_rgbd("hand_eye_preview", frame)
            self._last_camera_publish_t = now_mono
            if sim_time_s is not None:
                self._next_camera_publish_sim_t = _advance_capture_deadline(
                    self._next_camera_publish_sim_t,
                    float(sim_time_s),
                    period,
                )
            return True
        except Exception as exc:
            self._report_camera_failure("hand_eye_preview", exc)
            return False

    def maybe_publish_observer_camera(
        self,
        *,
        max_hz: float,
        sim_time_s: Optional[float] = None,
        force: bool = False,
        snapshot_factory: Optional[Callable[..., CameraStateSnapshot]] = None,
    ) -> bool:
        if not self.observer_enabled:
            return False
        due, period, now_mono = _camera_publish_due(
            last_wall_s=float(self._last_observer_camera_publish_t),
            next_sim_s=float(self._next_observer_camera_publish_sim_t),
            max_hz=max_hz,
            sim_time_s=sim_time_s,
            force=force,
        )
        if not due:
            return False
        if self.camera_render_worker is not None:
            section = self.scene_section
            if section:
                started = time.perf_counter()
            snapshot = (snapshot_factory or self._capture_camera_pose)(
                arm_q=None,
                sim_time_s=sim_time_s,
                mock_snapshot=self._render_mock_snapshot,
            )
            if section:
                section("observer_snapshot", started)
            accepted = self._submit_camera_pose("observer", snapshot, force=force)
            if accepted:
                self._last_observer_camera_publish_t = now_mono
                if sim_time_s is not None:
                    self._next_observer_camera_publish_sim_t = _advance_capture_deadline(
                        self._next_observer_camera_publish_sim_t,
                        float(sim_time_s),
                        period,
                    )
            return bool(accepted)
        try:
            frame = self.observer_camera.capture(
                ts=time.time(),
                rgb_enabled=True,
                depth_enabled=False,
                prefer_gpu=bool(self.camera_gpu_convert),
                force_render=bool(force),
                timing_sink=self.camera_timing_sink,
            )
            if self.frame_dispatcher is not None:
                self.frame_dispatcher.submit("observer", frame)
            else:
                if self.frame_hub is not None:
                    self.frame_hub.publish("observer", frame)
                if self.video_mailboxes is not None:
                    mailbox = self.video_mailboxes.get("observer")
                    if mailbox is not None and getattr(frame, "color_bgr", None) is not None:
                        try:
                            mailbox.publish(frame.color_bgr)
                        except Exception as exc:
                            print(f"[sim-media] observer mailbox rejected frame: {exc}")
            self._submit_rgbd("observer", frame)
            self._last_observer_camera_publish_t = now_mono
            if sim_time_s is not None:
                self._next_observer_camera_publish_sim_t = _advance_capture_deadline(
                    self._next_observer_camera_publish_sim_t,
                    float(sim_time_s),
                    period,
                )
            return True
        except Exception as exc:
            self._report_camera_failure("observer", exc)
            return False

    def _dispatch_video_frame(self, stream: str, frame: Any) -> None:
        """Publish a rendered frame to latest-only in-process media sinks."""

        name = str(stream)
        if self.frame_hub is not None:
            if name == "hand_eye_preview":
                # RGB-D consumers and the hand-eye preview intentionally share
                # the same rendered frame, as they did before dispatching was
                # introduced.  FrameHub only stores references and is bounded.
                self.frame_hub.publish("rgbd", frame)
                self.frame_hub.publish("hand_eye_preview", frame)
            elif name == "observer":
                self.frame_hub.publish("observer", frame)
        if self.video_mailboxes is None:
            return
        mailbox = self.video_mailboxes.get(name)
        color = getattr(frame, "color_bgr", None)
        if mailbox is not None and color is not None:
            mailbox.publish(color)

    def _rgbd_publisher(self, stream: str):
        if stream == "hand_eye_preview":
            return self.camera_publisher
        if stream == "observer":
            return self.observer_camera_publisher
        return None

    def _submit_rgbd(self, stream: str, frame: Any) -> None:
        # The preview and observer share a dispatcher, but only streams
        # with a DDS sink should wake it or participate in its barrier.
        publisher = self._rgbd_publisher(stream)
        if publisher is None:
            return
        if self.rgbd_dispatcher is not None:
            self.rgbd_dispatcher.submit(stream, frame)
        else:
            publisher.publish(frame)

    def _dispatch_rgbd_frame(self, stream: str, frame: Any) -> None:
        """Publish the typed RGB-D sample outside the Genesis loop."""

        publisher = self._rgbd_publisher(str(stream))
        if publisher is not None:
            publisher.publish(frame)

    def _report_camera_failure(
        self, stream: str, exc: Exception, *, reason: str = "capture/publish failed"
    ) -> None:
        name = str(stream)
        if name in self._camera_failures:
            return
        self._camera_failures.add(name)
        detail = str(exc).replace("\n", " ").replace("\r", " ").strip()
        print(
            f"[sim-camera] stream={name} {reason}: "
            f"{detail[:512] or type(exc).__name__}",
            flush=True,
        )

    @staticmethod
    def _dispatch_error(stream: str, exc: Exception) -> None:
        detail = str(exc).replace("\n", " ").strip()[:512]
        print(
            f"[sim-media] frame dispatch failed stream={stream} "
            f"reason={detail or type(exc).__name__}",
            flush=True,
        )

    def configure_frame_dispatchers(self) -> None:
        """Create transport workers after camera publishers are initialized."""

        if self.frame_dispatcher is None and (
            self.frame_hub is not None or self.video_mailboxes is not None
        ):
            self.frame_dispatcher = FrameDispatchWorker(
                ("hand_eye_preview", "observer"),
                self._dispatch_video_frame,
                name="sim-video-dispatch",
                on_error=self._dispatch_error,
            )
        if self.rgbd_dispatcher is None and (
            self.camera_publisher is not None
            or self.observer_camera_publisher is not None
        ):
            self.rgbd_dispatcher = FrameDispatchWorker(
                ("hand_eye_preview", "observer"),
                self._dispatch_rgbd_frame,
                name="sim-rgbd-dispatch",
                on_error=self._dispatch_error,
            )

    def suspend_camera_delivery(self) -> None:
        with self._camera_delivery_lock:
            self._camera_delivery_suspended = True
            self._staged_camera_frames.clear()
            # An admitted callback may still be handing off to the old
            # dispatchers. Do not detach them or clear their sinks under it.
            if not self._camera_delivery_lock.wait_for(
                lambda: not self._camera_callbacks_in_flight, timeout=2.0
            ):
                raise RuntimeError("camera callback did not stop before scene rebuild")

    def staged_camera_streams(self) -> set[str]:
        with self._camera_delivery_lock:
            return set(self._staged_camera_frames)

    def resume_camera_delivery(self) -> None:
        # Only the physics owner suspends/resumes. Keep the receiver staging
        # its latest frame per stream until all approved frames have gone
        # first. No new capture requests are issued during this handover.
        while True:
            with self._camera_delivery_lock:
                if not self._staged_camera_frames:
                    self._camera_delivery_suspended = False
                    return
                frames, self._staged_camera_frames = self._staged_camera_frames, {}
            for name, frame in frames.items():
                self._deliver_camera_frame(name, frame)

    def camera_axes_world(self, *, hand_eye_path: str, parent_link: str = "node9") -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self._latest_camera_axes is not None:
            return tuple(axis.copy() for axis in self._latest_camera_axes)
        if self.camera_render_worker is not None:
            # Do not fall through to Genesis camera.get_transform() from the
            # physics process while the async worker is warming up.
            return None
        if self.eye_camera is not None:
            axes = self.eye_camera.camera_axes_world()
            if axes is not None:
                origin, look, right = axes
                return (
                    np.asarray(origin, dtype=float).reshape(3),
                    np.asarray(look, dtype=float).reshape(3),
                    np.asarray(right, dtype=float).reshape(3),
                )
        if self.mover is None:
            return None
        try:
            from elesim_sim.vision.sim_camera.pose import camera_axes_from_genesis_link

            return camera_axes_from_genesis_link(
                self.mover.entity,
                hand_eye_path=str(hand_eye_path),
                parent_link=str(parent_link),
            )
        except Exception as exc:
            self._report_camera_failure("hand_eye_axes", exc, reason="pose feedback failed")
            return None

    def start_frame_dispatchers(self) -> None:
        """Start transport-only workers after Genesis publishers exist."""

        if self.camera_render_worker is not None and self.hand_eye_enabled and self._pose_dispatch is None:
            self._pose_dispatch = FrameDispatchWorker(
                ("hand_eye_preview", "observer"), self._finish_camera_pose,
                name="sim-camera-pose", on_error=self._dispatch_error,
            )
            self._pose_dispatch.start()
        if self.frame_dispatcher is not None:
            self.frame_dispatcher.start()
        if self.rgbd_dispatcher is not None:
            self.rgbd_dispatcher.start()

    def close_frame_dispatchers(self, *, strict: bool = False, keep_camera_worker: bool = False) -> None:
        """Stop transport workers before their publishers are closed."""

        if self._pose_dispatch is not None:
            self._pose_dispatch.close()
            if strict and self._pose_dispatch.alive:
                raise RuntimeError("camera pose worker did not stop before scene rebuild")
            self._pose_dispatch = None
        if self.camera_render_worker is not None and not keep_camera_worker:
            self.camera_render_worker.close()
            self.camera_render_worker = None

        if self.frame_dispatcher is not None:
            self.frame_dispatcher.close()
        if self.rgbd_dispatcher is not None:
            self.rgbd_dispatcher.close()
        if strict and any(worker is not None and worker.alive
                          for worker in (self.frame_dispatcher, self.rgbd_dispatcher)):
            raise RuntimeError("old frame dispatcher did not stop before scene rebuild")

    def close_camera_publishers(self) -> None:
        """Close camera publishers and report cleanup failures once."""

        failures: list[str] = []
        for attr in ("lidar_worker", "camera_publisher", "observer_camera_publisher"):
            publisher = getattr(self, attr)
            if publisher is None:
                continue
            try:
                publisher.close()
                report = getattr(publisher, "diagnostics", None)
                if callable(report):
                    print(f"[sim-camera] {attr} {report()}", flush=True)
            except Exception as exc:
                failures.append(f"{attr}: {exc}")
            finally:
                setattr(self, attr, None)
        if failures:
            print(
                "[sim-media] camera publisher cleanup failed: "
                + "; ".join(failures)[:512],
                flush=True,
            )

    def flush_video_frame(self, stream: str, *, timeout_s: float = 1.0) -> bool:
        """Synchronize one startup frame with the WebRTC mailbox."""

        name = str(stream)
        deadline = time.monotonic() + max(0.01, float(timeout_s))
        if self.camera_render_worker is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            if not self.camera_render_worker.wait_for_frame(
                name, timeout_s=remaining
            ):
                return False

        for dispatcher_name, dispatcher in (
            ("video", self.frame_dispatcher),
            ("rgbd", self.rgbd_dispatcher),
        ):
            if dispatcher is None:
                continue
            if dispatcher_name == "rgbd" and self._rgbd_publisher(name) is None:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0.0 or not dispatcher.flush(
                name, timeout_s=remaining
            ):
                return False
            stats = dispatcher.stats().get(name, {})
            print(
                "[sim-media] stream=%s dispatcher=%s submitted=%s processed=%s"
                % (
                    name,
                    dispatcher_name,
                    int(stats.get("submitted", 0)),
                    int(stats.get("processed", 0)),
                ),
                flush=True,
            )
        return True


class RateLimiter:
    def __init__(self, max_rate: np.ndarray):
        self._max_rate = np.array(max_rate, dtype=float)

    def step(self, q_cmd: np.ndarray, q_target: np.ndarray, dt: float) -> np.ndarray:
        dq = q_target - q_cmd
        max_step = self._max_rate * dt
        dq_clamped = np.clip(dq, -max_step, +max_step)
        return q_cmd + dq_clamped


def _clip_arm_scalar(value: float, low: float, high: float) -> float:
    """Limit a single command without constructing zero-dimensional arrays."""
    # NumPy versions choose different signs for zero on an exact boundary.
    if not low <= high or (value == 0. and (low == 0. or high == 0.)):
        return float(np.clip(value, low, high))
    if value < low:
        return float(low)
    if value > high:
        return float(high)
    return float(value)


class SimMover:
    def __init__(
        self,
        entity,
        params: SimParam,
        limit: JointLimit,
        n_nodes: int,
        n_seg: Optional[int] = None,
        *,
        linear_joint_name: str = "j_plate_housing",
        roll_joint_name: str = "base_roll_x",
        bend_joint_names: Optional[List[str]] = None,
        control_mode: str = 'kinematic',
        position_gains=None,
        motor_settings=None,
        mapping_cfg=None,
    ):
        self.entity = entity
        if control_mode not in {'ideal','kinematic','position'}:raise ValueError('unknown arm control mode')
        self._ideal_step_start = None
        self._ideal_timed_sweep = False
        self._restored_ideal_command = None
        self._stationary_hold = False
        if n_nodes == 10:
            if n_seg not in (None, 5):
                raise ValueError("arm requires two five-node bends")
            control_mode = "position"
        self.default_control_mode = control_mode
        self.control_mode=control_mode
        self._physical_limits = None
        self._released_reference = None
        self._handoff_first_tick = False
        self.position_gains=position_gains
        self._actuator=None
        self.p = params
        self.limit = limit
        self.n_nodes = int(n_nodes)
        self.n_seg = int(n_seg) if n_seg is not None else (self.n_nodes // 2)
        self._linear_joint_name = str(linear_joint_name)
        self._roll_joint_name = str(roll_joint_name)
        self._bend_joint_names = (
            [str(x) for x in bend_joint_names]
            if bend_joint_names is not None
            else [f"bend_{i}" for i in range(self.n_nodes)]
        )

        bend_names = [self._linear_joint_name, self._roll_joint_name] + list(self._bend_joint_names)

        pairs: List[Tuple[int, str]] = []
        for name in bend_names:
            j = self.entity.get_joint(name)
            idx = getattr(j, "dofs_idx_local")
            pairs.append((_as_single_dof_index(idx), name))

        pairs.sort(key=lambda t: int(t[0]))
        self.joint_names: List[str] = [n for _, n in pairs]
        self.dofs_idx_local: List[int] = [int(i) for i, _ in pairs]

        self._name2pos: Dict[str, int] = {n: k for k, n in enumerate(self.joint_names)}
        self._linear_pos: Optional[int] = self._name2pos.get(self._linear_joint_name)
        self._bend_pos: List[int] = [self._name2pos[name] for name in self._bend_joint_names]

        self.arm_projection = ArmProjection(self._linear_pos, self.idx_roll(), tuple(self._bend_pos), self.n_seg)
        self.bend_lim = float(limit.bend_lim_rad())
        if mapping_cfg is None:
            mapping_cfg = build_mapping_config(limit, ArmMappingConfig())
        self.command_rates = command_rates(params, mapping_cfg)
        self.motors = None
        if self.n_nodes == 10:
            from elesim_sim.robot.arm.xm540 import MotorBank, MotorSettings
            self.motors = MotorBank(params,mapping_cfg,self.command_rates,motor_settings or MotorSettings())
        linear, roll, seg1, seg2 = self.command_rates
        rates = {self._linear_joint_name: linear, self._roll_joint_name: roll}
        rates.update({name: seg1 if i < self.n_seg else seg2 for i, name in enumerate(self._bend_joint_names)})
        self._rate = RateLimiter([rates[name] for name in self.joint_names])

        self._direct_tensor_options = {}
        try:
            raw0 = self.entity.get_dofs_position(dofs_idx_local=self.dofs_idx_local)
            if hasattr(raw0, "detach"):
                self._direct_tensor_options = dict(device=raw0.device, dtype=raw0.dtype)
            q0 = _to_numpy_1d(raw0)
            if q0.shape[0] != len(self.dofs_idx_local):
                q0 = q0[: len(self.dofs_idx_local)]
            self._q_cmd = q0.copy()
        except Exception:
            self._q_cmd = np.zeros(len(self.dofs_idx_local), dtype=float)

        self._last_q_target: Optional[np.ndarray] = None
        self._last_q_target_cmd: Optional[Tuple[float, float, float, float]] = None
        self._claw_left_idx: Optional[int] = None
        self._claw_right_idx: Optional[int] = None
        self._claw_closed: bool = False
        self._claw_left_cmd: float = 0.0
        self._claw_right_cmd: float = 0.0
        self._claw_left_target: float = 0.0
        self._claw_right_target: float = 0.0
        self._claw_rate: float = 0.08
        for joint_name, attr_name in (
            ("j_gripper_base_claw_left", "_claw_left_idx"),
            ("j_gripper_base_claw_right", "_claw_right_idx"),
        ):
            try:
                j = self.entity.get_joint(joint_name)
                setattr(self, attr_name, _as_single_dof_index(getattr(j, "dofs_idx_local")))
            except Exception:
                setattr(self, attr_name, None)
        if control_mode == 'ideal':
            self._physical_limits = self._read_physical_limits()
        if control_mode=='position':self._configure_actuator()
        else:self._apply_claw_direct(self._claw_left_cmd, self._claw_right_cmd)

    def _read_physical_limits(self):
        limits = self.entity.get_dofs_limit(dofs_idx_local=self.dofs_idx_local)
        return tuple(_to_numpy_1d(value).copy() for value in limits)

    @property
    def hug_servo_active(self):
        return self.default_control_mode == 'ideal' and self.control_mode == 'position'

    def begin_hug(self):
        if self.control_mode != 'ideal':
            return
        measured = _to_numpy_1d(self.entity.get_dofs_position(dofs_idx_local=self._direct_dof_indices))
        self._release_stationary_hold()
        self._configure_actuator()
        self.entity.set_dofs_limit(*self._physical_limits, dofs_idx_local=self.dofs_idx_local)
        self._actuator.command(measured)
        self._q_cmd = measured[:len(self.dofs_idx_local)].copy()
        self.control_mode = 'position'
        self._restored_ideal_command = None
        self._ideal_step_start = self._released_reference = None
        self._handoff_first_tick = True

    def released_on_floor(self, obj, floor_links):
        """Inspect the last solved contacts before any direct joint write."""
        if not floor_links:
            return False
        contacts = obj.get_contacts(exclude_self_contact=False, is_padded=True)
        valid = _to_numpy_1d(contacts['valid_mask']).astype(bool)
        sides = [_to_numpy_1d(contacts[key])[valid] for key in ('link_a', 'link_b')]
        robot = [link.idx for link in self.entity.links]
        if any(np.isin(side, robot).any() for side in sides):
            return False
        on_floor = np.isin(sides[0], floor_links) | np.isin(sides[1], floor_links)
        force = _to_numpy_1d(contacts['force_a']).reshape(-1, 3)[valid]
        if not np.any(on_floor & (np.linalg.norm(force, axis=1) > 1e-4)):
            return False
        speed = _to_numpy_1d(self.entity.get_dofs_velocity(dofs_idx_local=self._direct_dof_indices))
        limits = np.full(len(speed), .015)
        limits[self._linear_pos] = .001
        limits[len(self.dofs_idx_local):] = .001
        return (np.all(abs(speed) <= limits) and self._last_q_target is not None
                and np.all(abs(self._q_cmd - self._last_q_target) < 1e-8))

    def end_hug(self):
        if not self.hug_servo_active:
            return
        values = _to_numpy_1d(self.entity.get_dofs_position(dofs_idx_local=self._direct_dof_indices))
        q = values[:len(self.dofs_idx_local)].copy()
        claws = iter(values[len(q):])
        if self._claw_left_idx is not None:
            self._claw_left_cmd = next(claws)
        if self._claw_right_idx is not None:
            self._claw_right_cmd = next(claws)
        self._actuator.disable()
        self._actuator = None
        self.control_mode = 'ideal'
        self._q_cmd = q
        self._released_reference = self._last_q_target_cmd
        self._last_q_target = None
        self._handoff_first_tick = False
        self.entity.set_dofs_limit(q, q, dofs_idx_local=self.dofs_idx_local)

    def _configure_actuator(self):
        from elesim_sim.robot.arm.actuation import PositionActuator,PositionGains
        prismatic=[self.dofs_idx_local[self._linear_pos]]
        prismatic += [i for i in (self._claw_left_idx,self._claw_right_idx) if i is not None]
        groups=()
        if self.n_nodes==10:
            from elesim_sim.robot.arm.gear_chain import bend_groups, bind_gears
            bind_gears(self.entity, self._bend_joint_names, self.p)
            groups=bend_groups(self._bend_pos)
            self.entity.set_dofs_armature(np.full(10, .01),
                dofs_idx_local=[self.dofs_idx_local[i] for i in self._bend_pos])
        self._actuator=PositionActuator(self.entity,list(self._direct_dof_indices),prismatic,
            self.position_gains or PositionGains(), roll_dof=self.dofs_idx_local[self.idx_roll()],
            groups=groups, dt=self.p.dt, motors=self.motors)

    def rebind_entity(self, entity) -> None:
        indices = [_as_single_dof_index(entity.get_joint(name).dofs_idx_local)
                   for name in self.joint_names]
        if indices != self.dofs_idx_local:
            raise ValueError("scene rebuild changed arm joint topology")
        self.entity = entity
        self._direct_position_key = None
        self._stationary_hold = False
        self._restored_ideal_command = None
        self._released_reference = None
        self._actuator = None
        if self.default_control_mode == 'ideal':
            self._physical_limits = self._read_physical_limits()
        self._ideal_step_start = None
        if self.control_mode=='position':self._configure_actuator()
        self._q_cmd = self.get_dofs_position().copy()
        self._last_q_target = self._last_q_target_cmd = None

    def idx_roll(self) -> Optional[int]:
        return self._name2pos.get(self._roll_joint_name, None)

    def idx_linear(self) -> Optional[int]:
        return self._linear_pos

    def bend_indices(self) -> List[int]:
        return list(self._bend_pos)

    def dof_names(self) -> List[str]:
        return list(self.joint_names)

    def dof_count(self) -> int:
        return int(len(self.joint_names))

    @cached_property
    def _arm_indices(self):
        return self._direct_dof_indices[:len(self.dofs_idx_local)]

    def get_dofs_position(self) -> np.ndarray:
        raw = self.entity.get_dofs_position(dofs_idx_local=self._arm_indices)
        q = _to_numpy_1d(raw)
        if q.shape[0] != len(self.dofs_idx_local):
            q = q[: len(self.dofs_idx_local)]
        return q

    def get_last_target_full(self) -> Optional[np.ndarray]:
        return None if self._last_q_target is None else self._last_q_target.copy()

    def get_last_command_full(self) -> np.ndarray:
        return self._q_cmd.copy()

    def camera_joint_position_map(self) -> dict[str, float]:
        """Return the latest commanded arm pose without touching Genesis."""

        values = np.asarray(self._q_cmd, dtype=float).reshape(-1)
        result = {
            str(name): float(values[index])
            for index, name in enumerate(self.joint_names)
            if index < values.size
        }
        if self._claw_left_idx is not None:
            result["j_gripper_base_claw_left"] = float(self._claw_left_cmd)
        if self._claw_right_idx is not None:
            result["j_gripper_base_claw_right"] = float(self._claw_right_cmd)
        return result

    def current_4dof_q(self) -> proto.SimQ:
        return self.four_dof_q(self._q_cmd)

    def measured_4dof_q(self) -> proto.SimQ:
        """Actual joint positions; command cache is not measurement feedback."""
        return self.four_dof_q(self.get_dofs_position())

    def four_dof_q(self, values) -> proto.SimQ:
        linear, roll, first, second = self.arm_projection.angles(values)
        return proto.SimQ(linear_m=linear, roll_rad=roll, theta1_rad=first, theta2_rad=second)

    def _apply_all_direct(self, q_target: np.ndarray, *, velocity=None) -> None:
        if self._actuator is not None:self._actuator.disable()
        values = list(np.asarray(q_target, dtype=float).reshape(-1))
        for index, value in (
            (self._claw_left_idx, self._claw_left_cmd),
            (self._claw_right_idx, self._claw_right_cmd),
        ):
            if index is not None:
                values.append(float(value))
        # Genesis defaults to clearing every DOF, including the floating base
        # and legs of the merged GO2+arm. Only reset the kinematic arm DOFs.
        # The position write below refreshes both pose and velocity FK, so defer
        # the velocity-only refresh until that single coherent final update.
        solver = getattr(self.entity, "_solver", None)
        direct = self._direct_dof_indices
        if (velocity is None and isinstance(direct, range) and hasattr(solver, "write_prescribed")
                and self._direct_zero_velocity.is_cuda
                and solver.write_prescribed(self.entity._dof_start + direct.start, values)):
            return
        self.entity.set_dofs_velocity(
            self._direct_zero_velocity if velocity is None else velocity, dofs_idx_local=self._direct_dof_indices, skip_forward=True
        )
        from torch import as_tensor

        # The target was already staged before physics. Reuse it on restore
        # only when all arm and claw values still match.
        key = tuple(values)
        if getattr(self, '_direct_position_key', None) != key:
            self._direct_position = as_tensor(np.asarray(values, dtype=float), **self._direct_tensor_options)
            self._direct_position_key = key
        self.entity.set_dofs_position(
            self._direct_position,
            dofs_idx_local=self._direct_dof_indices, zero_velocity=False
        )

    @cached_property
    def _direct_dof_indices(self) -> range | list[int]:
        indices = list(self.dofs_idx_local)
        indices.extend(int(i) for i in (self._claw_left_idx, self._claw_right_idx) if i is not None)
        # Preserve arbitrary joint order. A contiguous range lets Genesis use
        # its slice path without staging a fresh GPU index array per write.
        if indices and indices[0] >= 0 and all(
            index == indices[0] + offset for offset, index in enumerate(indices)
        ):
            return range(indices[0], indices[0] + len(indices))
        return indices

    @cached_property
    def _direct_zero_velocity(self):
        from torch import as_tensor

        # Reuse the immutable zero command on the solver's own device.
        return as_tensor(np.zeros(len(self._direct_dof_indices)), **self._direct_tensor_options)

    @cached_property
    def _ideal_substep_tolerance(self):
        from torch import as_tensor

        tolerance = np.full(len(self._direct_dof_indices), 5e-5)
        roll = self.idx_roll()
        if roll is not None:
            tolerance[roll] = .0015  # One tenth of the certified roll tracking allowance.
        return as_tensor(tolerance, **self._direct_tensor_options)

    def _apply_claw_direct(self, left_value: float, right_value: float) -> None:
        if self._claw_left_idx is not None:
            self.entity.set_dofs_position(np.array([left_value], dtype=float), dofs_idx_local=[self._claw_left_idx], zero_velocity=False)
            self.entity.set_dofs_velocity(np.zeros(1), dofs_idx_local=[self._claw_left_idx])
        if self._claw_right_idx is not None:
            self.entity.set_dofs_position(np.array([right_value], dtype=float), dofs_idx_local=[self._claw_right_idx], zero_velocity=False)
            self.entity.set_dofs_velocity(np.zeros(1), dofs_idx_local=[self._claw_right_idx])

    def _step_claws(self) -> None:
        max_step = float(self._claw_rate) * float(self.p.dt)
        self._claw_left_cmd = _clip_arm_scalar(
            self._claw_left_target, self._claw_left_cmd - max_step, self._claw_left_cmd + max_step)
        self._claw_right_cmd = _clip_arm_scalar(
            self._claw_right_target, self._claw_right_cmd - max_step, self._claw_right_cmd + max_step)

    def set_claw_closed(self, closed: bool) -> None:
        self._claw_closed = bool(closed)
        self._claw_left_target = -0.02 if self._claw_closed else 0.0
        self._claw_right_target = 0.02 if self._claw_closed else 0.0

    def target_from_4dof(self, linear_m: float, roll: float, theta1: float, theta2: float) -> np.ndarray:
        linear = _clip_arm_scalar(float(linear_m), -proto.LINEAR_TRAVEL_M, 0.0)
        rl = _clip_arm_scalar(float(roll), self.limit.roll_min_rad(), self.limit.roll_max_rad())
        t1 = _clip_arm_scalar(float(theta1), -self.bend_lim, +self.bend_lim)
        t2 = _clip_arm_scalar(float(theta2), -self.bend_lim, +self.bend_lim)
        vals: Dict[str, float] = {self._linear_joint_name: linear, self._roll_joint_name: rl}
        for i in range(self.n_nodes):
            base = t1 if i < self.n_seg else t2
            vals[self._bend_joint_names[i]] = base

        return np.array([vals[n] for n in self.joint_names], dtype=float)

    def control_4dof(self, linear_m: float, roll: float, theta1: float, theta2: float, *,
                     linear_velocity_m_s: float = 0.0, roll_velocity_rad_s: float = 0.0,
                     transport_hold: bool = False, timed_velocity=None, automatic: bool = False):
        if self._handoff_first_tick:
            self._handoff_first_tick = False
            return self._q_cmd.copy()
        if self.control_mode == "ideal":
            if self._released_reference == (linear_m, roll, theta1, theta2):
                self._step_claws()
                return self._q_cmd.copy()
            # The preceding physics step already restored these exact joints.
            # Consume the proof once; moving claws still need their next increment.
            restored = self._restored_ideal_command
            self._restored_ideal_command = None
            if restored == ((linear_m, roll, theta1, theta2), self._claw_left_target, self._claw_right_target):
                if not self._stationary_hold and getattr(self.entity, "supports_stationary_dofs", False):
                    values = list(self._q_cmd)
                    values.extend(v for i, v in ((self._claw_left_idx, self._claw_left_cmd),
                                                 (self._claw_right_idx, self._claw_right_cmd)) if i is not None)
                    self.entity.prescribe_stationary_dofs(values, self._direct_dof_indices)
                    self._stationary_hold = True
                return self._q_cmd.copy()
            start = self._q_cmd if self._ideal_step_start is None else self._ideal_step_start
            target = self.set_4dof_instant(linear_m, roll, theta1, theta2)
            self._ideal_timed_sweep = timed_velocity is not None
            if not np.array_equal(start, target):
                self._ideal_step_start = start
            return target
        q_target = self.target_from_4dof(linear_m, roll, theta1, theta2)
        self._last_q_target = q_target
        self._last_q_target_cmd = (float(linear_m), float(roll), float(theta1), float(theta2))
        if self.motors is not None:
            position = self._q_cmd
            if (automatic and self.motors.automatic_reference is None
                    and self.motors.settings.automatic_goal == 'step_ticks_v1'):
                # A manual endpoint may still be in flight when automation takes over.
                position = self.get_dofs_position()
            previous = np.asarray(self.arm_projection.angles(position))
            goal = np.asarray(self.arm_projection.angles(q_target))
            ref = (self.motors.step(previous, goal, automatic=True) if automatic
                   else self.motors.step(previous, goal))
            self._q_cmd = self.target_from_4dof(*ref)
            timed_velocity = self.motors.velocity
        else:
            self._q_cmd = self._rate.step(self._q_cmd, q_target, dt=float(self.p.dt))
        self._step_claws()
        if self._actuator is None:self._apply_all_direct(self._q_cmd)
        else:
            self._actuator.set_transport_hold(transport_hold)
            values=list(self._q_cmd)
            values.extend(value for index,value in ((self._claw_left_idx,self._claw_left_cmd),
                (self._claw_right_idx,self._claw_right_cmd)) if index is not None)
            if timed_velocity is not None:
                velocity = np.clip(timed_velocity, np.negative(self.command_rates), self.command_rates)
                per_dof = np.zeros(len(values))
                per_dof[self._linear_pos], per_dof[self.idx_roll()] = velocity[:2]
                per_dof[self._bend_pos[:self.n_seg]] = velocity[2]
                per_dof[self._bend_pos[self.n_seg:]] = velocity[3]
                self._actuator.command_trajectory(values, per_dof)
                return q_target.copy()
            linear_limit = self.command_rates[0]
            self._actuator.command(values, linear_velocity_m_s=float(np.clip(
                linear_velocity_m_s, -linear_limit, linear_limit)),
                roll_velocity_rad_s=float(np.clip(roll_velocity_rad_s, -self.command_rates[1], self.command_rates[1])))

        return q_target.copy()

    def _release_stationary_hold(self):
        if self._stationary_hold:
            self.entity.control_dofs_force(self._direct_zero_velocity, dofs_idx_local=self._direct_dof_indices)
            self._stationary_hold = False

    def set_4dof_instant(self, linear_m: float, roll: float, theta1: float, theta2: float) -> np.ndarray:
        self._release_stationary_hold()
        self._restored_ideal_command = None
        self._released_reference = None
        q_target = self.target_from_4dof(linear_m, roll, theta1, theta2)
        self._ideal_step_start = None
        if self.control_mode == "ideal" and not np.array_equal(self._last_q_target, q_target):
            # Keep prescribed arm joints constrained during the contact solve as
            # well as at the published step boundary. Base and legs stay free.
            if self._direct_zero_velocity.is_cuda:
                from torch import as_tensor
                bounds = as_tensor(q_target, **self._direct_tensor_options)
                self.entity.set_dofs_limit(bounds, bounds, dofs_idx_local=self._arm_indices)
            else:
                self.entity.set_dofs_limit(q_target, q_target, dofs_idx_local=self.dofs_idx_local)
        self._last_q_target = q_target
        self._last_q_target_cmd = (float(linear_m), float(roll), float(theta1), float(theta2))
        self._q_cmd = q_target.copy()
        self._step_claws()
        self._apply_all_direct(q_target)
        return q_target.copy()

    def step_moving_ideal_arm(self, scene, step_options):
        """Give each Genesis contact solve the incoming arm pose and its velocity."""
        from torch import as_tensor

        sim = scene.sim
        start, end = self._ideal_step_start, self._q_cmd
        count = sim.substeps
        increment = (end - start) / count
        arm_size = len(start)
        width = len(self._direct_dof_indices)
        # All prescribed inputs for this physics tick are known in advance.
        # Stage them together; Genesis still solves every contact at each substep.
        samples = start + np.arange(count + 1)[:, None] * increment
        packet = np.zeros((3 * count + 2, width))
        packet[:count, :arm_size] = samples[:-1]
        packet[:count, arm_size:] = [v for i, v in (
            (self._claw_left_idx, self._claw_left_cmd),
            (self._claw_right_idx, self._claw_right_cmd)) if i is not None]
        packet[count:2*count, :arm_size] = np.minimum(samples[:-1], samples[1:])
        packet[2*count:3*count, :arm_size] = np.maximum(samples[:-1], samples[1:])
        packet[-2, :arm_size] = increment / sim.substep_dt
        packet[-1, :arm_size] = end
        direct = self._direct_dof_indices
        arm = direct[:arm_size]

        # Genesis 1.4.5 has no per-substep public callback. Keep its outer
        # step (external forces, sensors, counters) and wrap only this scene's
        # selected solver loop while the prescribed joints are moving.
        owner = sim.rigid_solver if sim._rigid_only and not sim._requires_grad else sim
        original = owner.substep
        previous = vars(owner).get("substep")
        if (previous is None and count == 4 and owner is sim.rigid_solver
                and isinstance(direct, range) and hasattr(owner, "stage_prescribed")
                and self._direct_zero_velocity.is_cuda and owner.n_envs == 0
                and owner._enable_collision and not owner._disable_constraint
                and not owner._enable_mujoco_compatibility
                and owner.stage_prescribed(packet, self.entity._dof_start + direct.start,
                                           arm_size, self._ideal_timed_sweep, self.idx_roll())):
            try:
                scene.step(**step_options)
            except Exception:
                self._apply_all_direct(end)
                raise
            finally:
                bounds = owner.finish_prescribed()[:arm_size]
                self._ideal_step_start = None
                self.entity.set_dofs_limit(bounds, bounds, dofs_idx_local=arm)
            return
        staged = as_tensor(packet, **self._direct_tensor_options)
        index = 0

        def advance(frame):
            nonlocal index
            self.entity.set_dofs_limit(staged[count+index, :arm_size], staged[2*count+index, :arm_size],
                                       dofs_idx_local=arm)
            # Integrate prescribed velocity inside the swept limits. A pose
            # write on every substep clears even the Go2 feet's contact cache.
            correct = index == 0 or not self._ideal_timed_sweep
            if not correct:
                measured = as_tensor(self.entity.get_dofs_position(dofs_idx_local=direct), device=staged.device)
                correct = not bool(((measured - staged[index]).abs() <= self._ideal_substep_tolerance).all())
            self.entity.set_dofs_velocity(staged[-2], dofs_idx_local=direct, skip_forward=correct)
            if correct:
                self.entity.set_dofs_position(staged[index], dofs_idx_local=direct, zero_velocity=False)
            index += 1
            return original(frame)

        owner.substep = advance
        try:
            scene.step(**step_options)
            if index != count:
                raise RuntimeError("Genesis did not advance the prescribed arm for every substep")
        except Exception:
            self._apply_all_direct(end)
            raise
        finally:
            if previous is None:
                del owner.substep
            else:
                owner.substep = previous
            self._ideal_step_start = None
            self.entity.set_dofs_limit(staged[-1, :arm_size], staged[-1, :arm_size], dofs_idx_local=arm)

    def reapply_last_kinematic_pose(self) -> None:
        """Restore the prescribed arm pose after physics without advancing the claws."""
        if not self._stationary_hold:
            self._apply_all_direct(self._q_cmd)
        if self.control_mode == "ideal" and self._last_q_target is not None:
            self._restored_ideal_command = (self._last_q_target_cmd, self._claw_left_cmd, self._claw_right_cmd)


class AssetProcessor:
    """Orchestrate asset prep: ensure manifest json exists, then convert JSON to URDF."""

    def __init__(self, app: "GenesisApp"):
        self.app = app

    def _json_path(self) -> str:
        c = self.app.cfg
        return os.path.join(c.build_dir, c.assy_build_json)

    def _urdf_path(self) -> str:
        c = self.app.cfg
        return os.path.join(c.build_dir, c.urdf_name)

    def _arm_urdf_path(self) -> str:
        c = self.app.cfg
        return os.path.join(c.build_dir, c.arm_urdf_name)

    def prepare_assets(self) -> str:
        t0 = time.time()
        in_json = self._json_path()
        arm_urdf = self._arm_urdf_path()
        robot_urdf = self._urdf_path()
        dev_rebuild = os.environ.get("ELESIM_SIM_DEV_REBUILD", "").strip() == "1"
        if dev_rebuild:
            from elesim_model_builder.json_builder import build_default_manifest
            from elesim_model_builder.go2_arm_merger import merge_go2_arm_urdf
            from elesim_model_builder.urdf_converter import convert_manifest_file

            os.makedirs(self.app.cfg.build_dir, exist_ok=True)
            try:
                build_default_manifest(
                    self.app.cfg.build_dir,
                    use_hardware=bool(self.app.cfg.use_hardware),
                    use_go2=bool(getattr(self.app.cfg, "use_go2", False)),
                    output_name=str(self.app.cfg.assy_build_json),
                )
            except Exception as e:
                raise RuntimeError(f"Auto build failed for {self.app.cfg.assy_build_json}: {e}") from e
            if not os.path.isfile(in_json):
                raise FileNotFoundError(f"manifest json not found after auto-build: {in_json}")
            convert_manifest_file(in_json, arm_urdf, cfg=self.app.urdf_export_cfg)
            if bool(getattr(self.app.cfg, "use_go2", False)):
                go2_urdf = RuntimePrep._resolve_genesis_go2_urdf()
                if not go2_urdf:
                    raise RuntimeError("use_go2=true but genesis go2.urdf was not found")
                go2_urdf = _prepare_go2_urdf_with_config_colors(
                    go2_urdf,
                    build_dir=self.app.cfg.build_dir,
                    colors=self.app.urdf_export_cfg.part_color_rgba_by_name,
                )
                merge_go2_arm_urdf(
                    go2_urdf_path=go2_urdf,
                    arm_urdf_path=arm_urdf,
                    out_urdf_path=robot_urdf,
                    mount_xyz=tuple(float(x) for x in self.app.spawn.go2_mount_offset_m),
                )

        if not dev_rebuild:
            from elesim_sim.model_bundle import validate_model_bundle

            validate_model_bundle(self.app.cfg.build_dir)

        required = [in_json, arm_urdf]
        if bool(getattr(self.app.cfg, "use_go2", False)):
            required.append(robot_urdf)
        missing = [path for path in required if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(
                "prebuilt sim bundle is incomplete: " + ", ".join(missing)
                + "; rebuild it with ELESIM_SIM_DEV_REBUILD=1"
            )

        self._load_joint_layout(in_json)
        use_go2 = bool(getattr(self.app.cfg, "use_go2", False))
        runtime_urdf = select_runtime_urdf(use_go2=use_go2, arm_urdf=arm_urdf, robot_urdf=robot_urdf)
        if self.app.cfg.arm_control_mode in {'ideal','position'}:
            from elesim_sim.model_bundle import physical_model_path
            runtime_urdf=str(physical_model_path(self.app.cfg.build_dir,use_go2=use_go2))
        if use_go2:
            print(f"[runtime] using prebuilt GO2+arm URDF: {runtime_urdf}")
        print(f"[runtime] use_hardware = {str(bool(self.app.cfg.use_hardware)).lower()}")
        print("[runtime] assets prepared in %.2fs" % (time.time() - t0))
        return runtime_urdf

    def _load_joint_layout(self, json_path: str) -> None:
        with open(json_path, "r", encoding="utf-8") as f:
            build = json.load(f)
        def _pick_manifest_value(mapping, *keys, default=None):
            for key in keys:
                if isinstance(mapping, dict) and key in mapping:
                    return mapping[key]
            return default

        joints = list(_pick_manifest_value(build, "joints", default=[]))
        parts = list(_pick_manifest_value(build, "parts", default=[]))
        raw_pairs = list(_pick_manifest_value(build, "no_clip_pairs", default=[]) or [])
        if not joints:
            raise RuntimeError("manifest json is missing joints")
        if not parts:
            raise RuntimeError("manifest json is missing parts")

        linear_joint_name = ""
        revolute_names: List[str] = []
        for j in joints:
            jname = str(_pick_manifest_value(j, "name", default="")).strip()
            jtype = str(_pick_manifest_value(j, "type", default="")).strip().lower()
            if not jname:
                continue
            if jtype == "prismatic" and jname == "j_plate_housing":
                linear_joint_name = jname
            if jtype == "revolute":
                revolute_names.append(jname)

        if not linear_joint_name:
            raise RuntimeError("manifest json does not provide linear control joint j_plate_housing.")
        if len(revolute_names) < 3:
            raise RuntimeError("manifest json does not provide enough control joints (need >=3 revolute).")

        self.app.layout.linear_joint_name = linear_joint_name
        self.app.layout.roll_joint_name = revolute_names[0]
        self.app.layout.bend_joint_names = revolute_names[1:]
        joint_by_name = {str(_pick_manifest_value(j, "name", default="")): j for j in joints}
        first_bend = joint_by_name.get(self.app.layout.bend_joint_names[0]) if self.app.layout.bend_joint_names else None
        if first_bend is None:
            raise RuntimeError("manifest json is missing first bend joint metadata")
        ar = _pick_manifest_value(first_bend, "anchor_root", default=None)
        if not isinstance(ar, (list, tuple)) or len(ar) != 3:
            raise RuntimeError("manifest json is missing valid anchor_root for first bend joint")
        self.app.layout.chain_origin_local = np.array([float(ar[0]), float(ar[1]), float(ar[2])], dtype=float)

        terminal_joint = joint_by_name.get(self.app.layout.bend_joint_names[-1]) if self.app.layout.bend_joint_names else None
        tip_link_name = str(_pick_manifest_value(terminal_joint, "child", default="")) if terminal_joint is not None else ""
        if not tip_link_name:
            raise RuntimeError("manifest json is missing terminal bend child link")
        tip_local_offset = np.array([0.0, 0.0, 0.0], dtype=float)
        tip_points: List[Tuple[str, np.ndarray]] = []
        part_control_mode: Dict[str, str] = {}
        controlled_modes: List[str] = []
        for p in parts:
            name = str(_pick_manifest_value(p, "name", default="")).strip()
            flags = _pick_manifest_value(p, "flags", default={}) or {}
            mode = str(_pick_manifest_value(flags, "control_mode", default=_pick_manifest_value(flags, "ControlMode", default="fixed"))).strip().lower() or "fixed"
            if name:
                part_control_mode[name] = mode
            kind = str(_pick_manifest_value(p, "kind", default="")).strip().lower()
            if kind in ("housing", "wedge", "node", "node_end"):
                controlled_modes.append(mode)
        part_by_name = {str(_pick_manifest_value(p, "name", default="")): p for p in parts}
        self.app.layout.arm_link_names = [
            str(_pick_manifest_value(p, "name", default="")).strip()
            for p in parts
            if str(_pick_manifest_value(p, "name", default="")).strip()
        ]
        def _load_tip_offset(part_name: str) -> np.ndarray:
            part = part_by_name.get(part_name)
            if part is None:
                raise RuntimeError(f"manifest json is missing part entry for tip link '{part_name}'")
            assets = _pick_manifest_value(part, "assets", default={}) or {}
            frame_rel = str(_pick_manifest_value(assets, "frame", default="") or "")
            if not frame_rel:
                raise RuntimeError(f"manifest json is missing frame asset for tip part '{part_name}'")
            frame_abs = os.path.join(self.app.cfg.build_dir, frame_rel)
            with open(frame_abs, "r", encoding="utf-8") as ff:
                frame_json = json.load(ff)
            connectors = _pick_manifest_value(frame_json, "connectors", default={}) or {}
            to_raw = _pick_manifest_value(connectors, "to", default=None)
            if isinstance(to_raw, dict):
                to_raw = _pick_manifest_value(to_raw, "p", default=None)
            if not isinstance(to_raw, (list, tuple)) or len(to_raw) != 3:
                raise RuntimeError(f"frame json is missing valid connectors.to for tip part '{part_name}'")
            return np.array([float(to_raw[0]), float(to_raw[1]), float(to_raw[2])], dtype=float)

        if "gripper_claw_left" in part_by_name and "gripper_claw_right" in part_by_name:
            pose_root_by_name: Dict[str, Tuple[np.ndarray, Rot]] = {}
            for p in parts:
                name = str(_pick_manifest_value(p, "name", default="")).strip()
                pose_root = _pick_manifest_value(p, "pose_root", default={}) or {}
                pr = _pick_manifest_value(pose_root, "p", default=None)
                qr = _pick_manifest_value(pose_root, "q", default=None)
                if not name:
                    continue
                if not (isinstance(pr, (list, tuple)) and len(pr) == 3 and isinstance(qr, (list, tuple)) and len(qr) == 4):
                    continue
                p_root = np.array([float(pr[0]), float(pr[1]), float(pr[2])], dtype=float)
                q_xyzw = np.array([float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])], dtype=float)
                pose_root_by_name[name] = (p_root, Rot.from_quat(q_xyzw))

            left_local = _load_tip_offset("gripper_claw_left")
            right_local = _load_tip_offset("gripper_claw_right")
            tip_points = [
                ("gripper_claw_left", left_local),
                ("gripper_claw_right", right_local),
            ]
            left_pose = pose_root_by_name.get("gripper_claw_left")
            right_pose = pose_root_by_name.get("gripper_claw_right")
            tip_pose = pose_root_by_name.get(tip_link_name)
            base_pose = pose_root_by_name.get("gripper_base")
            old_tip_local = _load_tip_offset(tip_link_name)
            if left_pose is not None and right_pose is not None and tip_pose is not None:
                left_world = left_pose[0] + left_pose[1].apply(left_local)
                right_world = right_pose[0] + right_pose[1].apply(right_local)
                grasp_mid_world = 0.5 * (left_world + right_world)
                old_tip_world = tip_pose[0] + tip_pose[1].apply(old_tip_local)
                delta_local = tip_pose[1].inv().apply(grasp_mid_world - old_tip_world)
                tip_local_offset = old_tip_local + np.asarray(delta_local, dtype=float).reshape(3)
                if base_pose is not None:
                    self.app.layout.approach_axis_local = np.array([0.0, 0.0, -1.0], dtype=float)
                    self.app.layout.approach_rot_tip = (tip_pose[1].inv() * base_pose[1]).as_matrix()
        else:
            tip_local_offset = _load_tip_offset(tip_link_name)
            old_tip_local = tip_local_offset.copy()
        self.app.layout.tip_link_name = tip_link_name
        self.app.layout.tip_local_offset = tip_local_offset
        self.app.layout.old_tip_local_offset = np.asarray(old_tip_local, dtype=float).reshape(3)
        self.app.layout.tip_points = tip_points
        self.app.layout.part_control_mode = part_control_mode
        if controlled_modes:
            uniq = sorted(set(controlled_modes))
            self.app.layout.control_mode = uniq[0]
            if len(uniq) > 1:
                print(f"[runtime] mixed controlled part modes {uniq}; using chain mode '{self.app.layout.control_mode}'")
        else:
            self.app.layout.control_mode = "commanded"
        no_clip_pairs: List[Tuple[str, str]] = []
        for item in raw_pairs:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                a0 = str(item[0]).strip()
                a1 = str(item[1]).strip()
                if a0 and a1 and a0 != a1:
                    no_clip_pairs.append((a0, a1))
        self.app.layout.no_clip_pairs = no_clip_pairs

        # IK sign convention: convert actual joint axis (+/-X, +/-Y) into scalar signs.
        def _axis_sign(raw_axis, axis_idx: int, *, name: str) -> float:
            a = np.asarray(raw_axis, dtype=float).reshape(-1)
            if a.size <= axis_idx:
                raise RuntimeError(f"manifest json is missing valid axis_root for {name}")
            v = float(a[axis_idx])
            if abs(v) < 1e-9:
                raise RuntimeError(f"manifest json axis_root for {name} has zero component on required axis")
            return -1.0 if v < 0.0 else 1.0

        linear_meta = joint_by_name.get(self.app.layout.linear_joint_name, {}) if self.app.layout.linear_joint_name else {}
        roll_meta = joint_by_name.get(self.app.layout.roll_joint_name, {}) if self.app.layout.roll_joint_name else {}
        bend_meta = joint_by_name.get(self.app.layout.bend_joint_names[0], {}) if self.app.layout.bend_joint_names else {}
        self.app.layout.linear_axis_sign = _axis_sign(_pick_manifest_value(linear_meta, "axis_root", default=None), 0, name=self.app.layout.linear_joint_name)
        self.app.layout.roll_axis_sign = _axis_sign(_pick_manifest_value(roll_meta, "axis_root", default=None), 0, name=self.app.layout.roll_joint_name)
        self.app.layout.bend_axis_sign = _axis_sign(_pick_manifest_value(bend_meta, "axis_root", default=None), 1, name=self.app.layout.bend_joint_names[0])

        part_pose_root: Dict[str, np.ndarray] = {}
        part_rot_root: Dict[str, np.ndarray] = {}
        for p in parts:
            name = str(_pick_manifest_value(p, "name", default=""))
            pose_root = _pick_manifest_value(p, "pose_root", default={}) or {}
            pr = _pick_manifest_value(pose_root, "p", default=[0.0, 0.0, 0.0])
            qr = _pick_manifest_value(pose_root, "q", default=[0.0, 0.0, 0.0, 1.0])
            if isinstance(pr, (list, tuple)) and len(pr) == 3:
                part_pose_root[name] = np.array([float(pr[0]), float(pr[1]), float(pr[2])], dtype=float)
            if isinstance(qr, (list, tuple)) and len(qr) == 4:
                part_rot_root[name] = np.array([float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])], dtype=float)
        self.app.layout.part_pose_root = part_pose_root
        self.app.layout.part_rot_root = part_rot_root

        parent_of: Dict[str, str] = {}
        for j in joints:
            parent = str(_pick_manifest_value(j, "parent", default=""))
            child = str(_pick_manifest_value(j, "child", default=""))
            if parent and child:
                parent_of[child] = parent
        roots = [name for name in part_pose_root.keys() if name not in parent_of]
        if not roots:
            raise RuntimeError("manifest json does not provide a root link")
        self.app.layout.fk_root_link = roots[0]

        self.app.layout.fk_manifest_joints = tuple(j for j in joints if isinstance(j, dict))
        self.app.layout.fk_joint_chain = []


def _prepare_mppi(config: Go2LocomotionConfig):
    """Build the same single-owner optimizer while Genesis prepares physics."""
    start = time.monotonic()
    from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver

    solver = JaxMppiSolver(
        horizon=12, dt=0.02, friction=float(config.mpc_optimization_friction),
        max_normal_force_n=float(config.mpc_fz_max_n), samples=config.mpc_gpu_samples,
        iterations=config.mpc_gpu_iterations, seed=config.mpc_gpu_seed,
    )
    print(f"[sim-startup] parallel MPPI optimizer={time.monotonic()-start:.2f}s", flush=True)
    return solver


class RuntimePrep:
    """Scene wiring and runtime objects."""

    def __init__(self, app: "GenesisApp"):
        self.app = app
        self.optimizer_factory = None

    def camera_render_spec(self, urdf_path: str) -> CameraRenderSpec:
        """Build the immutable recipe for the visual-only camera process."""

        a = self.app
        use_go2 = bool(getattr(a.cfg, "use_go2", False))
        spawn_pos = tuple(float(x) for x in a.spawn.spawn_xyz)
        spawn_euler = tuple(float(x) for x in a.spawn.spawn_euler_deg)
        if use_go2:
            robot_pos = (
                float(spawn_pos[0]),
                float(spawn_pos[1]),
                float(a.spawn.go2_spawn_height),
            )
            robot_euler = tuple(float(x) for x in a.spawn.go2_spawn_euler_deg)
        else:
            robot_pos = spawn_pos
            robot_euler = spawn_euler
        gravity = tuple(float(x) for x in a.params.gravity)
        if use_go2 and gravity == (0.0, 0.0, 0.0):
            gravity = (0.0, 0.0, -9.81)
        hand_eye_urdf_path = ""
        hand_eye_robot_pos = None
        hand_eye_robot_euler = None
        hand_eye_joint_names: tuple[str, ...] = ()
        if use_go2:
            candidate = Path(urdf_path).with_name('arm.physics.urdf' if a.cfg.arm_control_mode in {'ideal','position'}
                                                 else str(a.cfg.arm_urdf_name))
            if candidate.is_file():
                hand_eye_urdf_path = str(candidate)
                hand_eye_robot_pos = _world_offset(
                    robot_pos,
                    robot_euler,
                    tuple(float(x) for x in a.spawn.go2_mount_offset_m),
                )
                hand_eye_robot_euler = spawn_euler
                hand_eye_joint_names = movable_urdf_joint_names(hand_eye_urdf_path)
        assets = tuple(
            str(a.mock_object_catalog.root / filename)
            for filename in a.mock_object_catalog.assets()
        )
        return CameraRenderSpec(
            urdf_path=str(urdf_path),
            robot_colors=tuple(a.urdf_export_cfg.part_color_rgba_by_name.items()),
            robot_pos=robot_pos,
            robot_euler_deg=robot_euler,
            use_gpu=bool(a.cfg.use_gpu),
            gpu_convert=bool(a.cfg.camera_gpu_convert),
            dt=float(a.params.dt),
            gravity=gravity,
            substeps=int(a.params.substeps),
            floor=bool(a.cfg.floor),
            hand_eye_config=str(a.cfg.hand_eye_config),
            hand_eye_width=int(a.cfg.sim_camera_width),
            hand_eye_height=int(a.cfg.sim_camera_height),
            hand_eye_fov_deg=float(a.cfg.sim_camera_fov_deg),
            hand_eye_rgb=bool(a.cfg.sim_camera_rgb),
            hand_eye_depth=bool(a.cfg.sim_camera_depth),
            observer_width=int(a.cfg.sim_observer_camera_width),
            observer_height=int(a.cfg.sim_observer_camera_height),
            observer_fov_deg=float(a.cfg.sim_observer_camera_fov_deg),
            observer_pos=tuple(float(x) for x in a.cfg.sim_observer_camera_pos),
            observer_lookat=tuple(float(x) for x in a.cfg.sim_observer_camera_lookat),
            mock_assets=assets,
            scene_manifest=str(a.cfg.scene_manifest),
            scene_revision=getattr(getattr(a, "imported_scene", None), "revision", ""),
            target_enable=bool(a.spawn.sim_target_enable),
            target_xyz=tuple(float(x) for x in a.spawn.sim_target_xyz),
            target_radius=float(a.spawn.sim_target_radius),
            target_color_rgba=tuple(float(x) for x in a.spawn.sim_target_color_rgba),
            target_gravity=bool(a.spawn.sim_target_gravity),
            target_shape=str(getattr(a.spawn,'sim_target_shape','sphere')),
            target_height=float(getattr(a.spawn,'sim_target_height',1.1)),
            robot_joint_names=movable_urdf_joint_names(str(urdf_path)),
            hand_eye_urdf_path=hand_eye_urdf_path,
            hand_eye_robot_pos=hand_eye_robot_pos,
            hand_eye_robot_euler_deg=hand_eye_robot_euler,
            hand_eye_robot_joint_names=hand_eye_joint_names,
        )

    def _detect_n_nodes(self, entity) -> int:
        a = self.app
        if a.layout.bend_joint_names:
            return len(a.layout.bend_joint_names)

        i = 0
        while True:
            try:
                entity.get_joint(f"bend_{i}")
                i += 1
            except Exception:
                break
        if i <= 0:
            raise RuntimeError("No bend_* joints found in loaded URDF")
        return i

    def _apply_no_clip_pairs(self, entity) -> None:
        a = self.app
        pairs = list(a.layout.no_clip_pairs)
        if not pairs:
            return

        methods = []
        for owner in (entity, a.sim_scene.scene):
            if owner is None:
                continue
            for name in (
                "disable_collision_between_links",
                "disable_collision_pair",
                "set_collision_between_links",
                "set_collision_pair",
                "set_pair_collision",
            ):
                fn = getattr(owner, name, None)
                if callable(fn):
                    methods.append((name, fn))

        applied = 0
        for la, lb in pairs:
            la = str(la)
            lb = str(lb)
            link_a = None
            link_b = None
            try:
                link_a = entity.get_link(la)
                link_b = entity.get_link(lb)
            except Exception:
                pass
            done = False
            for mname, fn in methods:
                patterns = []
                if mname.startswith("disable_"):
                    patterns = [(la, lb), (link_a, link_b)]
                else:
                    patterns = [(la, lb, False), (link_a, link_b, False)]
                for args in patterns:
                    if any(x is None for x in args):
                        continue
                    try:
                        fn(*args)
                        applied += 1
                        done = True
                        break
                    except Exception:
                        continue
                if done:
                    break

        if applied > 0:
            print(f"[Collision] no-clip pairs applied: {applied}/{len(pairs)}")
        else:
            print("[Collision] NoClipPairs present, but runtime collision-pair API was not found.")

    def init_genesis(self, urdf_path: str, *, attach_scene_cameras: bool = True,
                     diagnostic_base_fixed: bool = False, before_build=None,
                     after_scene_build: Callable[[], None] | None = None,
                     build_only: bool = False) -> None:
        a = self.app
        t_init = time.perf_counter()
        use_go2 = bool(getattr(a.cfg, "use_go2", False))
        physics_gpu = gpu_physics(a.cfg)
        backend = gs.gpu if physics_gpu else gs.cpu
        backend_name = "gpu" if physics_gpu else "cpu"
        print(f"[runtime] genesis backend requested: {backend_name}")
        _ensure_genesis_cache_dir()
        from elesim_sim.coacd_seed import seed_collision_cache

        try:
            seeded = seed_collision_cache(Path(urdf_path).parent)
        except OSError as error:
            print(f"[sim-cache] could not install bundled CoACD decompositions: {error}", flush=True)
            seeded = 0
        if seeded:
            print(f"[sim-cache] installed {seeded} bundled CoACD decompositions", flush=True)
        init_kwargs = {
            "backend": backend,
            "logging_level": "warning",
            # Genesis performance mode selects static arrays; it is not a
            # debug/synchronization switch. Default dynamic arrays reuse the
            # frontend kernel cache between processes, avoiding repeated AST
            # specialization during scene.build(). Keep static mode opt-in.
            "performance_mode": static_physics_arrays(a.cfg),
        }
        gs.init(**init_kwargs)
        a.sim_scene.robot_urdf_path = urdf_path
        print(f"[runtime] Genesis initialized in {time.perf_counter() - t_init:.2f}s", flush=True)
        print(f"[runtime] Genesis arrays: {'dynamic' if gs.use_ndarray else 'static'}", flush=True)

        gravity = tuple(float(x) for x in a.params.gravity)
        if use_go2 and gravity == (0.0, 0.0, 0.0):
            gravity = (0.0, 0.0, -9.81)
            print("[runtime] use_go2=true: enabling gravity (0, 0, -9.81)")

        try:
            sim_opts = gs.options.SimOptions(dt=a.params.dt, gravity=gravity, substeps=int(a.params.substeps))
        except TypeError:
            try:
                sim_opts = gs.options.SimOptions(dt=a.params.dt, gravity=gravity)
            except TypeError:
                sim_opts = gs.options.SimOptions(dt=a.params.dt)

        spawn_pos = tuple(float(x) for x in a.spawn.spawn_xyz)
        spawn_euler = tuple(float(x) for x in a.spawn.spawn_euler_deg)
        if use_go2:
            go2_xy = (spawn_pos[0], spawn_pos[1])
            go2_z = float(a.spawn.go2_spawn_height)
            go2_euler = tuple(float(x) for x in a.spawn.go2_spawn_euler_deg)
            go2_pos = (go2_xy[0], go2_xy[1], go2_z)
            mount_off = tuple(float(x) for x in a.spawn.go2_mount_offset_m)
            arm_pos = _world_offset(go2_pos, go2_euler, mount_off)
            arm_euler = spawn_euler
            cam_lookat = (go2_xy[0] + 0.25, go2_xy[1], go2_z + 0.30)
            cam_pos = (go2_xy[0] + 1.10, go2_xy[1] - 1.00, go2_z + 1.10)
        else:
            go2_pos = None
            go2_euler = (0.0, 0.0, 0.0)
            arm_pos = spawn_pos
            arm_euler = spawn_euler
            cam_lookat = (spawn_pos[0] + 0.25, spawn_pos[1], spawn_pos[2])
            cam_pos = (spawn_pos[0] + 1.10, spawn_pos[1] - 1.00, spawn_pos[2] + 1.10)

        # Keep the physical Newton solve explicit. Genesis 1.2's no-slip pass
        # is an experimental postprocess and can hide controller/contact
        # mismatch instead of enforcing the MPC's Coulomb cone.
        from elesim_sim.simulation.physics_options import rigid_options
        rigid_opts = gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.Newton,
            **rigid_options(),
        )
        a.sim_scene.scene = gs.Scene(
            sim_options=sim_opts,
            rigid_options=rigid_opts,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=cam_pos,
                camera_lookat=cam_lookat,
                camera_fov=35,
                refresh_rate=60,
            ),
            show_viewer=bool(a.cfg.enable_viewer),
        )

        from elesim_sim.simulation.scene_artifact import (
            add_scene_artifact, bind_floor, scene_floor_recipe, verify_built_environment,
            verify_scene_revision,
        )
        default_floor, scene_revision = scene_floor_recipe(a.cfg.floor, a.cfg.scene_manifest)
        if default_floor:
            a.sim_scene.scene.add_entity(gs.morphs.Plane())

        t_robot = time.perf_counter()
        from elesim_sim.robot.arm.gear_chain import GearedModel, bind_gears
        a.sim_scene.geared_model = GearedModel(urdf_path, a.layout.bend_joint_names)
        if use_go2:
            ent = a.sim_scene.scene.add_entity(
                _make_urdf_morph(
                    str(a.sim_scene.geared_model.path),
                    go2_pos,
                    go2_euler,
                    fixed=diagnostic_base_fixed,
                    # Preserve named links used by arm mounts, feedback and
                    # collision policy. Genesis 1.4.5's deprecated
                    # requires_jac_and_IK option has no effect.
                    merge_fixed_links=False,
                )
            )
            from elesim_sim.robot.go2.initial_pose import validate_initial_stand_pose

            validate_initial_stand_pose(ent)
            go2_entity = ent
            print(f"[runtime] GO2+arm spawned at {go2_pos} fixed={str(diagnostic_base_fixed).lower()} from {urdf_path}")
        else:
            go2_entity = None
            ent = a.sim_scene.scene.add_entity(
                _make_urdf_morph(
                    str(a.sim_scene.geared_model.path),
                    arm_pos,
                    arm_euler,
                    fixed=True,
                )
            )
            print(f"[runtime] arm spawned at {arm_pos} fixed=true from {urdf_path}")

        bind_gears(ent, a.layout.bend_joint_names, a.params)
        apply_robot_colors(ent, a.urdf_export_cfg.part_color_rgba_by_name)
        print(f"[runtime] robot model loaded in {time.perf_counter() - t_robot:.2f}s", flush=True)

        if bool(a.spawn.sim_target_enable):
            self._spawn_perception_target()

        for filename in a.mock_object_catalog.assets():
            artifact = a.mock_object_catalog.load(filename)
            path = a.mock_object_catalog.root / filename
            radius = cylinder_radius(artifact.asset_id)
            physical_cylinder = radius is not None
            morph = (gs.morphs.Cylinder(radius=radius,height=1.1,pos=(100.,100.,.55),fixed=False)
                if physical_cylinder else gs.morphs.Mesh(file=str(path),pos=(0.,0.,-100.),fixed=True,collision=False))
            options = dict(material=gs.materials.Rigid(rho=.3/(np.pi*radius**2*1.1), friction=.01)) if physical_cylinder else {}
            if physical_cylinder:
                # Match the installed single-target HSV scan profile.
                options['surface'] = gs.surfaces.Default(color=(.85, .04, .04, 1.))
            a.sim_scene.mock_object_entities[artifact.asset_id] = a.sim_scene.scene.add_entity(morph, **options)

        if a.cfg.scene_manifest:
            a.imported_scene, a.imported_scene_entities = add_scene_artifact(
                a.sim_scene.scene, gs, a.cfg.scene_manifest, expected_revision=scene_revision)

        if a.cfg.genesis_warm_nonconvex and not init_kwargs["performance_mode"]:
            from elesim_sim.simulation.scene_rebuild import add_collision_warmup

            add_collision_warmup(a.sim_scene.scene, gs)

        hand_eye_enabled = bool(a.cfg.sim_camera_enable) and bool(
            str(a.cfg.hand_eye_config).strip()
        )
        observer_enabled = bool(getattr(a.cfg, "sim_observer_camera_enable", False))
        a.sim_scene.hand_eye_enabled = hand_eye_enabled
        a.sim_scene.observer_enabled = observer_enabled
        a.sim_scene.hand_eye_config_path = (
            str(a.cfg.hand_eye_config) if hand_eye_enabled else ""
        )

        eye_camera = None
        if attach_scene_cameras and hand_eye_enabled:
            from elesim_sim.vision.sim_camera import Node9EyeInHandCamera

            eye_camera = Node9EyeInHandCamera.create(
                a.sim_scene.scene,
                res=(int(a.cfg.sim_camera_width), int(a.cfg.sim_camera_height)),
                fov_deg=float(a.cfg.sim_camera_fov_deg),
            )

        observer_camera = None
        if attach_scene_cameras and observer_enabled:
            from elesim_sim.vision.sim_camera import ObserverCamera

            observer_camera = ObserverCamera.create(
                a.sim_scene.scene,
                res=(int(a.cfg.sim_observer_camera_width), int(a.cfg.sim_observer_camera_height)),
                fov_deg=float(a.cfg.sim_observer_camera_fov_deg),
                pos=tuple(float(x) for x in a.cfg.sim_observer_camera_pos),
                lookat=tuple(float(x) for x in a.cfg.sim_observer_camera_lookat),
            )

        if (not attach_scene_cameras and not build_only and a.cfg.enable_viewer
                and a.sim_scene.visualizer_max_hz > 0 and not a.sim_scene.update_visualizer_on_step):
            visualizer = a.sim_scene.scene.visualizer
            if hasattr(visualizer, "refresh_rigid_viewer"):
                visualizer.defer_rigid_viewer_sync = True
        if before_build is not None:before_build(a.sim_scene.scene)
        t_build = time.perf_counter()
        print("[runtime] building scene: solver, collision filtering and kernel compilation", flush=True)
        warm_ideal = physics_gpu and a.cfg.arm_control_mode == "ideal"
        build_physics_scene(a.sim_scene.scene, warmup=_warm_ideal_substeps if warm_ideal else None)
        if a.cfg.scene_manifest:
            verify_built_environment(a.imported_scene, a.imported_scene_entities)
        if build_only:
            print("[runtime] scene built in %.2fs" % (time.perf_counter() - t_build), flush=True)
            if use_go2 and go2_entity is not None and not diagnostic_base_fixed:
                _warm_go2_startup(go2_entity, a.go2_locomotion_config)
            return
        if a.cfg.scene_manifest:
            verify_scene_revision(a.cfg.scene_manifest, a.imported_scene.revision)
        if attach_scene_cameras and (eye_camera is not None or observer_camera is not None):
            from elesim_sim.vision.render_device import check_camera_renderer

            renderer = a.sim_scene.scene.visualizer.rasterizer._renderer
            if renderer is not None:
                check_camera_renderer(renderer, use_gpu=bool(a.cfg.use_gpu), label="sync_legacy")
        floor_ent = bind_floor(a.sim_scene, gs, enabled=a.cfg.floor, friction=a.cfg.floor_friction)
        from elesim_sim.robot.arm.actuation import PositionGains
        from elesim_sim.simulation.materials import apply_link_friction
        apply_link_friction(ent,arm=a.cfg.arm_friction,feet=a.go2_locomotion_config.mpc_physical_friction)
        print("[runtime] scene built in %.2fs" % (time.perf_counter() - t_build), flush=True)
        if after_scene_build is not None:
            after_scene_build()

        if use_go2 and go2_entity is not None:
            _set_go2_initial_leg_pose(go2_entity)
            a.sim_scene.go2_entity = go2_entity
        if use_go2 and go2_entity is not None and not diagnostic_base_fixed:
            go2_mirror = bool(a.go2_locomotion_config.mirror_from_host)
            from elesim_sim.observability.walking_metrics import WalkingMetricsLogger

            metrics = WalkingMetricsLogger.from_env()
            a.sim_scene.walking_metrics = metrics
            a.sim_scene.go2_entity = go2_entity
            t_controller = time.perf_counter()
            a.sim_scene.go2 = Go2Locomotion(
                go2_entity,
                dt=a.params.dt,
                config=a.go2_locomotion_config,
                arm_entity=ent,
                arm_link_names=set(a.layout.arm_link_names),
                metrics=metrics,
                go2_urdf_path=os.path.join(a.cfg.build_dir, "assets/go2/go2.urdf"),
                timing_sink=a.sim_scene.observe_go2_timing,
                **({"optimizer_factory": self.optimizer_factory} if self.optimizer_factory else {}),
            )
            print(f"[runtime] GO2 controller initialized in {time.perf_counter() - t_controller:.2f}s", flush=True)
            if a.go2_locomotion_config.home_gait_enabled:
                from hashlib import sha256
                from elesim_sim.robot.go2.home_gait.controller import HomeGait
                # Only the measured 4.5 kg ZED Mini assembly and timing have transfer data.
                if (floor_ent is not None and abs(a.params.dt-.01)<1e-9 and a.params.substeps==4
                        and np.allclose(gravity,(0.,0.,-9.81),atol=.01,rtol=0)
                        and sha256(Path(urdf_path).read_bytes()).hexdigest() ==
                        'a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157'):
                    go2 = a.sim_scene.go2
                    go2._home_gait = HomeGait(go2_entity, floor_ent, go2._leg_dof_idxs)
                    go2._gait_arm_home = False
                    print('[home-gait] scene ready', flush=True)
            if go2_mirror:
                print("[runtime] GO2 mirror_from_host=true: merged robot follows host go2_base_* (MPC off)")

        n_nodes = self._detect_n_nodes(ent)
        n_seg = int(a.spawn.n_seg) if a.spawn.n_seg is not None else max(1, n_nodes // 2)

        from elesim_sim.robot.arm.xm540 import MotorSettings
        a.sim_scene.mover = SimMover(
            ent,
            a.params,
            a.limit,
            n_nodes=n_nodes,
            n_seg=n_seg,
            linear_joint_name=a.layout.linear_joint_name,
            roll_joint_name=a.layout.roll_joint_name,
            bend_joint_names=a.layout.bend_joint_names,
            mapping_cfg=a._proto_cfg,
            control_mode=a.cfg.arm_control_mode,
            motor_settings=MotorSettings.from_config(a.cfg),
            position_gains=PositionGains(a.cfg.arm_kp,a.cfg.arm_kv,a.cfg.arm_linear_kp,
                a.cfg.arm_linear_kv,a.cfg.arm_force_limit,a.cfg.arm_ki,a.cfg.arm_linear_ki),
        )
        a.sim_scene.n_nodes = n_nodes
        a.sim_scene.n_seg = n_seg
        if a.state_source is not None:
            from elesim_sim.simulation.physics_profile import make_profile
            a.state_source.set_physics_profile(make_profile(a.cfg,a.params,a.go2_locomotion_config,
                urdf_path,command_rates=a.sim_scene.mover.command_rates,fixed_base=diagnostic_base_fixed or not use_go2,
                stationary_projection=getattr(a.sim_scene.mover.entity, "supports_stationary_dofs", False)))
        start_q = a.sim_scene.apply_spawn_arm_pose(a._proto_cfg)
        print(
            "[runtime] arm spawn pose | u=(%.1f, %.1f, %.1f, %.1f) q=(%.4f, %.4f, %.4f, %.4f)"
            % (
                proto.DEFAULT_START_CONTROL_U.u_linear,
                proto.DEFAULT_START_CONTROL_U.u_roll,
                proto.DEFAULT_START_CONTROL_U.u_s1,
                proto.DEFAULT_START_CONTROL_U.u_s2,
                start_q.linear_m,
                start_q.roll_rad,
                start_q.theta1_rad,
                start_q.theta2_rad,
            )
        )

        if eye_camera is not None:
            eye_camera.bind(ent, hand_eye_path=str(a.cfg.hand_eye_config))
            a.sim_scene.eye_camera = eye_camera
        if hand_eye_enabled:
            # Only the asynchronous renderer has a transport dispatcher.
            # The child owns its DDS writer from creation through shutdown.
            if a.sim_scene.camera_render_worker is not None:
                from elesim_sim.vision.sim_camera.publisher_process import SimCameraPublisherProcess
                publisher = SimCameraPublisherProcess
                dimensions = dict(width=int(a.cfg.sim_camera_width), height=int(a.cfg.sim_camera_height))
                if a.rgbd_wire_format == "encoded-rgbd-v1":
                    dimensions["send_depth"] = bool(a.cfg.sim_camera_depth)
            else:
                from elesim_sim.vision.sim_camera import SimCameraPublisher
                publisher = SimCameraPublisher
                dimensions = {}
            a.sim_scene.camera_publisher = publisher(
                a.rgbd_topic,
                **dimensions,
                endpoint_id=a.rgbd_endpoint_id,
                boot_id=a.rgbd_boot_id,
                settings=a.dds_settings,
                wire_format=a.rgbd_wire_format,
                color_codec="jpeg" if bool(a.cfg.sim_camera_jpeg) else "raw",
                depth_codec="png",
                jpeg_quality=int(a.cfg.sim_camera_jpeg_quality),
                calibration_id=hashlib.sha256(Path(a.cfg.hand_eye_config).read_bytes()).hexdigest(),
            )

        if observer_enabled:
            if observer_camera is None:
                from elesim_sim.vision.sim_camera import ObserverViewState

                observer_view = ObserverViewState.create(
                    res=(
                        int(a.cfg.sim_observer_camera_width),
                        int(a.cfg.sim_observer_camera_height),
                    ),
                    fov_deg=float(a.cfg.sim_observer_camera_fov_deg),
                    pos=tuple(float(x) for x in a.cfg.sim_observer_camera_pos),
                    lookat=tuple(float(x) for x in a.cfg.sim_observer_camera_lookat),
                )
            else:
                observer_view = observer_camera
            a.sim_scene.observer_camera = observer_camera
            a.sim_scene.observer_view = observer_view
            print(
                "[sim_camera] observer WebRTC source | res=%dx%d pos=%s lookat=%s"
                % (
                    int(a.cfg.sim_observer_camera_width),
                    int(a.cfg.sim_observer_camera_height),
                    tuple(float(x) for x in a.cfg.sim_observer_camera_pos),
                    tuple(float(x) for x in a.cfg.sim_observer_camera_lookat),
                )
            )

    def _spawn_perception_target(self) -> None:
        a = self.app
        scene = a.sim_scene.scene
        if scene is None:
            return
        pos = tuple(float(x) for x in a.spawn.sim_target_xyz)
        radius = float(a.spawn.sim_target_radius)
        color = tuple(float(x) for x in a.spawn.sim_target_color_rgba)
        collision = bool(a.spawn.sim_target_collision)
        gravity = bool(a.spawn.sim_target_gravity)
        fixed = not gravity
        shape = str(getattr(a.spawn, "sim_target_shape", "sphere")).strip().lower()
        if shape not in {"sphere", "cylinder", "jar"}:
            print(f"[runtime] unknown sim target shape {shape!r}; using a sphere")
            shape = "sphere"
        try:
            from elesim_sim.simulation.target_geometry import target_morph
            sphere = target_morph(gs, shape, radius=radius,
                height=float(getattr(a.spawn, "sim_target_height", 1.1)),
                pos=pos, fixed=bool(fixed), collision=bool(collision))
            ent = scene.add_entity(
                sphere,
                surface=gs.surfaces.Rough(color=color),
            )
            mass_kg = getattr(a.spawn, "sim_target_mass_kg", None)
            if mass_kg is not None:
                try:
                    ent.set_mass(float(mass_kg))
                except Exception as exc:      # a mass override is not worth a crash
                    print(f"[runtime] sim target mass override ignored: {exc}")
            a.sim_scene.sim_target_entity = ent
            a.sim_scene.sim_target_xyz = np.asarray(pos, dtype=float).reshape(3)
            print(
                "[runtime] sim target %s at %s r=%.3f color=%s collision=%s gravity=%s"
                % (
                    shape,
                    str(pos),
                    float(radius),
                    str(tuple(round(float(v), 3) for v in color)),
                    str(collision).lower(),
                    str(gravity).lower(),
                )
            )
        except Exception as exc:
            # The target is part of the default scene contract. Continuing
            # without it leaves Pilot with a running Sim that cannot satisfy
            # target-generation or perception checks, so fail the scene build
            # at this boundary instead of hiding the cause.
            raise RuntimeError(f"sim target spawn failed: {exc}") from exc

    @staticmethod
    def _resolve_genesis_go2_urdf() -> str:
        local_candidate = os.path.join(
            str(_REPO_ROOT),
            "assets",
            "go2",
            "go2.urdf",
        )
        if os.path.isfile(local_candidate):
            return local_candidate
        return ""



class SimRuntime:
    """Main loop: protocol sync, IK, control, debug markers."""

    def __init__(self, app: "GenesisApp"):
        self.app = app

        self._applied_sim_reset_seq: int = 0
        self._applied_go2_sport_pose_seq: int = 0
        self._applied_go2_obstacles_avoid_seq: int = 0
        self._t_mirror_status_log: float = 0.0
        self._last_status_publish_t: float = 0.0
        self._next_feedback_sim_t: float = 0.0
        self._sim_tip_cache: Optional[np.ndarray] = None
        self._sim_tip_dir_cache: Optional[np.ndarray] = None
        self._status_dirty = True
        self._force_hand_eye_capture = True
        self.operator = SimulationOperatorController(
            reset_environment=self._reset_environment,
            observer_command=self._apply_observer_command,
            mock_object_command=self._apply_mock_object_command,
            mock_object_status=self.app.mock_object_state.snapshot,
            mock_hug_cancel=self._cancel_mock_hug,
            scene_command=self._apply_scene_command,
            debug_markers_enabled=bool(app.spawn.draw_debug_markers),
        )
        self._ik_marker = IkTargetMarker()
        self._arm_ghost = ArmGhost(os.path.join(app.cfg.build_dir, app.cfg.arm_urdf_name))
        self._ghost_frame = None
        self._ghost_alignment_logged_plan_id = ""

    def _feedback_due(self, sim_time_s: float) -> bool:
        period = 1.0 / max(1.0, float(self.app.cfg.telemetry_max_hz))
        now = max(0.0, float(sim_time_s))
        if now + 1e-9 < self._next_feedback_sim_t:
            return False
        self._next_feedback_sim_t = _advance_capture_deadline(
            self._next_feedback_sim_t, now, period
        )
        return True

    def _refresh_tip_feedback_cache(self, due: bool, snapshot=None) -> None:
        """Refresh expensive Genesis link telemetry only at its bounded cadence."""

        if not due:
            return
        started = time.perf_counter()
        self._sim_tip_cache, self._sim_tip_dir_cache = (
            self.app.sim_scene.actual_tip_pose_world(self.app.layout, snapshot=snapshot)
            if snapshot is not None else self.app.sim_scene.actual_tip_pose_world(self.app.layout)
        )
        self._perf.section("tip_readback", started)

    def _camera_axes_for_feedback(
        self, due: bool
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Read hand-eye pose only when the bounded feedback snapshot is due.

        Genesis camera transforms are device-backed tensors.  Entering that
        path from every outer-loop iteration can force a host synchronization
        even though the pose is only emitted with telemetry.  The camera
        publisher keeps its own latest frame pose for subsequent snapshots;
        this helper deliberately leaves it untouched between feedback ticks.
        """

        a = self.app
        if (
            not due
            or not a.sim_scene.hand_eye_enabled
            or not str(a.cfg.hand_eye_config).strip()
        ):
            return None
        return a.sim_scene.camera_axes_world(
            hand_eye_path=str(a.cfg.hand_eye_config)
        )

    def _reset_environment(self) -> None:
        a = self.app
        start_q = proto.default_start_sim_q(a._proto_cfg)
        if a.state_source is not None:
            a.state_source.reset_arm_for_scene(start_q)
        a.sim_scene.reset_environment(mapping_cfg=a._proto_cfg)
        a.sim_scene.hide_mock_objects()
        a.mock_object_state.reset()
        self._force_hand_eye_capture = True
        self._next_feedback_sim_t = 0.0
        self._sim_tip_cache = None
        self._sim_tip_dir_cache = None

    def _apply_observer_command(self, command: str, arguments: dict[str, Any]) -> None:
        view = self.app.sim_scene.observer_view
        if view is None:
            raise RuntimeError("observer camera is disabled")
        view.apply_operator_command(command, arguments)

    def _cancel_mock_hug(self, reason: str) -> None:
        state = self.app.mock_object_state
        if state.state == "executing":
            state.fail(reason)

    def _apply_mock_object_command(self, command: str, arguments: dict[str, Any]) -> None:
        a = self.app
        if command == "spawn_mock_object":
            asset_id = str(arguments["asset_id"]).removesuffix(".obj")
            if asset_id not in a.sim_scene.mock_object_entities:
                raise RuntimeError(f"mock object entity is not prepared: {asset_id}")
            snapshot = a.mock_object_state.spawn(
                arguments["asset_id"], arguments["position"], arguments["euler_deg"]
            )
            try:
                # An explicitly placed fixture replaces the default red
                # calibration target for single-object scanning.
                a.sim_scene.set_sim_target_position(np.array([-8., -8., -8.]))
                a.sim_scene.set_mock_object_pose(
                    str(snapshot["asset_id"]),
                    tuple(snapshot["position"]),
                    tuple(snapshot["euler_deg"]),
                )
            except Exception as exc:
                a.mock_object_state.fail(str(exc) or type(exc).__name__)
                raise
        elif command == "remove_mock_object":
            a.sim_scene.hide_mock_objects()
            a.mock_object_state.remove()
        elif command == "detach_mock_object":
            snapshot = a.mock_object_state.detach()
            # Detach restores the declared spawn pose.  Leaving the entity at
            # its last tip-following pose would make the visible scene disagree
            # with the status pose used by the next planning request.
            try:
                a.sim_scene.set_mock_object_pose(
                    str(snapshot["asset_id"]),
                    tuple(snapshot["position"]),
                    tuple(snapshot["euler_deg"]),
                )
            except Exception as exc:
                a.mock_object_state.fail(str(exc) or type(exc).__name__)
                raise

    def _apply_scene_command(self, command) -> str:
        from elesim_sim.simulation.runtime_scene_edit import apply_scene_command

        return apply_scene_command(self, command)

    def _apply_operator_commands(self) -> None:
        mailbox = self.app.operator_mailbox
        if mailbox is None:
            return
        for command in mailbox.drain():
            if not mailbox.is_current(command):
                mailbox.complete(command, ok=False, reason="simulation session changed before execution")
                continue
            try:
                ok, reason = self.operator.apply(command)
            except Exception as exc:
                from elesim_sim.simulation.scene_rebuild import SceneRollbackError

                if isinstance(exc, SceneRollbackError):
                    raise
                ok, reason = False, str(exc) or type(exc).__name__
            mailbox.complete(command, ok=ok, reason=reason)
            self._status_dirty = True

    def _update_ik_target_marker(self) -> None:
        a = self.app
        visible = bool(a.spawn.draw_debug_markers and self.operator.debug_visible)
        pos, direction = self.operator.ik_target_position, self.operator.ik_target_direction
        if pos is None and a.state_source is not None:
            pos = a.state_source.ik_target_xyz()
            direction = a.state_source.ik_target_dir()
        a.sim_scene.ik_target_position = None if pos is None else tuple(map(float, pos))
        a.sim_scene.ik_target_direction = None if direction is None else tuple(map(float, direction))
        a.sim_scene.ik_debug_visible = visible
        self._ik_marker.update(a.sim_scene.scene, pos, direction, visible=visible)
        preview = self.operator.arm_ghost
        elapsed = time.monotonic()-self.operator.arm_ghost_started_at
        if elapsed > 120:
            preview = None
        if preview is not None:
            self._log_arm_ghost_alignment(preview)
        frame = None if preview is None else (preview["plan_id"], int(elapsed*15), visible)
        if frame != self._ghost_frame:
            self._ghost_frame = frame
            q = sample_preview(preview, elapsed)
            base = None if preview is None else preview["base"]
            a.sim_scene.arm_ghost_q, a.sim_scene.arm_ghost_base = q, base
            self._arm_ghost.update(a.sim_scene.scene, q, base, visible=visible)
            self.operator._observer_dirty = True

    def _log_arm_ghost_alignment(self, preview: dict[str, Any]) -> None:
        """Compare the planned ghost frame with Genesis' actual arm root once.

        This is presentation-only telemetry. It helps distinguish a base-frame
        mismatch from a joint-state mismatch without changing the preview.
        """
        plan_id = str(preview.get("plan_id", ""))
        if not plan_id or plan_id == self._ghost_alignment_logged_plan_id:
            return
        self._ghost_alignment_logged_plan_id = plan_id
        try:
            entity = self.app.sim_scene.go2_entity
            if entity is None:
                return
            plate = entity.get_link("plate")
            position = _to_numpy_1d(plate.get_pos())[:3]
            quat_wxyz = _to_numpy_1d(plate.get_quat())[:4]
            if position.size != 3 or quat_wxyz.size != 4:
                raise ValueError("Genesis plate pose has an invalid shape")
            genesis_base = np.eye(4, dtype=float)
            genesis_base[:3, :3] = Rot.from_quat(
                [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
            ).as_matrix()
            genesis_base[:3, 3] = position
            planned_base = np.asarray(preview["base"], dtype=float).reshape(4, 4)
            delta_xyz_mm = (planned_base[:3, 3] - genesis_base[:3, 3]) * 1000.0
            delta_rpy_deg = np.degrees(
                Rot.from_matrix(genesis_base[:3, :3].T @ planned_base[:3, :3]).as_euler("xyz")
            )

            root_mesh_bbox_center_delta_mm = None
            root_mesh_z_bounds_delta_mm = None
            try:
                if self._arm_ghost.meshes is None:
                    self._arm_ghost._load()
                root_name = self._arm_ghost.root
                ghost_root_vertices = []
                for link_name, mesh, visual in self._arm_ghost.meshes:
                    if link_name != root_name:
                        continue
                    transform = planned_base @ visual
                    vertices = np.asarray(mesh.vertices, dtype=float).reshape(-1, 3)
                    ghost_root_vertices.append(vertices @ transform[:3, :3].T + transform[:3, 3])
                genesis_root = entity.get_link(root_name)
                genesis_root_vertices = [
                    _to_numpy_1d(vgeom.get_vverts()).reshape(-1, 3)
                    for vgeom in genesis_root.vgeoms
                ]
                if ghost_root_vertices and genesis_root_vertices:
                    ghost_vertices = np.concatenate(ghost_root_vertices, axis=0)
                    genesis_vertices = np.concatenate(genesis_root_vertices, axis=0)
                    ghost_bounds = np.stack((ghost_vertices.min(axis=0), ghost_vertices.max(axis=0)))
                    genesis_bounds = np.stack((genesis_vertices.min(axis=0), genesis_vertices.max(axis=0)))
                    root_mesh_bbox_center_delta_mm = np.round(
                        (ghost_bounds.mean(axis=0) - genesis_bounds.mean(axis=0)) * 1000.0, 2
                    ).tolist()
                    root_mesh_z_bounds_delta_mm = np.round(
                        (ghost_bounds[:, 2] - genesis_bounds[:, 2]) * 1000.0, 2
                    ).tolist()
            except Exception as exc:
                root_mesh_bbox_center_delta_mm = f"error:{type(exc).__name__}"

            q_start = np.asarray(preview["positions"][0], dtype=float).reshape(4)
            mover = self.app.sim_scene.mover
            cmd_q = mover.current_4dof_q() if mover is not None else None
            if cmd_q is None:
                cmd_values = None
                actual_values = None
            else:
                cmd_values = np.asarray(
                    [cmd_q.linear_m, cmd_q.roll_rad, cmd_q.theta1_rad, cmd_q.theta2_rad],
                    dtype=float,
                )
                measured = np.asarray(mover.get_dofs_position(), dtype=float).reshape(-1)
                bend_values = measured[np.asarray(mover.bend_indices(), dtype=int)]
                n_seg = max(0, min(int(mover.n_seg), len(bend_values)))
                actual_values = np.asarray(
                    [
                        measured[int(mover.idx_linear())],
                        measured[int(mover.idx_roll())],
                        float(np.mean(bend_values[:n_seg])) if n_seg else 0.0,
                        float(np.mean(bend_values[n_seg:])) if len(bend_values[n_seg:]) else 0.0,
                    ],
                    dtype=float,
                )
            print(
                "[arm_ghost_alignment] plan=%s planned_minus_genesis_plate_mm=%s "
                "rpy_deg=%s start_q_minus_mover_cmd_q=%s "
                "start_q_minus_genesis_measured_q=%s genesis_measured_q=%s "
                "ghost_minus_genesis_root_mesh_bbox_center_mm=%s "
                "root_mesh_z_bounds_delta_mm=%s"
                % (
                    plan_id,
                    np.round(delta_xyz_mm, 2).tolist(),
                    np.round(delta_rpy_deg, 3).tolist(),
                    None if cmd_values is None else np.round(q_start - cmd_values, 5).tolist(),
                    None if actual_values is None else np.round(q_start - actual_values, 5).tolist(),
                    None if actual_values is None else np.round(actual_values, 5).tolist(),
                    root_mesh_bbox_center_delta_mm,
                    root_mesh_z_bounds_delta_mm,
                ),
                flush=True,
            )
        except Exception as exc:
            print(
                "[arm_ghost_alignment] plan=%s comparison failed: %s"
                % (plan_id, str(exc) or type(exc).__name__),
                flush=True,
            )


    def _publish_simulation_status(self, *, force: bool = False) -> None:
        publisher = self.app.simulation_status_publisher
        if publisher is None:
            return
        now = time.monotonic()
        if not force and not self._status_dirty and now - self._last_status_publish_t < 0.5:
            return
        status = self.operator.status(
            sim_time_s=self.app.sim_scene.sim_time_s(float(self.app.params.dt))
        )
        publisher(status)
        self._last_status_publish_t = now
        self._status_dirty = False

    def _maybe_log_mirror_status(self, now: float) -> None:
        a = self.app
        if a.sim_scene.go2 is None or not a.sim_scene.go2.mirror_mode:
            return
        if a.state_source is None:
            return
        if (now - self._t_mirror_status_log) < 2.0:
            return
        self._t_mirror_status_log = now
        age = a.state_source.host_state_age_s() if hasattr(a.state_source, "host_state_age_s") else None
        base_pos = a.state_source.go2_base_pos()
        base_rpy = a.state_source.go2_base_rpy()
        leg_q = a.state_source.go2_leg_q()
        go2_vel = a.state_source.go2_vel()
        endpoint = "dds-v6"
        if age is None:
            link_txt = "no host state yet"
        else:
            link_txt = "host state %.2fs ago" % float(age)
        pos_txt = (
            "(%.3f, %.3f, %.3f)" % (base_pos[0], base_pos[1], base_pos[2])
            if base_pos is not None
            else "none"
        )
        rpy_txt = (
            "(%.3f, %.3f, %.3f)" % (base_rpy[0], base_rpy[1], base_rpy[2])
            if base_rpy is not None
            else "none"
        )
        legs_txt = (
            "12 joints FL=(%.2f,%.2f,%.2f)" % (leg_q[0], leg_q[1], leg_q[2])
            if leg_q is not None and len(leg_q) == 12
            else ("none" if leg_q is None else f"{len(leg_q)} joints")
        )
        print(
            "[sim_mirror] %s | endpoint=%s | go2_base_pos=%s rpy=%s | legs=%s | host_go2_vel=(%.2f,%.2f,%.2f)"
            % (
                link_txt,
                endpoint,
                pos_txt,
                rpy_txt,
                legs_txt,
                float(go2_vel[0]),
                float(go2_vel[1]),
                float(go2_vel[2]),
            )
        )

    def _poll_host_and_update_model(self) -> None:
        a = self.app
        if a.state_source is not None:
            a.state_source.poll()
            reset_seq = int(a.state_source.sim_reset_seq())
            if reset_seq > int(self._applied_sim_reset_seq):
                self._applied_sim_reset_seq = reset_seq
                self.operator.reset()
                # Resetting the arm and leaving the object where it fell makes the
                # next attempt start from a state neither the operator nor the
                # policy ever sees.
                a.sim_scene.reset_sim_target(
                    np.asarray(a.spawn.sim_target_xyz, dtype=float)
                )
                start_q = proto.default_start_sim_q(a._proto_cfg)
                a.sim_scene.maybe_publish_camera(
                    arm_q=(
                        float(start_q.linear_m),
                        float(start_q.roll_rad),
                        float(start_q.theta1_rad),
                        float(start_q.theta2_rad),
                    ),
                    max_hz=float(a.cfg.sim_camera_max_hz),
                    sim_time_s=0.0,
                    force=True,
                    rgb_enabled=bool(a.cfg.sim_camera_rgb),
                    depth_enabled=bool(a.cfg.sim_camera_depth),
                )
                a.sim_scene.maybe_publish_observer_camera(
                    max_hz=float(a.cfg.sim_observer_camera_max_hz),
                    sim_time_s=0.0,
                    force=True,
                )
                self._status_dirty = True

    def _apply_go2_feature_commands(self) -> bool:
        a = self.app
        if a.state_source is None or a.sim_scene.go2 is None:
            return False
        posture_applied = False
        avoid_seq = int(a.state_source.go2_obstacles_avoid_seq())
        if avoid_seq > int(self._applied_go2_obstacles_avoid_seq):
            self._applied_go2_obstacles_avoid_seq = avoid_seq
            enabled = bool(a.state_source.go2_obstacles_avoid_enabled())
            a.sim_scene.go2.set_obstacles_avoid_enabled(enabled)
            print(f"[sim_go2] obstacle_avoid enabled={str(enabled).lower()} (state only)")

        pose_seq = int(a.state_source.go2_sport_pose_seq())
        if pose_seq > int(self._applied_go2_sport_pose_seq):
            self._applied_go2_sport_pose_seq = pose_seq
            pose = str(a.state_source.go2_sport_pose()).strip().lower()
            if pose and not a.sim_scene.go2.mirror_mode:
                posture_applied = bool(a.sim_scene.go2.apply_sport_pose(pose))
                result = "applied" if posture_applied else "ignored"
                print(f"[sim_go2] sport_pose={pose} {result}")
        return posture_applied

    def _cleanup(self) -> None:
        a = self.app
        a.sim_scene.close_frame_dispatchers()
        a.sim_scene.close_camera_publishers()
        if a.sim_scene.walking_metrics is not None:
            try:
                a.sim_scene.walking_metrics.close()
            except Exception as exc:
                print(f"[runtime] walking metrics cleanup failed: {exc}")
        if a.state_source is not None:
            a.state_source.close()
        if a.feedback_pub is not None:
            a.feedback_pub.close()

    def _draw_dynamic_markers(self, cam_origin, cam_look, cam_right):
        a = self.app
        scene = a.sim_scene
        active_dynamic_keys: set[str] = set()
        _HOST_VISIBLE_MARKER_NAMES = frozenset({"ready_pose", "ready_pose_dir"})
        _HOST_CAMERA_MARKER_NAMES = frozenset({"camera_optical", "camera_look", "camera_right"})
        # The replica has its own marker layer. The physical scene
        # is visible only in the native viewer or a direct renderer.
        debug_visible = bool(a.spawn.draw_debug_markers and self.operator.debug_visible
                             and (a.cfg.enable_viewer or scene.camera_render_worker is None))
        if debug_visible and cam_origin is not None and cam_look is not None and cam_right is not None:
            pos_arr = np.asarray(cam_origin, dtype=float).reshape(3)
            active_dynamic_keys.add("sim_camera:sphere")
            a.markers.draw_dynamic_sphere(
                a.sim_scene.scene,
                "sim_camera:sphere",
                pos_arr,
                [0.1, 0.7, 1.0, 0.95],
                0.004,
            )
        if debug_visible and a.state_source is not None:
            for marker in a.state_source.debug_markers():
                if str(marker.get("frame", "world")) != "world":
                    continue
                pos = marker.get("pos", None)
                if not isinstance(pos, (list, tuple)) or len(pos) != 3:
                    continue
                name = str(marker.get("name", "")).strip()
                if (
                    not name
                    or name in _HOST_CAMERA_MARKER_NAMES
                    or name not in _HOST_VISIBLE_MARKER_NAMES
                ):
                    continue
                color_raw = marker.get("color", [0.1, 1.0, 0.1, 0.95])
                if isinstance(color_raw, (list, tuple)) and len(color_raw) >= 3:
                    rgba = [float(color_raw[0]), float(color_raw[1]), float(color_raw[2]), float(color_raw[3]) if len(color_raw) >= 4 else 0.95]
                else:
                    rgba = [0.1, 1.0, 0.1, 0.95]
                radius = float(marker.get("radius", 0.012))
                pos_arr = np.asarray(pos, dtype=float).reshape(3)
                if name != "ready_pose_dir":
                    sphere_key = f"{name}:sphere"
                    active_dynamic_keys.add(sphere_key)
                    a.markers.draw_dynamic_sphere(a.sim_scene.scene, sphere_key, pos_arr, rgba, radius)
                direction = marker.get("dir", None)
                if isinstance(direction, (list, tuple)) and len(direction) == 3:
                    arrow_key = f"{name}:dir"
                    active_dynamic_keys.add(arrow_key)
                    length = float(marker.get("length", 0.09))
                    a.markers.draw_dynamic_arrow(
                        a.sim_scene.scene,
                        arrow_key,
                        pos_arr,
                        np.asarray(direction, dtype=float).reshape(3),
                        rgba,
                        max(0.0025, radius * 0.35),
                        length,
                    )
        a.markers.clear_dynamic_missing(a.sim_scene.scene, active_dynamic_keys)

    def _sample_solved_contacts(self):
        a = self.app
        cid = a.mock_object_catalog.cylinder_id
        obj = a.sim_scene.mock_object_entities.get(cid)
        mover = a.sim_scene.mover
        if (a.state_source is not None and obj is not None and mover.hug_servo_active
                and not a.state_source.timed_arm_active() and a.sim_scene.sim_step_count % 10 == 0
                and mover.released_on_floor(obj, a.sim_scene.floor_link_indices)):
            mover.end_hug()
            a.state_source.finish_hug_servo()
        if a.state_source is not None and a.state_source.manipulation_evaluation_due(
                object_present=obj is not None):
            mover = a.sim_scene.mover
            a.state_source.sample_manipulation_evaluation(
                mover.entity, obj, None, float(a.params.dt), mover=mover, radius_m=cylinder_radius(cid))

    def run(self) -> None:
        a = self.app
        assert a.sim_scene.scene is not None and a.sim_scene.mover is not None
        perf = PerfLogger(
            enabled=bool(getattr(a.cfg, "perf_log_enable", False)),
            interval_s=float(getattr(a.cfg, "perf_log_interval_s", 2.0)),
            log_path=str(getattr(a.cfg, "perf_log_path", "")),
        )
        self._perf = perf
        a.sim_scene.sample_solved_contacts = self._sample_solved_contacts
        a.sim_scene.scene_section = perf.section if perf.enabled else None
        a.sim_scene.camera_timing_sink = perf.observe
        a.sim_scene.go2_timing_sink = perf.observe

        try:
            while True:
                perf.reset_loop()
                t_sec = time.perf_counter()
                # The out-of-band respawn fence is handled before ordinary
                # UI commands so queued view or mock-object work cannot delay
                # resetting the Genesis scene and MPC state.
                self._poll_host_and_update_model()
                self._apply_operator_commands()
                # Update display snapshots before the pre-step camera publish,
                # including the forced render of a paused scene.
                self._update_ik_target_marker()
                sim_target_xyz = a.state_source.sim_target_xyz() if a.state_source is not None else None
                if sim_target_xyz is not None:
                    a.sim_scene.set_sim_target_position(sim_target_xyz)
                self._maybe_log_mirror_status(time.time())
                claw_closed = a.state_source.claw_closed() if a.state_source is not None else False
                a.sim_scene.mover.set_claw_closed(claw_closed)
                if a.state_source is not None and not self.operator.paused and a.state_source.timed_arm_active():
                    a.state_source.advance_sim_time(a.sim_scene.sim_time_s(float(a.params.dt)),
                        a.sim_scene.mover.measured_4dof_q(), float(a.params.dt), begin_hug=a.sim_scene.mover.begin_hug,
                        hold_for_hug=getattr(a.sim_scene.go2, "hold_for_hug", None),
                        read_body=getattr(a.sim_scene.go2, "hug_body_state", None))
                arm = a.state_source.physics_arm_command() if a.state_source is not None else None
                q_errmodel = arm.q if arm is not None else None
                perf.section("poll", t_sec)
                t_sec = time.perf_counter()
                if a.sim_scene.go2 is not None:
                    if bool(getattr(a.state_source, 'robot_mirror_active', False)):
                        a.sim_scene.go2.enable_robot_mirror()
                    posture_applied = self._apply_go2_feature_commands()
                    go2_mirror = bool(a.sim_scene.go2.mirror_mode)
                    if go2_mirror and a.state_source is not None:
                        base_pos = a.state_source.go2_base_pos()
                        base_rpy = a.state_source.go2_base_rpy()
                        if base_pos is not None and base_rpy is not None:
                            leg_q = a.state_source.go2_leg_q()
                            a.sim_scene.go2.apply_mirror_pose(base_pos, base_rpy, leg_q=leg_q)
                    elif not posture_applied:
                        gait = getattr(a.sim_scene.go2, '_home_gait', None)
                        if gait and a.state_source is not None:
                            go2_vel, request, sequence, segment, brake_circle = a.state_source.gait_motion()
                            gait.receive(request, sequence, segment, brake_circle)
                            if gait.active or request not in (None, 'brake'):
                                q = a.sim_scene.mover.measured_4dof_q()
                                a.sim_scene.go2._gait_arm_home = bool(np.all(np.abs(np.array(
                                    [q.linear_m,q.roll_rad,q.theta1_rad,q.theta2_rad]) -
                                    [-.12,0,-np.deg2rad(34),np.deg2rad(34)]) <= [.001,.015,.015,.015]))
                        else:
                            go2_vel = a.state_source.go2_vel() if a.state_source is not None else (0.,0.,0.)
                        a.sim_scene.go2.set_planar_velocity(
                            float(go2_vel[0]),
                            float(go2_vel[1]),
                            float(go2_vel[2]),
                        )
                    if q_errmodel is not None:
                        a.sim_scene.go2.set_arm_q_for_metrics(
                            (
                                float(q_errmodel.linear_m),
                                float(q_errmodel.roll_rad),
                                float(q_errmodel.theta1_rad),
                                float(q_errmodel.theta2_rad),
                            )
                        )
                perf.section("go2", t_sec)
                t_sec = time.perf_counter()
                did_step = self.operator.should_step()
                if q_errmodel is not None and (did_step or arm.measured):
                    a.sim_scene.apply_sim_q(
                        q_errmodel,
                        measured=arm.measured,
                        automatic=arm.automatic,
                        linear_velocity_m_s=0.0 if self.operator.paused else arm.linear_velocity_m_s,
                        roll_velocity_rad_s=0.0 if self.operator.paused else arm.roll_velocity_rad_s,
                        timed_velocity=None if self.operator.paused else arm.timed_velocity,
                    )
                    # The joint values the sim is actually driving.  Neither the panel
                    # nor the log showed these, so a pose found by hand could not be
                    # carried anywhere else.  Rate limited, and only when it moves.
                    _q = (float(q_errmodel.linear_m), float(q_errmodel.roll_rad),
                          float(q_errmodel.theta1_rad), float(q_errmodel.theta2_rad))
                    _now = time.perf_counter()
                    _prev = getattr(self, '_last_logged_q', None)
                    if bool(getattr(a.cfg, "perf_log_enable", False)) and (_prev is None or (
                        _now - getattr(self, '_last_logged_q_at', 0.0) >= 1.0
                        and max(abs(x - y) for x, y in zip(_q, _prev)) > 1e-3
                    )):
                        self._last_logged_q = _q
                        self._last_logged_q_at = _now
                        print('[runtime] arm q = [%.4f, %.4f, %.4f, %.4f]' % _q, flush=True)
                perf.section("command", t_sec)

                t_sec = time.perf_counter()
                sim_time_s = a.sim_scene.sim_time_s(float(a.params.dt))
                observer_dirty = self.operator.take_observer_dirty()
                observer_pre_submitted = False
                observer_needs_frame = (
                    float(a.sim_scene._last_observer_camera_publish_t) <= 0.0
                )
                share_camera_state = (
                    getattr(a.sim_scene, "camera_render_worker", None) is not None
                    and a.sim_scene.hand_eye_enabled and a.sim_scene.observer_enabled
                    and a.mock_object_state.state not in {"executing", "attached"}
                )
                if not share_camera_state and (did_step or observer_dirty or observer_needs_frame):
                    # Feed the asynchronous observer renderer before a
                    # potentially expensive physics/MPC step.  The snapshot
                    # is immutable and the worker remains latest-only, so
                    # this never runs Genesis concurrently with physics.
                    observer_pre_submitted = a.sim_scene.maybe_publish_observer_camera(
                        max_hz=float(a.cfg.sim_observer_camera_max_hz),
                        sim_time_s=sim_time_s,
                        force=observer_dirty,
                    )
                perf.section("observer_pre", t_sec)
                t_sec = time.perf_counter()
                feedback_due = a.feedback_pub is not None and self._feedback_due(sim_time_s)
                # Use the very same pre-physics sample that feeds the gait.
                # Never retain it for camera capture after the step.
                scene = a.sim_scene
                walk_snapshot = None
                if (feedback_due and did_step and scene.go2_entity is not None
                        and scene.go2 is not None and not scene.go2.mirror_mode):
                    walk_snapshot = scene.go2.read_walk_snapshot()
                feedback_snapshot = walk_snapshot
                if (feedback_due and did_step and feedback_snapshot is None
                        and scene.go2_entity is not None and scene.go2 is not None
                        and not scene.go2.mirror_mode):
                    feedback_snapshot = scene.go2.posture_feedback_snapshot()
                if (feedback_due and feedback_snapshot is None and scene.go2_entity is not None
                        and (scene.go2 is None or not scene.go2.mirror_mode)
                        and scene.mover is not None and scene.mover.entity is scene.go2_entity
                        and getattr(a.cfg, "cpu_physics", False)):
                    from elesim_sim.simulation.genesis.control_state import EntityFeedback

                    feedback_snapshot = EntityFeedback.read_cpu(scene.go2_entity)
                self._refresh_tip_feedback_cache(feedback_due, feedback_snapshot)
                sim_tip = self._sim_tip_cache
                sim_tip_dir = self._sim_tip_dir_cache
                cam_origin = cam_look = cam_right = None
                # Camera pose is only consumed by the bounded feedback
                # snapshot below.  Calling camera_axes_world on every outer
                # loop can fall through to Genesis get_transform(), which
                # synchronizes the GPU even while telemetry is not due (and
                # while the first camera frame is still being produced).
                cam_axes = self._camera_axes_for_feedback(feedback_due)
                if cam_axes is not None:
                    cam_origin, cam_look, cam_right = cam_axes
                if feedback_due:
                    sim_wall_elapsed_s = a.sim_scene.sim_wall_elapsed_s()
                    sim_realtime_factor = a.sim_scene.sim_realtime_factor(float(a.params.dt))
                    sim_step_count = int(a.sim_scene.sim_step_count)
                    with a.feedback_pub.frame() as frame_feedback:
                        mover = scene.mover
                        if mover is None:
                            arm_feedback_q = None
                        elif feedback_snapshot is not None and feedback_snapshot.entity is mover.entity:
                            arm_feedback_q = mover.four_dof_q(feedback_snapshot.position[list(mover.dofs_idx_local)])
                        else:
                            arm_feedback_q = mover.measured_4dof_q()
                        frame_feedback.send_actual_tip(
                            sim_tip,
                            sim_tip_dir,
                            arm_q=arm_feedback_q,
                            camera_origin=cam_origin,
                            camera_look=cam_look,
                            camera_right=cam_right,
                            sim_time_s=sim_time_s,
                            sim_wall_elapsed_s=sim_wall_elapsed_s,
                            sim_realtime_factor=sim_realtime_factor,
                            sim_step_count=sim_step_count,
                        )
                        if a.sim_scene.go2_entity is not None and (
                            a.sim_scene.go2 is None or not a.sim_scene.go2.mirror_mode
                        ):
                            camera_base_pose = frame_feedback.send_go2_base(
                                a.sim_scene.go2_entity,
                                sim_time_s=sim_time_s,
                                sim_wall_elapsed_s=sim_wall_elapsed_s,
                                sim_realtime_factor=sim_realtime_factor,
                                sim_step_count=sim_step_count,
                                home_gait=getattr(a.sim_scene.go2, '_home_gait', None),
                                snapshot=feedback_snapshot,
                                leg_dof_indices=getattr(a.sim_scene.go2, 'leg_dof_indices', None),
                                go2_controller_fault=getattr(a.sim_scene.go2, 'fault_reason', ''),
                                go2_locomotion_stage=getattr(a.sim_scene.go2, 'locomotion_stage', 'unknown'),
                            )
                            refresh = getattr(a.sim_scene.go2, "refresh_camera_feedback", None)
                            if camera_base_pose is not None:
                                if callable(refresh):
                                    refresh(*camera_base_pose, snapshot=feedback_snapshot)
                                clearance = getattr(a.state_source, "arm_clearance", None)
                                if clearance is not None:
                                    clearance.update_base(*camera_base_pose)
                perf.section("feedback", t_sec)
                t_sec = time.perf_counter()
                if getattr(getattr(scene.scene, "visualizer", None), "defer_rigid_viewer_sync", False):
                    # The standalone viewer alone consumes these markers. Publish
                    # their latest values with the pose under one render lock.
                    # A tick without telemetry has no new camera sample. Keep
                    # the previous one until feedback explicitly replaces it.
                    if feedback_due or scene.viewer_markers is None:
                        scene.viewer_markers = partial(self._draw_dynamic_markers, cam_origin, cam_look, cam_right)
                else:
                    self._draw_dynamic_markers(cam_origin, cam_look, cam_right)
                perf.section("markers", t_sec)
                t_sec = time.perf_counter()
                if did_step:
                    if walk_snapshot is None:
                        a.sim_scene.step()
                    else:
                        a.sim_scene.step(walk_snapshot)
                elif a.sim_scene.visualizer_max_hz > 0:
                    a.sim_scene.update_visualizer_if_due(advanced=False)
                perf.section("physics", t_sec)
                perf.mark_step(did_step, float(a.params.dt))
                q_cam = q_errmodel
                arm_q = None
                if q_cam is not None:
                    arm_q = (
                        float(q_cam.linear_m),
                        float(q_cam.roll_rad),
                        float(q_cam.theta1_rad),
                        float(q_cam.theta2_rad),
                    )
                t_sec = time.perf_counter()
                hand_eye_needs_frame = (
                    float(a.sim_scene._last_camera_publish_t) <= 0.0
                )
                camera_options = {}
                if share_camera_state:
                    camera_options["snapshot_factory"] = a.sim_scene._shared_camera_snapshot()
                lidar = getattr(scene, "lidar_worker", None)
                # Sample both request clocks before either sensor reads Genesis.
                # Separate reads can straddle a wall deadline and leave two
                # equal-rate streams one physics tick apart for an entire run.
                # Actual timestamps still belong to the measured pose.
                request_wall_s = None
                defer_camera = False
                if lidar is not None and did_step:
                    request_wall_s = time.monotonic()
                    capture_time = scene.sim_time_s(float(a.params.dt))
                    ticket = lidar.capture(capture_time, partial(
                        scene._capture_lidar_pose, capture_time,
                        moving_target=a.spawn.sim_target_enable and a.spawn.sim_target_gravity,
                    ), request_wall_s=request_wall_s)
                    if ticket is not None:
                        camera_options["snapshot_factory"] = lambda ticket=ticket, **_: ticket
                    elif not (self._force_hand_eye_capture or hand_eye_needs_frame):
                        # Rejoin the next common deadline after a forced camera
                        # shot, e.g. while paused or priming a replacement scene.
                        defer_camera = lidar.awaiting_shared_pose(float(a.cfg.sim_camera_max_hz))
                if did_step or self._force_hand_eye_capture or hand_eye_needs_frame:
                    hand_eye_submitted = not defer_camera and a.sim_scene.maybe_publish_camera(
                        arm_q=arm_q,
                        max_hz=float(a.cfg.sim_camera_max_hz),
                        sim_time_s=a.sim_scene.sim_time_s(float(a.params.dt)),
                        force=self._force_hand_eye_capture,
                        request_wall_s=request_wall_s,
                        rgb_enabled=bool(a.cfg.sim_camera_rgb),
                        depth_enabled=bool(a.cfg.sim_camera_depth),
                        **camera_options,
                    )
                    mock_state = a.mock_object_state.state
                    if mock_state == "executing" and a.sim_scene.mover is not None:
                        actual = a.sim_scene.mover.measured_4dof_q()
                        a.mock_object_state.observe_q(
                            (actual.linear_m, actual.roll_rad, actual.theta1_rad, actual.theta2_rad)
                        )
                        next_mock_state = a.mock_object_state.state
                        if next_mock_state != mock_state:
                            self._status_dirty = True
                        mock_state = next_mock_state
                    if mock_state == "attached":
                        tip = a.sim_scene.actual_tip_world(a.layout)
                        snapshot = a.mock_object_state.snapshot()
                        if tip is not None:
                            a.sim_scene.set_mock_object_pose(
                                str(snapshot["asset_id"]),
                                tuple(float(v) for v in tip),
                                (0.0, 0.0, 0.0),
                            )
                    if hand_eye_submitted:
                        self._force_hand_eye_capture = False
                if not observer_pre_submitted:
                    observer_needs_frame = (
                        float(a.sim_scene._last_observer_camera_publish_t) <= 0.0
                    )
                    if did_step or observer_dirty or observer_needs_frame:
                        a.sim_scene.maybe_publish_observer_camera(
                            max_hz=float(a.cfg.sim_observer_camera_max_hz),
                            sim_time_s=a.sim_scene.sim_time_s(float(a.params.dt)),
                            force=observer_dirty,
                            **(camera_options if share_camera_state else {}),
                        )
                paced = did_step and bool(getattr(a.params, "realtime", True))
                if paced:
                    factor = float(getattr(a.params, "realtime_factor", 1.0)) * float(self.operator.speed)
                    window = getattr(lidar, "publication_window", None)
                    if window is not None:
                        window.offer(scene.pacing_deadline(float(a.params.dt), factor))
                perf.section("camera", t_sec)
                t_sec = time.perf_counter()
                # Publish the solved state in the available slack. This keeps
                # status publication off the path to the next step.
                status_first = paced and scene.uses_isolated_pacing(a.params.dt, factor)
                if status_first:
                    self._publish_simulation_status()
                    perf.section("status", t_sec)
                    t_sec = time.perf_counter()
                if paced:
                    a.sim_scene.throttle_realtime(float(a.params.dt), realtime_factor=factor,
                                                  feedback_due=feedback_due)
                elif not did_step:
                    time.sleep(min(0.02, float(a.params.dt)))
                perf.section("pacing", t_sec)
                if not status_first:
                    t_sec = time.perf_counter()
                    self._publish_simulation_status()
                    perf.section("status", t_sec)
                perf.report_if_due()
        except KeyboardInterrupt:
            pass
        finally:
            perf.close()
            self._cleanup()


class GenesisApp:
    """Thin orchestrator over asset/runtime/control components."""

    def __init__(
        self,
        params: Optional[SimParam] = None,
        cfg: Optional[SimConfig] = None,
        limit: Optional[JointLimit] = None,
        model: Optional[SpawnConfig] = None,
        *,
        urdf_export_cfg: Optional[UrdfExportConfig] = None,
        go2_locomotion_config: Optional[Go2LocomotionConfig] = None,
        mapping_cfg: Optional[proto.SimMappingConfig] = None,
        endpoint: Optional[str] = None,
        enable_link: Optional[bool] = None,
        state_source: Optional[Any] = None,
        feedback_publisher: Optional[Any] = None,
        frame_hub: Optional[Any] = None,
        video_mailboxes: Optional[Any] = None,
        operator_mailbox: Optional[Any] = None,
        simulation_status_publisher: Optional[Any] = None,
        dds_settings: Optional[Any] = None,
        rgbd_topic: str = "/elesim/sim_default/rgbd/frame",
        rgbd_endpoint_id: str = "sim-default",
        rgbd_boot_id: str = "",
        rgbd_wire_format: str = "raw-rgbd-v1",
        runtime_ready_event: Optional[Any] = None,
        mock_object_state: Optional[MockObjectState] = None,
    ):
        self.params = params if params is not None else SimParam()
        self.cfg = cfg if cfg is not None else SimConfig()
        from .config.defaults import build_mapping_config, default_app_config_bundle
        defaults = default_app_config_bundle()
        self.limit = limit if limit is not None else defaults.joint_limit
        self.spawn = model if model is not None else SpawnConfig()
        self.urdf_export_cfg = urdf_export_cfg if urdf_export_cfg is not None else UrdfExportConfig()
        self.go2_locomotion_config = (
            go2_locomotion_config if go2_locomotion_config is not None else Go2LocomotionConfig()
        )
        self._proto_cfg = mapping_cfg if mapping_cfg is not None else build_mapping_config(
            self.limit, defaults.arm_mapping_config)
        self.layout = JointLayout()
        self.markers = MarkerSet()
        viewer_enabled = bool(self.cfg.enable_viewer)
        visualizer_max_hz = max(0.0, float(getattr(self.cfg, "visualizer_max_hz", 0.0)))
        self.sim_scene = SimScene(
            _isolated_cpu_pacing=bool(getattr(self.cfg, "cpu_physics", False)
                                      and getattr(self.cfg, "physics_core", -1) >= 0
                                      and getattr(self.cfg, "physics_isolate_workers", False)),
            frame_hub=frame_hub,
            video_mailboxes=video_mailboxes,
            camera_gpu_convert=bool(self.cfg.camera_gpu_convert),
            update_visualizer_on_step=bool(viewer_enabled and visualizer_max_hz <= 0.0),
            visualizer_max_hz=visualizer_max_hz if viewer_enabled else 0.0,
        )
        self.mock_object_state = mock_object_state or MockObjectState(
            MockObjectCatalog(resolve_mock_object_catalog_root(_REPO_ROOT), hug_cylinder_mm=self.cfg.hug_cylinder_mm)
        )
        self.mock_object_catalog = self.mock_object_state.catalog
        self.imported_scene = None
        self.imported_scene_entities = {}
        self.state_source = state_source
        self.feedback_pub = feedback_publisher
        self.operator_mailbox = operator_mailbox
        self.simulation_status_publisher = simulation_status_publisher
        self.dds_settings = dds_settings
        self.rgbd_topic = (
            str(rgbd_topic).strip()
            or "/elesim/sim_default/rgbd/frame"
        )
        self.rgbd_endpoint_id = str(rgbd_endpoint_id)
        self.rgbd_boot_id = str(rgbd_boot_id)
        self.rgbd_wire_format = str(rgbd_wire_format).strip().lower() or "raw-rgbd-v1"
        self.runtime_ready_event = runtime_ready_event
        if self.cfg.sim_camera_enable and not self.rgbd_topic.startswith("/"):
            raise ValueError(
                "simulated RGB-D requires an absolute DDS rgbd_topic"
            )

    def build_physics(self) -> None:
        urdf_path = AssetProcessor(self).prepare_assets()
        RuntimePrep(self).init_genesis(urdf_path, attach_scene_cameras=False, build_only=True)

    def run(self) -> None:
        urdf_path = AssetProcessor(self).prepare_assets()
        runtime = RuntimePrep(self)
        async_cameras = (
            str(getattr(self.cfg, "camera_execution", "sync_legacy")).strip().lower()
            == "async_process"
            and (
                (
                    bool(self.cfg.sim_camera_enable)
                    and str(self.cfg.hand_eye_config).strip()
                )
                or bool(self.cfg.sim_observer_camera_enable)
            )
        )
        try:
            streams: dict[str, tuple[int, int]] = {}
            if async_cameras:
                if bool(self.cfg.sim_camera_enable) and str(self.cfg.hand_eye_config).strip():
                    streams["hand_eye_preview"] = (
                        int(self.cfg.sim_camera_width),
                        int(self.cfg.sim_camera_height),
                    )
                if bool(self.cfg.sim_observer_camera_enable):
                    streams["observer"] = (
                        int(self.cfg.sim_observer_camera_width),
                        int(self.cfg.sim_observer_camera_height),
                    )
            # A manifest's revision is only known after physics validation.
            # For the static recipe overlap spawn and imports, never scene builds.
            early_import = (
                async_cameras and self.cfg.use_gpu and not self.cfg.scene_manifest
            )
            if early_import:
                self.sim_scene.configure_camera_render_worker(
                    runtime.camera_render_spec(urdf_path), streams, wait=False, defer_build=True,
                )
                print("[sim-camera] started worker imports before physics", flush=True)
            camera_start_deadline = 0.0

            def launch_camera_workers() -> None:
                nonlocal camera_start_deadline
                # Keep the Genesis builds separate. The visual replicas only
                # need the built scene's recipe, so start them before MPC JIT.
                camera_start_deadline = time.monotonic() + float(
                    getattr(self.cfg, "camera_worker_start_timeout_s", 180.0)
                )
                if early_import:
                    self.sim_scene.camera_render_worker.allow_scene_build()
                    return
                self.sim_scene.configure_camera_render_worker(
                    runtime.camera_render_spec(urdf_path),
                    streams,
                    wait=False,
                )
                print("[sim-camera] render workers started after physics build", flush=True)

            init_options = {}
            if early_import and self.cfg.use_go2:
                cfg = self.go2_locomotion_config
                if (not cfg.mirror_from_host and cfg.mode == "pympc"
                        and cfg.mpc_solver_backend == "jax_mppi"):
                    # JAX competes with model loading. Start once the robot is
                    # loaded, before the independent Genesis scene build.
                    def prepare_optimizer(_scene):
                        runtime.optimizer_factory = pool.submit(_prepare_mppi, cfg).result

                    init_options["before_build"] = prepare_optimizer

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-mppi-init") as pool:
                runtime.init_genesis(
                    urdf_path,
                    attach_scene_cameras=not async_cameras,
                    after_scene_build=launch_camera_workers if async_cameras else None,
                    **init_options,
                )
            if async_cameras:
                worker = self.sim_scene.camera_render_worker
                assert worker is not None
                t_wait = time.perf_counter()
                if not worker.wait_ready(timeout_s=camera_start_deadline - time.monotonic()):
                    raise RuntimeError(worker.failure or "camera render worker failed during startup")
                print(
                    "[sim-camera] render workers ready; "
                    f"wait after controller initialization={time.perf_counter() - t_wait:.2f}s",
                    flush=True,
                )
            if getattr(self.cfg, "lidar_hz", 0.) > 0:
                from elesim_sim.simulation.lidar_worker import LidarWorker

                spec = runtime.camera_render_spec(urdf_path)
                # Even a camera-free run needs the full named joint order.
                self.sim_scene.camera_joint_names = tuple(spec.robot_joint_names)
                lidar = self.sim_scene.lidar_worker = LidarWorker(
                    hz=self.cfg.lidar_hz, stride=self.cfg.lidar_stride,
                    separate_process=self.cfg.lidar_process, settings=self.dds_settings,
                    pace_publication=bool(self.cfg.lidar_process and self.cfg.cpu_physics
                                          and self.cfg.physics_isolate_workers and self.params.realtime),
                    endpoint_id=self.rgbd_endpoint_id, boot_id=self.rgbd_boot_id,
                )
                lidar.configure(spec, self.sim_scene.camera_render_epoch,
                                timeout_s=self.cfg.camera_worker_start_timeout_s)
                print(f"[sim-lidar] virtual Go2 sensor ready at up to {self.cfg.lidar_hz:g} Hz, "
                      f"stride={self.cfg.lidar_stride}, separate_process={self.cfg.lidar_process}",
                      flush=True)
        except BaseException:
            # A worker may already own a CUDA context when the main scene
            # fails to build (or vice versa).  Always tear it down before
            # propagating the original startup error so Compose restart loops
            # do not accumulate orphan renderer processes.
            self.sim_scene.close_frame_dispatchers()
            self.sim_scene.close_camera_publishers()
            raise
        try:
            self.sim_scene.configure_frame_dispatchers()
            self.sim_scene.start_frame_dispatchers()
            first_frame_timeout = float(
                getattr(self.cfg, "camera_first_frame_timeout_s", 30.0)
            )

            # Submit to both independent camera processes before waiting for
            # either result. Keep the first-frame requirement for each stream.
            primed_streams = []
            if self.sim_scene.hand_eye_enabled:
                if not self.sim_scene.maybe_publish_camera(
                    arm_q=None,
                    max_hz=float(self.cfg.sim_camera_max_hz),
                    sim_time_s=0.0,
                    force=True,
                    rgb_enabled=bool(self.cfg.sim_camera_rgb),
                    depth_enabled=bool(self.cfg.sim_camera_depth),
                ):
                    raise RuntimeError("initial hand-eye camera frame was rejected")
                primed_streams.append(("hand_eye_preview", "hand-eye"))
            if self.sim_scene.observer_enabled:
                if not self.sim_scene.maybe_publish_observer_camera(
                    max_hz=float(self.cfg.sim_observer_camera_max_hz),
                    sim_time_s=0.0,
                    force=True,
                ):
                    raise RuntimeError("initial observer camera frame was rejected")
                primed_streams.append(("observer", "observer"))
            for stream, label in primed_streams:
                if not self.sim_scene.flush_video_frame(
                    stream, timeout_s=first_frame_timeout
                ):
                    worker = self.sim_scene.camera_render_worker
                    detail = worker.failure if worker is not None else "timeout"
                    raise RuntimeError(
                        f"initial {label} camera frame unavailable: {detail or 'timeout'}"
                    )
        except BaseException:
            self.sim_scene.close_frame_dispatchers()
            self.sim_scene.close_camera_publishers()
            raise
        try:
            from elesim_sim.simulation.physics_cpu import physics_affinity
            with physics_affinity(getattr(self.cfg, "physics_core", -1)):
                # Scene and JIT setup create a large Python object graph.
                # Pay one full scan before admitting the first control tick.
                # Keep automatic collection and its thresholds unchanged.
                if getattr(self.cfg, "cpu_physics", False) and gc.isenabled():
                    started = time.perf_counter()
                    reclaimed = gc.collect(2)
                    print(f"[runtime] CPU startup GC reclaimed={reclaimed} "
                          f"elapsed_ms={(time.perf_counter()-started)*1000.:.2f}", flush=True)
                if self.runtime_ready_event is not None:
                    self.runtime_ready_event.set()
                    print("[runtime] scene/media readiness gate opened", flush=True)
                SimRuntime(self).run()
        finally:
            self.sim_scene.close_frame_dispatchers()
            # Construction can fail before SimRuntime enters its cleanup block.
            self.sim_scene.close_camera_publishers()


def _select_compute_backend(config: SimConfig, *, force_cpu: bool) -> SimConfig:
    return replace(config, use_gpu=False) if force_cpu else config


def run_runtime(
    *,
    config_path: Optional[str] = None,
    config_mode: Optional[str] = None,
    argv: Optional[list[str]] = None,
    model_bundle: str = "",
    state_source: Optional[Any] = None,
    feedback_publisher: Optional[Any] = None,
    frame_hub: Optional[Any] = None,
    video_mailboxes: Optional[Any] = None,
    operator_mailbox: Optional[Any] = None,
    simulation_status_publisher: Optional[Any] = None,
    dds_settings: Optional[Any] = None,
    rgbd_topic: str = "/elesim/sim_default/rgbd/frame",
    rgbd_endpoint_id: str = "sim-default",
    rgbd_boot_id: str = "",
    rgbd_wire_format: str = "raw-rgbd-v1",
    runtime_ready_event: Optional[Any] = None,
    mock_object_state: Optional[MockObjectState] = None,
    build_only: bool = False,
    render_only: bool = False,
) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config/config.yaml"),
        help="path to YAML config file",
    )
    ap.add_argument("--mode", default=config_mode, help="select a profile from the application YAML")
    ap.add_argument("--scene-manifest", default="", help="immutable reconstructed scene.json, loaded before scene build")
    ap.add_argument("--perf-log", action="store_true", help="print periodic sim loop timing")
    ap.add_argument("--perf-interval", type=float, default=None, help="perf log interval in seconds")
    ap.add_argument("--perf-log-file", default=None, help="write perf CSV to this path or directory")
    ap.add_argument("--cpu", action="store_true", help="run Genesis on CPU for this process")
    ap.add_argument(
        "--camera-gpu-convert",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="use CUDA tensor conversion before the camera host transfer",
    )
    viewer_options = ap.add_mutually_exclusive_group()
    viewer_options.add_argument(
        "--viewer",
        action="store_true",
        help="enable the native Genesis viewer for this process",
    )
    viewer_options.add_argument(
        "--no-viewer",
        action="store_true",
        help="disable Genesis viewer for profiling/headless runs",
    )
    ap.add_argument("--no-sim-camera", action="store_true", help="disable simulated RGB-D camera")
    ap.add_argument("--sim-camera-hz", type=float, default=None, help="override simulated camera publish rate")
    ap.add_argument("--sim-camera-rgb", action=argparse.BooleanOptionalAction, default=None, help="enable/disable simulated camera RGB rendering")
    ap.add_argument("--sim-camera-depth", action=argparse.BooleanOptionalAction, default=None, help="enable/disable simulated camera depth rendering")
    ap.add_argument("--sim-camera-jpeg-quality", type=int, default=None, help="override simulated camera JPEG quality")
    ap.add_argument(
        "--sim-camera-size",
        default=None,
        metavar="WIDTHxHEIGHT",
        help="override simulated camera resolution, e.g. 424x240",
    )
    ap.add_argument("--no-debug-markers", action="store_true", help="disable dynamic debug markers")
    command_line = list(argv or [])
    if config_path is not None:
        command_line = ["--config", str(config_path), *command_line]
    args = ap.parse_args(command_line if (argv is not None or config_path is not None) else None)

    bundle = load_app_config(args.config, mode=args.mode)
    sim_cfg = _select_compute_backend(bundle.sim_config, force_cpu=bool(args.cpu))
    if args.scene_manifest:
        manifest = Path(args.scene_manifest).expanduser().absolute()
        sim_cfg = replace(sim_cfg, scene_manifest=str(manifest))
    if sim_cfg.scene_manifest:
        from elesim_sim.simulation.scene_artifact import verify_scene_revision
        verify_scene_revision(sim_cfg.scene_manifest)
    spawn_cfg = bundle.spawn_config
    if str(model_bundle).strip():
        sim_cfg = replace(
            sim_cfg,
            build_dir=os.path.abspath(str(model_bundle)),
        )
    if args.perf_log or args.perf_interval is not None or args.perf_log_file is not None:
        sim_cfg = replace(
            sim_cfg,
            perf_log_enable=True if args.perf_log or args.perf_log_file is not None else bool(sim_cfg.perf_log_enable),
            perf_log_interval_s=(
                float(args.perf_interval)
                if args.perf_interval is not None
                else float(sim_cfg.perf_log_interval_s)
            ),
            perf_log_path=str(args.perf_log_file) if args.perf_log_file is not None else str(sim_cfg.perf_log_path),
        )
    if args.viewer:
        sim_cfg = replace(sim_cfg, enable_viewer=True)
    elif args.no_viewer:
        sim_cfg = replace(sim_cfg, enable_viewer=False)
    if args.camera_gpu_convert is not None:
        sim_cfg = replace(sim_cfg, camera_gpu_convert=bool(args.camera_gpu_convert))
    if args.no_sim_camera:
        sim_cfg = replace(sim_cfg, sim_camera_enable=False, sim_observer_camera_enable=False)
    if args.sim_camera_hz is not None:
        sim_cfg = replace(sim_cfg, sim_camera_max_hz=max(1.0, float(args.sim_camera_hz)))
    if args.sim_camera_rgb is not None:
        sim_cfg = replace(sim_cfg, sim_camera_rgb=bool(args.sim_camera_rgb))
    if args.sim_camera_depth is not None:
        sim_cfg = replace(sim_cfg, sim_camera_depth=bool(args.sim_camera_depth))
    if args.sim_camera_jpeg_quality is not None:
        sim_cfg = replace(sim_cfg, sim_camera_jpeg_quality=max(1, min(100, int(args.sim_camera_jpeg_quality))))
    if args.sim_camera_size:
        try:
            raw_w, raw_h = str(args.sim_camera_size).lower().split("x", 1)
            sim_cfg = replace(sim_cfg, sim_camera_width=max(1, int(raw_w)), sim_camera_height=max(1, int(raw_h)))
        except Exception as exc:
            raise SystemExit(f"invalid --sim-camera-size {args.sim_camera_size!r}; expected WIDTHxHEIGHT") from exc
    if args.no_debug_markers:
        spawn_cfg = replace(spawn_cfg, draw_debug_markers=False)
    app = GenesisApp(
        params=bundle.sim_param,
        cfg=sim_cfg,
        limit=bundle.joint_limit,
        model=spawn_cfg,
        urdf_export_cfg=bundle.urdf_export_config,
        go2_locomotion_config=bundle.go2_locomotion_config,
        mapping_cfg=bundle.mapping_config,
        state_source=state_source,
        feedback_publisher=feedback_publisher,
        frame_hub=frame_hub,
        video_mailboxes=video_mailboxes,
        operator_mailbox=operator_mailbox,
        simulation_status_publisher=simulation_status_publisher,
        dds_settings=dds_settings,
        rgbd_topic=rgbd_topic,
        rgbd_endpoint_id=rgbd_endpoint_id,
        rgbd_boot_id=rgbd_boot_id,
        rgbd_wire_format=rgbd_wire_format,
        runtime_ready_event=runtime_ready_event,
        mock_object_state=mock_object_state,
    )
    try:
        if render_only:
            from elesim_sim.vision.sim_camera.async_worker import warm_render_cache

            urdf = AssetProcessor(app).prepare_assets()
            spec = RuntimePrep(app).camera_render_spec(urdf)
            warm_render_cache(gs, spec, observer=sim_cfg.sim_observer_camera_enable,
                              hand_eye=bool(sim_cfg.sim_camera_enable and spec.hand_eye_config))
        elif build_only:
            app.build_physics()
        else:
            from elesim_sim.simulation.physics_cpu import worker_affinity

            with worker_affinity(getattr(sim_cfg, "physics_core", -1),
                                 isolate_workers=getattr(sim_cfg, "physics_isolate_workers", False)):
                app.run()
    finally:
        # The supported Genesis teardown persists compiled kernels. Do not
        # dump Quadrants caches while the live runtime still owns the kernels.
        gs.destroy()


def _run() -> None:
    run_runtime()


@graceful_sigterm()
def main() -> None:
    configure_tracing("elesim-sim", local_log=True)
    try:
        with span("sim.process.run"):
            _run()
    finally:
        shutdown_tracing()


if __name__ == "__main__":
    main()
