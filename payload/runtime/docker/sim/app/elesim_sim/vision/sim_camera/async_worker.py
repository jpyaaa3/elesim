"""Process-isolated, latest-only Genesis camera rendering.

The physics Scene must not be rendered from a helper thread: Genesis owns the
Scene and its device context, and the synchronous camera API can force a GPU
readback.  This module therefore owns a small visual-only Scene in a separate
process.  The parent sends bounded state snapshots and receives frame metadata
through latest-only queues; pixel buffers stay in fixed shared-memory slots.

The module deliberately has no top-level Genesis import.  This keeps the
parent-side scheduler usable by unit tests and prevents a failed render worker
from making the Sim control process un-importable.
"""

from __future__ import annotations

from elesim_sim.simulation.mock_objects import cylinder_radius
from elesim_sim.simulation.robot_colors import apply_robot_colors

from dataclasses import dataclass, field, replace
import multiprocessing as mp
from multiprocessing.queues import Queue
import os
import platform
import queue
import sys
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable, Mapping, Optional

import numpy as np

from elesim_sim.vision.sim_camera.types import SimCameraFrame, SimCameraIntrinsics


def _share_camera_imports(use_gpu, stream_count):
    return (
        stream_count > 1 and use_gpu
        and "microsoft" in platform.release().lower()
        and os.environ.get("OPENBLAS_NUM_THREADS") == "1"
        and "forkserver" in mp.get_all_start_methods()
    )


def start_camera_imports(config, argv):
    """Overlap only the private server's CPU imports with the Sim imports."""
    if (config.camera_execution != "async_process" or not config.sim_camera_enable
            or not config.sim_observer_camera_enable or not str(config.hand_eye_config).strip()
            or "--cpu" in argv or "--no-sim-camera" in argv
            or os.environ.get("GALLIUM_DRIVER") != "d3d12"
            or os.environ.get("PYOPENGL_PLATFORM") != "glx"
            or not _share_camera_imports(config.use_gpu, 2)):
        return
    from elesim_sim.cache import prepare_runtime_cache

    prepare_runtime_cache()
    try:
        from multiprocessing import forkserver

        mp.set_forkserver_preload([__package__ + "._camera_preload"])
        # This only starts the server interpreter. Workers and their GL
        # contexts are still created by start_for_scene after model validation.
        forkserver.ensure_running()
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        print(f"[sim-camera-worker] deferring camera imports: {exc}", flush=True)


@dataclass(frozen=True)
class CameraRenderSpec:
    """Immutable recipe used to construct the visual-only Genesis Scene."""

    urdf_path: str
    robot_pos: tuple[float, float, float]
    robot_euler_deg: tuple[float, float, float]
    use_gpu: bool
    gpu_convert: bool
    dt: float
    gravity: tuple[float, float, float]
    substeps: int
    floor: bool
    hand_eye_config: str = ""
    hand_eye_width: int = 640
    hand_eye_height: int = 480
    hand_eye_fov_deg: float = 60.0
    hand_eye_rgb: bool = True
    hand_eye_depth: bool = True
    observer_width: int = 640
    observer_height: int = 480
    observer_fov_deg: float = 40.0
    observer_pos: tuple[float, float, float] = (3.5, 0.5, 2.5)
    observer_lookat: tuple[float, float, float] = (0.0, 0.0, 0.5)
    mock_assets: tuple[str, ...] = ()
    scene_manifest: str = ""
    scene_revision: str = ""
    target_enable: bool = False
    target_xyz: tuple[float, float, float] = (0.8, 0.0, 0.2)
    target_radius: float = 0.025
    target_color_rgba: tuple[float, float, float, float] = (0.85, 0.15, 0.15, 1.0)
    target_gravity: bool = False
    target_shape: str = "sphere"
    target_height: float = 1.1
    robot_joint_names: tuple[str, ...] = ()
    # The hand-eye camera only needs the arm visual tree.  When a GO2+arm
    # runtime is active, using the combined URDF for both cameras makes a
    # cold visual scene unnecessarily large and couples hand-eye startup to
    # the observer's full robot scene.
    hand_eye_urdf_path: str = ""
    hand_eye_robot_pos: Optional[tuple[float, float, float]] = None
    hand_eye_robot_euler_deg: Optional[tuple[float, float, float]] = None
    hand_eye_robot_joint_names: tuple[str, ...] = ()
    robot_colors: tuple[tuple[str, tuple[float, float, float, float]], ...] = ()

    def __post_init__(self) -> None:
        if not str(self.urdf_path).strip():
            raise ValueError("camera render worker requires a URDF path")
        if int(self.hand_eye_width) <= 0 or int(self.hand_eye_height) <= 0:
            raise ValueError("hand-eye render dimensions must be positive")
        if int(self.observer_width) <= 0 or int(self.observer_height) <= 0:
            raise ValueError("observer render dimensions must be positive")


@dataclass(frozen=True)
class CameraStateSnapshot:
    """Small, serializable state sample applied by the render process."""

    epoch: int
    sim_step: int
    sim_time_s: float
    arm_q: Optional[tuple[float, float, float, float]] = None
    robot_joint_positions: Optional[tuple[float, ...]] = None
    root_pos: Optional[tuple[float, float, float]] = None
    root_quat_wxyz: Optional[tuple[float, float, float, float]] = None
    hand_eye_robot_joint_positions: Optional[tuple[float, ...]] = None
    hand_eye_root_pos: Optional[tuple[float, float, float]] = None
    hand_eye_root_quat_wxyz: Optional[tuple[float, float, float, float]] = None
    mock_asset_id: str = ""
    mock_position: Optional[tuple[float, float, float]] = None
    mock_euler_deg: Optional[tuple[float, float, float]] = None
    target_position: Optional[tuple[float, float, float]] = None
    observer_pos: Optional[tuple[float, float, float]] = None
    observer_lookat: Optional[tuple[float, float, float]] = None
    ik_target_position: Optional[tuple[float, float, float]] = None
    ik_target_direction: Optional[tuple[float, float, float]] = None
    debug_visible: bool = True
    arm_ghost_q: Optional[tuple[float, float, float, float]] = None
    arm_ghost_base: object = None
    capture_time_s: float = 0.
    target_quat_wxyz: Optional[tuple[float, float, float, float]] = None


@dataclass(frozen=True)
class _CameraSceneEdit:
    epoch: int
    manifest: str
    revision: str


@dataclass
class CameraScenePreparation:
    """Parent-owned handle for a single bounded visual scene edit."""
    worker: Any
    edit: _CameraSceneEdit
    started: float
    deadline: float
    finished: bool = False
    build_s: float = 0.

    def wait(self) -> None:
        self.worker.finish_scene_rebuild(self)


class SharedRgbdMailbox:
    """One fixed-size latest-only RGB-D slot shared by two processes."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        color: Any,
        depth: Any,
        lock: Any,
        sequence: Any,
        captured_at: Any,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self._color = color
        self._depth = depth
        self._lock = lock
        self._sequence = sequence
        self._captured_at = captured_at

    @classmethod
    def create(
        cls,
        context: mp.context.BaseContext,
        *,
        width: int,
        height: int,
        with_depth: bool = True,
    ) -> "SharedRgbdMailbox":
        width_i = int(width)
        height_i = int(height)
        if width_i <= 0 or height_i <= 0:
            raise ValueError("RGB-D mailbox dimensions must be positive")
        return cls(
            width=width_i,
            height=height_i,
            color=context.RawArray("B", width_i * height_i * 3),
            depth=context.RawArray("H", width_i * height_i) if with_depth else None,
            lock=context.Lock(),
            sequence=context.Value("Q", 0),
            captured_at=context.Value("d", 0.0),
        )

    @property
    def color_shape(self) -> tuple[int, int, int]:
        return self.height, self.width, 3

    @property
    def depth_shape(self) -> tuple[int, int]:
        return self.height, self.width

    def publish(
        self,
        color: np.ndarray,
        depth: Optional[np.ndarray],
        *,
        captured_at: float,
    ) -> int:
        color_arr = np.asarray(color)
        if color_arr.dtype != np.uint8 or color_arr.shape != self.color_shape:
            raise ValueError(
                f"RGB mailbox requires uint8 {self.color_shape}, "
                f"got {color_arr.dtype} {tuple(color_arr.shape)}"
            )
        if self._depth is not None:
            if depth is None:
                raise ValueError("missing depth pixels for RGB-D mailbox")
            depth_arr = np.asarray(depth)
            if depth_arr.dtype != np.uint16 or depth_arr.shape != self.depth_shape:
                raise ValueError(
                    f"depth mailbox requires uint16 {self.depth_shape}, "
                    f"got {depth_arr.dtype} {tuple(depth_arr.shape)}"
                )
        with self._lock:
            color_target = np.frombuffer(self._color, dtype=np.uint8).reshape(self.color_shape)
            np.copyto(color_target, color_arr, casting="no")
            if self._depth is not None:
                depth_target = np.frombuffer(self._depth, dtype=np.uint16).reshape(self.depth_shape)
                np.copyto(depth_target, depth_arr, casting="no")
            self._sequence.value += 1
            self._captured_at.value = float(captured_at)
            return int(self._sequence.value)

    def latest(self, expected_sequence: Optional[int] = None) -> tuple[Optional[np.ndarray], Optional[np.ndarray], int, float]:
        with self._lock:
            sequence = int(self._sequence.value)
            captured_at = float(self._captured_at.value)
            if sequence <= 0 or (expected_sequence is not None and sequence != expected_sequence):
                return None, None, sequence, captured_at
            color = np.frombuffer(self._color, dtype=np.uint8).reshape(self.color_shape).copy()
            depth = (np.frombuffer(self._depth, dtype=np.uint16).reshape(self.depth_shape).copy()
                     if self._depth is not None else np.broadcast_to(np.uint16(0), self.depth_shape))
        return color, depth, sequence, captured_at


def _make_urdf_morph(
    gs: Any,
    urdf_path: str,
    pos: tuple[float, float, float],
    euler_deg: tuple[float, float, float],
    *,
    fixed: bool,
) -> Any:
    common = dict(
        file=str(urdf_path),
        pos=tuple(float(v) for v in pos),
        euler=tuple(float(v) for v in euler_deg),
        fixed=bool(fixed),
        # The camera replica is never stepped and is never a collision
        # authority.  Loading the URDF collision meshes here needlessly
        # duplicates the largest part of the physical scene and, on Genesis
        # versions that still build collision metadata when the rigid solver
        # is disabled, makes the first camera frame take tens of seconds.
        collision=False,
        prioritize_urdf_material=True,
        merge_fixed_links=True,
        default_armature=0.0,
    )
    return gs.morphs.URDF(**common)


def _genesis_init_kwargs(gs: Any, *, use_gpu: bool) -> dict[str, Any]:
    """CPU replica FK avoids a second CUDA compute context per camera.

    Rendering still uses the explicitly requested OpenGL device, checked
    separately by check_camera_renderer. No physics runs in this process.
    """
    return {"backend": gs.cpu, "logging_level": "warning"}


def movable_urdf_joint_names(urdf_path: str) -> tuple[str, ...]:
    """Return the stable one-DOF joint order shared by both Genesis scenes."""

    root = ET.parse(str(urdf_path)).getroot()
    names = tuple(
        str(joint.attrib.get("name", "")).strip()
        for joint in root.findall(".//joint")
        if str(joint.attrib.get("type", "fixed")).strip().lower() != "fixed"
    )
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("camera render URDF must contain unique named movable joints")
    return names


def resolve_single_dof_indices(
    entity: Any, joint_names: tuple[str, ...]
) -> tuple[int, ...]:
    """Resolve named URDF joints without assuming equal floating-base layouts."""

    indices: list[int] = []
    for name in joint_names:
        joint = entity.get_joint(name)
        raw = np.asarray(joint.dofs_idx_local, dtype=int).reshape(-1)
        if raw.size != 1:
            raise RuntimeError(
                f"camera render joint '{name}' has {raw.size} DOFs; exactly one is required"
            )
        indices.append(int(raw[0]))
    return tuple(indices)


@dataclass
class _FixedReplicaPose:
    """Borrow a fixed visual root only for the lifetime of one CPU replica."""

    entity: Any
    state: Any
    position: np.ndarray
    quaternion: np.ndarray

    @classmethod
    def bind(cls, gs, entity, indices):
        # The two root writes below mirror Genesis' zero-copy fixed-link setters.
        # A full qpos write then resets velocities, runs FK and clears contacts once.
        if not indices or not gs.use_zerocopy or gs.device.type != "cpu":
            return None
        solver = entity._solver
        root = entity.base_link_idx
        if (solver.n_envs or solver._subscribers or solver._use_hibernation
                or solver._enable_collision or not solver._disable_constraint
                or entity._is_attached or not entity.base_link.is_fixed
                or not solver._links_offset_pos_is_identity[root]
                or not solver._links_offset_quat_is_identity[root]
                or indices != tuple(range(entity.n_dofs)) or entity.n_qs != len(indices)):
            return None
        # Count alone cannot establish that every DOF is a scalar q coordinate.
        scalar = [j for j in entity.joints if j.n_dofs]
        if len(scalar) != len(indices) or any(
            j.n_qs != 1 or j.n_dofs != 1 or tuple(j.qs_idx_local) != (i,)
            or tuple(j.dofs_idx_local) != (i,) for i, j in enumerate(scalar)
        ):
            return None
        from genesis.utils.misc import qd_to_torch

        state = solver.dyn_state
        pos = qd_to_torch(state.links.pos, transpose=True, copy=False)[0, root].numpy()
        quat = qd_to_torch(state.links.quat, transpose=True, copy=False)[0, root].numpy()
        return cls(entity, state, pos, quat)

    def apply(self, entity, pos, quat, q):
        if (entity is not self.entity or entity._solver.dyn_state is not self.state
                or entity._solver._subscribers):
            return False
        self.position[:] = pos
        self.quaternion[:] = quat
        entity.set_qpos(q, zero_velocity=True)
        return True


@dataclass
class _CameraSnapshotCache:
    """Last successfully applied values in one never-stepped visual scene."""

    epoch: Optional[int] = None
    values: dict[tuple[str, ...], tuple[float, ...]] = field(default_factory=dict)
    fixed_pose: Optional[_FixedReplicaPose] = None


def _apply_snapshot(
    entity: Any,
    robot_dof_indices: tuple[int, ...],
    mock_entities: Mapping[str, Any],
    target_entity: Any,
    observer: Any,
    snapshot: CameraStateSnapshot,
    *,
    joint_positions: Optional[tuple[float, ...]] = None,
    cache: Optional[_CameraSnapshotCache] = None,
) -> bool:
    """Apply one latest state and report whether the observer pose changed.

    Only this visual replica may skip exact repeated writes: its scene never
    steps physics. Root changes are deferred until the final joint write so
    a full robot snapshot performs forward kinematics once. Partial root-only
    snapshots keep the ordinary setters and their immediate FK refresh.
    """

    observer_pose_changed = False
    previous = (
        cache.values if cache is not None and cache.epoch == snapshot.epoch else {}
    )
    applied = dict(previous)

    def changed(key: tuple[str, ...], values: Any) -> bool:
        value = tuple(float(v) for v in values)
        applied[key] = value
        return key not in previous or previous[key] != value

    positions = (
        snapshot.robot_joint_positions
        if joint_positions is None
        else joint_positions
    )
    q = None
    joints_changed = False
    if positions is not None:
        q = np.asarray(positions, dtype=float).reshape(-1)
        if q.size != len(robot_dof_indices):
            raise RuntimeError(
                "camera render joint snapshot size mismatch: "
                f"{q.size} values for {len(robot_dof_indices)} joints"
            )
        joints_changed = changed(("joints",), q)
    pos = None if snapshot.root_pos is None else np.asarray(snapshot.root_pos, dtype=float).reshape(3)
    quat = (None if snapshot.root_quat_wxyz is None
            else np.asarray(snapshot.root_quat_wxyz, dtype=float).reshape(4))
    move = pos is not None and changed(("root_pos",), pos)
    rotate = quat is not None and changed(("root_quat",), quat)
    write_joints = q is not None and (joints_changed or move or rotate)
    packed = (write_joints and pos is not None and quat is not None
              and cache is not None and cache.fixed_pose is not None
              and cache.fixed_pose.apply(entity, pos, quat, q))
    if not packed:
        deferred = dict(zero_velocity=False, skip_forward=True) if q is not None else {}
        if move:
            entity.set_pos(pos, **deferred)
        if rotate:
            entity.set_quat(quat, **deferred)
        if write_joints:
            entity.set_dofs_position(q, dofs_idx_local=list(robot_dof_indices))

    active = str(snapshot.mock_asset_id).strip()
    position = snapshot.mock_position
    euler = snapshot.mock_euler_deg
    for name, mock in mock_entities.items():
        mock_pos = (
            position
            if name == active and position is not None
            else (0.0, 0.0, -100.0)
        )
        if changed(("mock_pos", name), mock_pos):
            mock.set_pos(mock_pos)
        if name == active and euler is not None and changed(("mock_euler", name), euler):
            from scipy.spatial.transform import Rotation as Rot

            quat_xyzw = Rot.from_euler("xyz", euler, degrees=True).as_quat()
            mock.set_quat(
                np.asarray(
                    [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
                    dtype=float,
                )
            )

    if target_entity is not None and snapshot.target_position is not None:
        target_pos = np.asarray(snapshot.target_position, dtype=float).reshape(3)
        move_target = changed(("target_pos",), target_pos)
        target_quat = snapshot.target_quat_wxyz
        rotate_target = target_quat is not None and changed(("target_quat",), target_quat)
        if move_target:
            target_entity.set_pos(target_pos)
        if rotate_target:
            # Genesis returns the target's world orientation. The mounted
            # hand-eye root transform applies only to the robot replica.
            target_entity.set_quat(np.asarray(target_quat, dtype=float).reshape(4))
        if move_target or rotate_target:
            zero_velocity = getattr(target_entity, "zero_all_dofs_velocity", None)
            if callable(zero_velocity):
                zero_velocity()

    if observer is not None and (
        snapshot.observer_pos is not None or snapshot.observer_lookat is not None
    ):
        previous_pos = tuple(float(v) for v in observer.pos)
        previous_lookat = tuple(float(v) for v in observer.lookat)
        pos = snapshot.observer_pos or tuple(float(v) for v in observer.pos)
        lookat = snapshot.observer_lookat or tuple(float(v) for v in observer.lookat)
        next_pos = tuple(float(v) for v in pos)
        next_lookat = tuple(float(v) for v in lookat)
        if changed(("observer",), next_pos + next_lookat):
            observer.pos = next_pos
            observer.lookat = next_lookat
            observer_pose_changed = (
                observer.pos != previous_pos or observer.lookat != previous_lookat
            )
            observer._set_camera_pose()
    if cache is not None:
        # A failed setter must not make a later retry skip a partial update.
        cache.epoch = snapshot.epoch
        cache.values = applied
    return observer_pose_changed


def _add_base_entity(scene, descriptions, key, factory):
    if key in descriptions:
        # Genesis 1.4.5 InteractiveScene uses the same resolved-description
        # path. Only fixed deployment assets enter this bounded dictionary.
        return scene._sim._add_entity(desc=descriptions[key])
    entity = factory()
    descriptions[key] = entity.desc
    return entity


def _build_camera_scene(
    gs, spec, streams, base_descriptions, *, wait_for_physics: Callable[[], bool] | None = None,
    private_worker: bool = False,
):
    """Construct a visual scene in an already initialized render process."""
    from elesim_sim.vision.sim_camera.mount import Node9EyeInHandCamera, ObserverCamera

    scene = None
    try:
        gravity = tuple(float(v) for v in spec.gravity)
        try:
            sim_options = gs.options.SimOptions(
                dt=float(spec.dt),
                gravity=gravity,
                substeps=int(spec.substeps),
            )
        except TypeError:
            sim_options = gs.options.SimOptions(dt=float(spec.dt), gravity=gravity)
        # This process is a visual replica, never a physics authority.  Turn
        # off collision/joint-limit construction so its startup does not
        # duplicate the expensive solver broad phase of the main scene.
        try:
            rigid_options = gs.options.RigidOptions(
                enable_collision=False,
                enable_self_collision=False,
                enable_joint_limit=False,
                disable_constraint=True,
            )
        except TypeError:
            rigid_options = None
        scene_kwargs = {
            "sim_options": sim_options,
            "viewer_options": gs.options.ViewerOptions(
                camera_pos=tuple(float(v) for v in spec.observer_pos),
                camera_lookat=tuple(float(v) for v in spec.observer_lookat),
                camera_fov=float(spec.observer_fov_deg),
                refresh_rate=1,
            ),
            "show_viewer": False,
        }
        if rigid_options is not None:
            scene_kwargs["rigid_options"] = rigid_options
        scene = gs.Scene(**scene_kwargs)
        from elesim_sim.simulation.scene_artifact import (
            add_scene_artifact, scene_floor_recipe, verify_scene_revision,
        )
        default_floor, scene_revision = scene_floor_recipe(
            spec.floor, spec.scene_manifest, replica_revision=spec.scene_revision or "")
        if default_floor:
            _add_base_entity(scene, base_descriptions, 'floor',
                lambda: scene.add_entity(gs.morphs.Plane()))
        target_entity = None
        if bool(spec.target_enable):
            shape = str(spec.target_shape).strip().lower()
            if shape not in {'sphere','cylinder','jar'}:
                print(f"[sim-camera-worker] unknown target shape {shape!r}; using a sphere",flush=True)
                shape = 'sphere'
            from elesim_sim.simulation.target_geometry import target_morph
            target = target_morph(gs, shape, radius=float(spec.target_radius),
                height=float(spec.target_height), pos=tuple(float(v) for v in spec.target_xyz),
                fixed=not bool(spec.target_gravity), collision=False)
            target_entity = _add_base_entity(scene, base_descriptions, 'target', lambda: scene.add_entity(
                target,
                surface=gs.surfaces.Rough(color=tuple(float(v) for v in spec.target_color_rgba)),
            ))
        t_model = time.perf_counter()
        entity = _add_base_entity(scene, base_descriptions, 'robot', lambda: scene.add_entity(
            _make_urdf_morph(
                gs,
                spec.urdf_path,
                spec.robot_pos,
                spec.robot_euler_deg,
                # Root pose is supplied by every snapshot, so a fixed visual
                # replica avoids allocating a dynamic base while retaining
                # the URDF joint DOFs used to pose the arm.
                fixed=True,
            )
        ))
        apply_robot_colors(entity, dict(spec.robot_colors))
        if "FL_calf_joint" in spec.robot_joint_names:
            from elesim_sim.robot.go2.initial_pose import validate_initial_stand_pose

            validate_initial_stand_pose(entity)
        print(f"[sim-camera-worker] {streams} robot loaded in {time.perf_counter() - t_model:.2f}s", flush=True)

        mock_entities: dict[str, Any] = {}
        for asset in spec.mock_assets:
            path = str(asset)
            asset_id = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].removesuffix(".obj")
            mock_entities[asset_id] = _add_base_entity(scene, base_descriptions, 'mock:' + asset_id, lambda: scene.add_entity(
                gs.morphs.Mesh(
                    file=path,
                    pos=(0.0, 0.0, -100.0),
                    fixed=True,
                    collision=False,
                ), **(dict(surface=gs.surfaces.Default(color=(.85,.04,.04,1.))) if cylinder_radius(asset_id) is not None else {})
            ))

        if spec.scene_manifest:
            imported_scene, _ = add_scene_artifact(scene, gs, spec.scene_manifest,
                collision=False, expected_revision=scene_revision)

        eye = None
        if "hand_eye_preview" in streams and str(spec.hand_eye_config).strip():
            eye = Node9EyeInHandCamera.create(
                scene,
                res=(int(spec.hand_eye_width), int(spec.hand_eye_height)),
                fov_deg=float(spec.hand_eye_fov_deg),
            )
        observer = None
        if "observer" in streams:
            observer = ObserverCamera.create(
                scene,
                res=(int(spec.observer_width), int(spec.observer_height)),
                fov_deg=float(spec.observer_fov_deg),
                pos=tuple(float(v) for v in spec.observer_pos),
                lookat=tuple(float(v) for v in spec.observer_lookat),
            )
        # Static GPU replicas can load their models during physics startup.
        # Keep Genesis compilation behind the physical scene's build barrier.
        if wait_for_physics is not None and not wait_for_physics():
            scene.destroy()
            return None
        t_build = time.perf_counter()
        scene.build()
        verified_revision = ""
        if spec.scene_manifest:
            verified_revision = verify_scene_revision(spec.scene_manifest, imported_scene.revision).revision
        from elesim_sim.vision.render_device import check_camera_renderer

        rasterizer = scene.visualizer.rasterizer
        device = check_camera_renderer(
            rasterizer._renderer,
            use_gpu=bool(spec.use_gpu),
            label=",".join(streams),
            color_targets=getattr(rasterizer, "_camera_targets", {}).values(),
        )
        if (private_worker and spec.use_gpu and os.environ.get("GALLIUM_DRIVER") == "d3d12"
                and os.environ.get("PYOPENGL_PLATFORM") == "glx" and device.startswith("D3D12 (")):
            rasterizer.keep_camera_context = True
        print(f"[sim-camera-worker] {streams} scene built in {time.perf_counter() - t_build:.2f}s", flush=True)
        robot_dof_indices = resolve_single_dof_indices(entity, spec.robot_joint_names)
        if eye is not None:
            eye.bind(entity, hand_eye_path=str(spec.hand_eye_config))
        return scene, entity, mock_entities, target_entity, eye, observer, robot_dof_indices, verified_revision
    except Exception:
        if scene is not None:
            scene.destroy()
        raise


def warm_render_cache(gs, spec: CameraRenderSpec, *, observer: bool, hand_eye: bool) -> None:
    """Compile the shared renderer once, without a mailbox or a runtime session."""
    streams = tuple(name for name, enabled in (
        ("observer", observer), ("hand_eye_preview", hand_eye)
    ) if enabled)
    if not streams:
        return
    gs.init(**_genesis_init_kwargs(gs, use_gpu=spec.use_gpu))
    from .convert import prepare_raster_converters
    prepare_raster_converters(depth=hand_eye and spec.hand_eye_depth)
    scene, _, _, _, eye, view, _, _ = _build_camera_scene(gs, spec, streams, {})
    try:
        if view is not None:
            view.capture(prefer_gpu=spec.gpu_convert, force_render=True)
        if eye is not None:
            eye.capture(rgb_enabled=spec.hand_eye_rgb, depth_enabled=spec.hand_eye_depth,
                        prefer_gpu=spec.gpu_convert, force_render=True)
    finally:
        scene.destroy()


def _camera_render_process_main(
    spec: CameraRenderSpec,
    streams: tuple[str, ...],
    mailboxes: Mapping[str, SharedRgbdMailbox],
    commands: Queue,
    results: Queue,
    frame_results: Mapping[str, Queue],
    ready: Any,
    stop: Any,
    build_allowed: Any = None,
) -> None:
    """Initialize each worker's own Genesis runtime and graphics context."""

    startup_complete = False
    snapshot_cache = _CameraSnapshotCache()
    gs = None
    try:
        preload = sys.modules.get(__package__ + "._camera_preload")
        if preload is not None:
            preload.prepare_child()
        import genesis as gs

        if stop.is_set():
            return
        t_startup = time.perf_counter()
        gs.init(**_genesis_init_kwargs(gs, use_gpu=bool(spec.use_gpu)))
        from .convert import prepare_raster_converters
        prepare_raster_converters(depth="hand_eye_preview" in streams and spec.hand_eye_depth)
        print(f"[sim-camera-worker] {streams} Genesis initialized in {time.perf_counter() - t_startup:.2f}s", flush=True)

        def wait_for_physics() -> bool:
            while not build_allowed.wait(0.1):
                if stop.is_set():
                    return False
            return not stop.is_set()

        base_descriptions = {}
        replica = _build_camera_scene(
            gs, spec, streams, base_descriptions,
            wait_for_physics=wait_for_physics if build_allowed is not None else None,
            private_worker=True,
        )
        if replica is None:
            return
        scene, entity, mock_entities, target_entity, eye, observer, robot_dof_indices, _ = replica
        snapshot_cache.fixed_pose = _FixedReplicaPose.bind(gs, entity, robot_dof_indices)
        results.put_nowait({"type": "ready", "ok": True})
        ready.set()
        startup_complete = True

        from elesim_sim.simulation.ik_marker import IkTargetMarker
        ik_marker = IkTargetMarker()
        from elesim_sim.simulation.arm_ghost import ArmGhost
        arm_ghost = ArmGhost(spec.hand_eye_urdf_path or spec.urdf_path)
        capture_logged: set[str] = set()
        pending_edit = None

        while not stop.is_set():
            if pending_edit is not None:
                command, pending_edit = pending_edit, None
            else:
                try:
                    command = commands.get(timeout=0.1)
                except queue.Empty:
                    continue
            if command is None:
                break
            if isinstance(command, _CameraSceneEdit):
                ready.clear()
                try:
                    snapshot_cache.fixed_pose = None
                    if scene is not None:
                        scene.destroy()
                    scene = None
                    candidate_spec = replace(spec, scene_manifest=command.manifest,
                        scene_revision=command.revision)
                    replica = _build_camera_scene(
                        gs, candidate_spec, streams, base_descriptions, private_worker=True,
                    )
                    (scene, entity, mock_entities, target_entity, eye, observer,
                     robot_dof_indices, verified_revision) = replica
                    spec = candidate_spec
                    ik_marker = IkTargetMarker()
                    arm_ghost = ArmGhost(spec.hand_eye_urdf_path or spec.urdf_path)
                    snapshot_cache = _CameraSnapshotCache(
                        fixed_pose=_FixedReplicaPose.bind(gs, entity, robot_dof_indices),
                    )
                    capture_logged.clear()
                    ready.set()
                    response = {'type': 'scene_rebuilt', 'epoch': command.epoch,
                                'revision': verified_revision, 'ok': True}
                except Exception as exc:
                    response = {'type':'scene_rebuilt', 'epoch':command.epoch,
                        'ok':False, 'error':str(exc)[:512] or type(exc).__name__}
                results.put(response, timeout=1.)
                continue
            snapshot, requested = command
            if not isinstance(snapshot, CameraStateSnapshot):
                raise RuntimeError("camera render command has an invalid snapshot")
            if not isinstance(requested, (tuple, list)):
                raise RuntimeError("camera render command has invalid stream names")
            # Drain older snapshots.  A render worker never catches up on a
            # stale queue; it always applies the newest state available.
            requested_names = list(str(name) for name in requested)
            while True:
                try:
                    newer = commands.get_nowait()
                except queue.Empty:
                    break
                if newer is None:
                    stop.set()
                    break
                if isinstance(newer, _CameraSceneEdit):
                    pending_edit = newer
                    break
                if not isinstance(newer, tuple) or len(newer) != 2:
                    raise RuntimeError("camera render queue contains an invalid command")
                snapshot, requested = newer
                if not isinstance(snapshot, CameraStateSnapshot) or not isinstance(
                    requested, (tuple, list)
                ):
                    raise RuntimeError("camera render queue contains an invalid command")
                requested_names.extend(str(name) for name in requested)
            if stop.is_set():
                break
            if pending_edit is not None:
                continue
            hand_eye_only = (
                "hand_eye_preview" in streams and "observer" not in streams
            )
            applied_snapshot = snapshot
            joint_positions = snapshot.robot_joint_positions
            if hand_eye_only:
                if snapshot.hand_eye_robot_joint_positions is not None:
                    joint_positions = snapshot.hand_eye_robot_joint_positions
                if snapshot.hand_eye_root_pos is not None:
                    applied_snapshot = replace(
                        applied_snapshot,
                        root_pos=snapshot.hand_eye_root_pos,
                    )
                if snapshot.hand_eye_root_quat_wxyz is not None:
                    applied_snapshot = replace(
                        applied_snapshot,
                        root_quat_wxyz=snapshot.hand_eye_root_quat_wxyz,
                    )
            _apply_snapshot(
                entity,
                robot_dof_indices,
                mock_entities,
                target_entity,
                observer,
                applied_snapshot,
                joint_positions=joint_positions,
                cache=snapshot_cache,
            )
            if observer is not None:
                ik_marker.update(scene, snapshot.ik_target_position, snapshot.ik_target_direction,
                                 visible=snapshot.debug_visible)
                arm_ghost.update(scene, snapshot.arm_ghost_q, snapshot.arm_ghost_base,
                                 visible=snapshot.debug_visible)
            for stream in tuple(dict.fromkeys(requested_names)):
                try:
                    if stream not in capture_logged:
                        capture_logged.add(stream)
                        print(
                            f"[sim-camera-worker] capture start stream={stream}",
                            flush=True,
                        )
                    started = time.perf_counter()
                    if stream == "hand_eye_preview" and eye is not None:
                        frame = eye.capture(
                            ts=snapshot.capture_time_s or None,
                            arm_q=snapshot.arm_q,
                            rgb_enabled=bool(spec.hand_eye_rgb),
                            depth_enabled=bool(spec.hand_eye_depth),
                            prefer_gpu=bool(spec.gpu_convert),
                            force_render=True,
                        )
                    elif stream == "observer" and observer is not None:
                        frame = observer.capture(
                            ts=snapshot.capture_time_s or None,
                            rgb_enabled=True,
                            depth_enabled=False,
                            prefer_gpu=bool(spec.gpu_convert),
                            force_render=True,
                        )
                    else:
                        raise RuntimeError(f"unknown camera stream requested: {stream}")
                    mailbox = mailboxes[stream]
                    render_ms = 1000.0 * max(0.0, time.perf_counter() - started)
                    depth = frame.depth_raw if stream == "hand_eye_preview" and spec.hand_eye_depth else None
                    sequence = mailbox.publish(
                        np.asarray(frame.color_bgr, dtype=np.uint8),
                        None if depth is None else np.asarray(depth, dtype=np.uint16),
                        captured_at=float(frame.ts),
                    )
                    _put_latest_frame_result(
                        frame_results[stream],
                        {
                            "type": "frame",
                            "stream": stream,
                            "sequence": int(sequence),
                            "epoch": int(snapshot.epoch),
                            "step": int(snapshot.sim_step),
                            "sim_time_s": float(snapshot.sim_time_s),
                            "ts": float(frame.ts),
                            "render_ms": render_ms,
                            "depth_scale": float(frame.depth_scale),
                            "intrinsics": (
                                float(frame.intrinsics.fx),
                                float(frame.intrinsics.fy),
                                float(frame.intrinsics.cx),
                                float(frame.intrinsics.cy),
                                int(frame.intrinsics.width),
                                int(frame.intrinsics.height),
                            ),
                            "arm_q": snapshot.arm_q,
                            "camera_world_origin": frame.camera_world_origin,
                            "camera_world_look": frame.camera_world_look,
                            "camera_world_right": frame.camera_world_right,
                        },
                    )
                except Exception as exc:
                    print(
                        f"[sim-camera-worker] capture failed stream={stream}: {exc}",
                        flush=True,
                    )
                    try:
                        results.put_nowait(
                            {
                                "type": "error",
                                "stream": stream,
                                "error": str(exc)[:512] or type(exc).__name__,
                            }
                        )
                    except queue.Full:
                        pass
                    return
    except Exception as exc:
        message = {
            "type": "error" if startup_complete else "ready",
            "ok": False,
            "error": str(exc)[:512] or type(exc).__name__,
        }
        try:
            results.put_nowait(message)
        except queue.Full:
            pass
    finally:
        ready.set()
        snapshot_cache.fixed_pose = None
        # multiprocessing exits with os._exit, so Genesis' atexit callback is
        # not sufficient here. The parent still bounds shutdown with join and
        # terminate if a renderer is stuck.
        if gs is not None:
            gs.destroy()


def _put_latest_frame_result(channel: Queue, message: Mapping[str, Any]) -> bool:
    """Keep one latest metadata notification beside a latest pixel mailbox.

    Pixels and their metadata must advance together.  Dropping the newest
    notification when a shared-memory slot has already advanced leaves the
    receiver with only stale sequence numbers; under sustained rendering that
    can starve publication until rendering pauses.  Each stream has its own
    one-item queue so replacing an old notification cannot starve the other
    camera stream.
    """

    value = dict(message)
    try:
        channel.put_nowait(value)
        return True
    except queue.Full:
        pass
    try:
        channel.get_nowait()
    except queue.Empty:
        # multiprocessing.Queue may report the full semaphore just before its
        # feeder makes the item readable.  A later frame will retry without
        # ever blocking the render process.
        return False
    try:
        channel.put_nowait(value)
        return True
    except queue.Full:
        return False


@dataclass
class _CameraProcessState:
    """IPC state for one independent camera renderer."""

    stream: str
    commands: Queue
    results: Queue
    frame_results: Queue
    ready: Any
    stop: Any
    process: Any


class CameraRenderWorker:
    """Parent-side proxy for independent latest-only camera processes.

    Genesis does not provide a safe way to render two cameras concurrently
    from one scene/context.  Keeping one process per stream prevents a slow
    hand-eye RGB-D pass from starving the observer pass (and vice versa).
    Each process still has its own two-item latest-only command queue.
    """

    @classmethod
    def start_for_scene(cls, spec, streams, on_frame, *, defer_build, wait, timeout_s):
        """Share CPU import pages only between the two WSL camera workers."""
        if _share_camera_imports(spec.use_gpu, len(streams)):
            # Only camera workers use Sim's forkserver. It starts a fresh
            # interpreter, without the parent's CUDA, GL, DDS or JAX state.
            mp.set_forkserver_preload([__package__ + "._camera_preload"])
            worker = cls(spec, streams, on_frame, defer_build=defer_build,
                         context=mp.get_context("forkserver"))
            try:
                worker.start(timeout_s=timeout_s, wait=wait)
                return worker
            except RuntimeError as exc:
                # start() already closed the failed worker. Only retry an IPC
                # startup failure. Never hide a renderer error or a timeout.
                if not isinstance(exc.__cause__, (EOFError, OSError)):
                    raise
                print(f"[sim-camera-worker] forkserver unavailable, using spawn: {exc}", flush=True)
        worker = cls(spec, streams, on_frame, defer_build=defer_build)
        worker.start(timeout_s=timeout_s, wait=wait)
        return worker

    def __init__(
        self,
        spec: CameraRenderSpec,
        streams: Mapping[str, tuple[int, int]],
        on_frame: Callable[[str, SimCameraFrame], None],
        *,
        context: Optional[mp.context.BaseContext] = None,
        defer_build: bool = False,
    ) -> None:
        if not streams:
            raise ValueError("camera render worker requires at least one stream")
        if not callable(on_frame):
            raise TypeError("camera render worker on_frame must be callable")
        self.spec = spec
        self.streams = tuple(str(name) for name in streams)
        self._context = context or mp.get_context("spawn")
        self.mailboxes = {
            name: SharedRgbdMailbox.create(
                self._context,
                width=int(size[0]),
                height=int(size[1]),
                with_depth=name != "observer" and spec.hand_eye_depth,
            )
            for name, size in streams.items()
        }
        self._build_allowed = self._context.Event() if defer_build else None
        self._processes: dict[str, _CameraProcessState] = {}
        for name in self.streams:
            stream_spec = self._spec_for_stream(name)
            commands = self._context.Queue(maxsize=2)
            results = self._context.Queue(maxsize=32)
            frame_results = self._context.Queue(maxsize=1)
            ready = self._context.Event()
            stop = self._context.Event()
            process = self._context.Process(
                target=_camera_render_process_main,
                args=(
                    stream_spec,
                    (name,),
                    {name: self.mailboxes[name]},
                    commands,
                    results,
                    {name: frame_results},
                    ready,
                    stop,
                    self._build_allowed,
                ),
                name=f"elesim-sim-camera-{name}",
                daemon=True,
            )
            self._processes[name] = _CameraProcessState(
                stream=name,
                commands=commands,
                results=results,
                frame_results=frame_results,
                ready=ready,
                stop=stop,
                process=process,
            )
        self._on_frame = on_frame
        self._receiver: Optional[threading.Thread] = None
        self._started = False
        self._closed = False
        self._ready_ok = threading.Event()
        self._ready_streams: set[str] = set()
        self._failure = ""
        self._epoch = 0
        self._submitted = 0
        self._dropped = 0
        self._completed = {name: 0 for name in self.streams}
        self._last_sequence = {name: 0 for name in self.streams}
        self._last_frame_epoch = {name: -1 for name in self.streams}
        self._render_count = {name: 0 for name in self.streams}
        self._render_sum_ms = {name: 0.0 for name in self.streams}
        self._render_max_ms = {name: 0.0 for name in self.streams}
        self._lock = threading.Lock()
        self._submission_lock = threading.Lock()
        self._editing = False
        self._edit_epoch = -1
        self._edit_done = threading.Event()
        self._edit_replies: dict[str, str] = {}
        self._scene_acks: dict[str, tuple[int, str]] = {}
        self._edit_ticket: Optional[CameraScenePreparation] = None
        self._edit_completed_at = 0.

    def _spec_for_stream(self, stream: str) -> CameraRenderSpec:
        """Return the smallest visual scene needed by ``stream``."""

        name = str(stream)
        if name != "hand_eye_preview" or not str(self.spec.hand_eye_urdf_path).strip():
            return self.spec
        path = str(self.spec.hand_eye_urdf_path)
        names = tuple(self.spec.hand_eye_robot_joint_names)
        if not names:
            names = movable_urdf_joint_names(path)
        return replace(
            self.spec,
            urdf_path=path,
            robot_pos=(
                tuple(float(v) for v in self.spec.hand_eye_robot_pos)
                if self.spec.hand_eye_robot_pos is not None
                else self.spec.robot_pos
            ),
            robot_euler_deg=(
                tuple(float(v) for v in self.spec.hand_eye_robot_euler_deg)
                if self.spec.hand_eye_robot_euler_deg is not None
                else self.spec.robot_euler_deg
            ),
            robot_joint_names=names,
            # The hand-eye view is attached to the arm, but it must retain the
            # same visual world as the authoritative scene.  In particular,
            # removing the floor/target here produces a perfectly valid
            # constant clear-colour frame, which looks like a dead camera and
            # makes perception impossible.  The arm-only optimization is
            # still useful because it omits the GO2 body and legs; shared
            # floor, target and mock meshes remain part of the view.
        )

    @property
    def process(self) -> mp.Process:
        # Backwards-compatible representative process.  New callers that
        # need lifecycle detail should use ``processes``/diagnostics; there
        # can now be one process per stream.
        return next(iter(self._processes.values())).process

    @property
    def processes(self) -> Mapping[str, mp.Process]:
        return {name: state.process for name, state in self._processes.items()}

    @property
    def ready(self) -> bool:
        return bool(
            self._ready_ok.is_set()
            and not self._failure
            and not self._editing
            and all(state.process.is_alive() for state in self._processes.values())
        )

    @property
    def failure(self) -> str:
        with self._lock:
            return str(self._failure)

    def _set_failure(self, detail: object) -> None:
        text = str(detail).replace("\n", " ").replace("\r", " ").strip()[:512]
        if not text:
            text = type(detail).__name__
        report = False
        with self._lock:
            if not self._failure:
                self._failure = text
                report = True
        if report:
            print(f"[sim-camera] worker failure: {text}", flush=True)

    def _check_process_health(self) -> None:
        if not self._started or self._closed:
            return
        ready_streams: list[str] = []
        dead_streams: list[str] = []
        all_ready = True
        for name, state in self._processes.items():
            alive = bool(state.process.is_alive())
            if state.ready.is_set() and alive:
                ready_streams.append(name)
            else:
                all_ready = False
            if not alive and not state.stop.is_set():
                dead_streams.append(f"{name} (exitcode={state.process.exitcode})")
        if ready_streams:
            with self._lock:
                self._ready_streams.update(ready_streams)
        if all_ready:
            self._ready_ok.set()
        if dead_streams:
            self._set_failure("camera render worker exited: " + ", ".join(dead_streams))
            self._ready_ok.set()

    def allow_scene_build(self) -> None:
        if self._build_allowed is not None:
            self._build_allowed.set()

    def start(self, *, timeout_s: float = 180.0, wait: bool = True) -> None:
        if self._closed:
            raise RuntimeError("camera render worker is closed")
        if self._started:
            if bool(wait) and not self.ready:
                raise RuntimeError(self.failure or "camera render worker is not ready")
            return
        self._started = True
        try:
            for state in self._processes.values():
                state.process.start()
        except Exception as exc:
            self._set_failure(f"camera render worker failed to start: {exc}")
            self.close()
            raise RuntimeError(self.failure) from exc
        self._receiver = threading.Thread(
            target=self._receive_loop,
            name="sim-camera-render-receiver",
            daemon=True,
        )
        self._receiver.start()
        if not bool(wait):
            return
        if not self.wait_ready(timeout_s=float(timeout_s)):
            self._set_failure("camera render worker startup timed out")
            self.close()
            raise RuntimeError(self.failure)
        if not self.ready:
            failure = self.failure or "camera render worker failed during startup"
            self.close()
            raise RuntimeError(failure)

    def wait_ready(self, *, timeout_s: float = 180.0) -> bool:
        """Wait for scene construction; safe to call outside the physics loop."""

        if not self._started:
            return False
        if not self._ready_ok.wait(max(0.1, float(timeout_s))):
            self._set_failure("camera render worker startup timed out")
            return False
        return bool(self.ready)

    def submit(self, snapshot: CameraStateSnapshot, requested: tuple[str, ...]) -> bool:
        with self._submission_lock:
            return self._submit_snapshot(snapshot, requested)

    def _submit_snapshot(self, snapshot: CameraStateSnapshot, requested: tuple[str, ...]) -> bool:
        if self._closed:
            return False
        names = tuple(name for name in requested if name in self.mailboxes)
        if not names:
            return False
        with self._lock:
            if self._editing or snapshot.epoch < self._epoch:
                return False
            # Install the generation before a fast renderer can send its first frame.
            self._epoch = int(snapshot.epoch)
        accepted = False
        dropped_any = False
        for name in names:
            state = self._processes[name]
            if not self._stream_ready(name):
                continue
            try:
                state.commands.put_nowait((snapshot, (name,)))
                accepted = True
            except queue.Full:
                try:
                    state.commands.get_nowait()
                except queue.Empty:
                    pass
                try:
                    state.commands.put_nowait((snapshot, (name,)))
                    accepted = True
                    dropped_any = True
                except queue.Full:
                    dropped_any = True
        with self._lock:
            if accepted:
                self._submitted += 1
            if dropped_any:
                self._dropped += 1
        return accepted

    def rebuild_scene(self, manifest: str, revision: str, *, epoch: int, timeout_s: float) -> None:
        """Reliably edit both live processes; capture snapshots cannot replace this command."""
        self.begin_scene_rebuild(manifest, revision, epoch=epoch, timeout_s=timeout_s).wait()

    def begin_scene_rebuild(self, manifest: str, revision: str, *, epoch: int, timeout_s: float) -> CameraScenePreparation:
        """Enqueue reliable edits so physics can rebuild while visual workers prepare."""
        if self._closed or not self._started or self.failure:
            raise RuntimeError(self.failure or 'camera render worker is unavailable')
        started = time.monotonic()
        ticket = CameraScenePreparation(self, _CameraSceneEdit(int(epoch), str(manifest), str(revision)),
            started, started + max(.1, float(timeout_s)))
        with self._submission_lock:
            with self._lock:
                if self._editing:
                    raise RuntimeError('camera scene edit is already in progress')
                if int(epoch) <= self._epoch:
                    raise ValueError('camera scene edit must advance the render epoch')
                self._editing = True
                self._epoch = self._edit_epoch = int(epoch)
                self._edit_replies.clear()
                self._scene_acks.clear()
                self._edit_done.clear()
                self._edit_ticket = ticket
                self._edit_completed_at = 0.
        try:
            for state in self._processes.values():
                state.ready.clear()
                # The producer is gated above. FIFO preserves any in-flight
                # snapshot ahead of this reliable control operation.
                state.commands.put(ticket.edit, timeout=max(.01, ticket.deadline-time.monotonic()))
        except Exception as error:
            self._set_failure('camera scene rebuild command failed: ' + str(error))
            with self._lock:
                self._editing = False
                ticket.finished = True
            raise RuntimeError(self.failure) from error
        return ticket

    def finish_scene_rebuild(self, ticket: CameraScenePreparation) -> None:
        with self._lock:
            if ticket is not self._edit_ticket or ticket.finished:
                raise ValueError('camera scene preparation is no longer pending')
        try:
            while not self._edit_done.wait(.02):
                if self.failure:
                    raise RuntimeError(self.failure)
                if time.monotonic() >= ticket.deadline:
                    self._set_failure('camera scene rebuild timed out')
                    raise TimeoutError(self.failure)
            with self._lock:
                errors = [f'{name}: {error}' for name, error in self._edit_replies.items() if error]
                if self._epoch != ticket.edit.epoch:
                    errors.append('camera render epoch changed during scene rebuild')
                ticket.build_s = max(0., self._edit_completed_at - ticket.started)
                late = self._edit_completed_at > ticket.deadline
            if late:
                self._set_failure('camera scene rebuild completed after its deadline')
                raise TimeoutError(self.failure)
            if errors:
                raise RuntimeError('camera scene rebuild failed: ' + '; '.join(errors))
            self.spec = replace(self.spec, scene_manifest=ticket.edit.manifest, scene_revision=ticket.edit.revision)
        finally:
            with self._lock:
                ticket.finished = True
                self._editing = False

    def _stream_ready(self, stream: str) -> bool:
        state = self._processes.get(str(stream))
        return bool(
            state is not None
            and state.ready.is_set()
            and state.process.is_alive()
            and not state.stop.is_set()
        )

    def bump_epoch(self) -> int:
        with self._lock:
            self._epoch += 1
            return self._epoch

    def wait_for_frame(self, stream: str, *, timeout_s: float = 2.0) -> bool:
        name = str(stream)
        deadline = time.monotonic() + max(0.01, float(timeout_s))
        while time.monotonic() < deadline:
            with self._lock:
                if self._failure:
                    return False
                if self._last_frame_epoch.get(name) == self._epoch:
                    return True
            if not self._stream_ready(name):
                return False
            time.sleep(0.005)
        with self._lock:
            return self._last_frame_epoch.get(name) == self._epoch and not self._failure

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ready": self.ready,
                # Keep the historical aggregate boolean for callers that use
                # this diagnostics field as a health check.  Per-stream
                # lifecycle is exposed separately now that each camera has
                # its own process.
                "alive": bool(
                    self._started
                    and all(state.process.is_alive() for state in self._processes.values())
                ),
                "alive_streams": {
                    name: bool(state.process.is_alive()) if self._started else False
                    for name, state in self._processes.items()
                },
                "ready_streams": tuple(sorted(self._ready_streams)),
                "failure": self._failure,
                "submitted": int(self._submitted),
                "dropped": int(self._dropped),
                "completed": dict(self._completed),
                "last_sequence": dict(self._last_sequence),
                "last_frame_epoch": dict(self._last_frame_epoch),
                "scene_acks": {
                    name: {"epoch": epoch, "revision": revision}
                    for name, (epoch, revision) in self._scene_acks.items()
                },
                "render_avg_ms": {
                    name: (
                        float(self._render_sum_ms[name]) / max(1, int(self._render_count[name]))
                    )
                    for name in self.streams
                },
                "render_max_ms": dict(self._render_max_ms),
                "epoch": int(self._epoch),
            }

    def close(self, *, timeout_s: float = 3.0) -> None:
        if self._closed:
            return
        self._closed = True
        for state in self._processes.values():
            state.stop.set()
            try:
                state.commands.put_nowait(None)
            except Exception:
                pass
        for state in self._processes.values():
            if self._started and state.process.is_alive():
                state.process.join(max(0.1, float(timeout_s)))
            if state.process.is_alive():
                state.process.terminate()
                state.process.join(1.0)
        if self._receiver is not None:
            self._receiver.join(1.0)
        channels = []
        for state in self._processes.values():
            channels.extend((state.commands, state.results, state.frame_results))
        for channel in channels:
            try:
                channel.close()
                channel.join_thread()
            except Exception:
                pass
        self._started = False

    def _receive_loop(self) -> None:
        import select

        # Wait on the pipes, but consume through Queue so the bounded
        # queues retain their locking and semaphore accounting. Other
        # multiprocessing implementations may not expose a pipe reader.
        poller = None
        exits = set()
        if hasattr(select, "poll"):
            try:
                candidate = select.poll()
                for state in self._processes.values():
                    for channel in (state.results, state.frame_results):
                        candidate.register(channel._reader.fileno(), select.POLLIN)
                    exits.add(state.process.sentinel)
                for fd in exits:
                    candidate.register(fd, select.POLLIN)
                poller = candidate
            except (AttributeError, OSError, ValueError, TypeError):
                pass
        while not self._closed:
            if poller is not None:
                # Keep startup checks frequent until every renderer is
                # ready. Child exit wakes poll independently of frames.
                events = poller.poll(50 if self._ready_ok.is_set() else 5)
                if self._closed:
                    break
                if not events:
                    self._check_process_health()
                    continue
                if any(fd in exits or flags & ~select.POLLIN for fd, flags in events):
                    # An exit sentinel stays readable. Continue draining
                    # queued errors and surviving streams without spinning.
                    poller = None
            messages: list[tuple[str, Any]] = []
            for stream, state in self._processes.items():
                try:
                    messages.append((stream, state.results.get_nowait()))
                except queue.Empty:
                    pass
                try:
                    messages.append((stream, state.frame_results.get_nowait()))
                except queue.Empty:
                    pass
            for stream, message in messages:
                self._receive_message(message, stream_hint=stream)
            self._check_process_health()
            if not messages and poller is None:
                time.sleep(0.005)

    def _receive_message(self, message: Any, *, stream_hint: str = "") -> None:
        if not isinstance(message, dict):
            self._set_failure("camera render worker sent an invalid message")
            return
        kind = str(message.get("type", ""))
        if kind == 'scene_rebuilt':
            with self._lock:
                epoch = message.get('epoch')
                if not self._editing or type(epoch) is not int or epoch != self._edit_epoch:
                    return
                if (self._edit_ticket is None or stream_hint not in self._processes
                        or stream_hint in self._edit_replies):
                    return
                revision = message.get('revision')
                edit = self._edit_ticket.edit
                if message.get('ok') is not True:
                    error = str(message.get('error') or 'scene rebuild failed')[:512]
                elif (not isinstance(revision, str) or revision != edit.revision
                      or len(revision) != (64 if edit.manifest else 0)):
                    error = 'scene revision mismatch'
                else:
                    self._scene_acks[stream_hint] = (epoch, revision)
                    error = ''
                self._edit_replies[stream_hint] = error
                if set(self._edit_replies) == set(self.streams):
                    self._edit_completed_at = time.monotonic()
                    self._edit_done.set()
            return
        if kind == "ready":
            if not bool(message.get("ok", False)):
                self._set_failure(
                    message.get("error") or "camera render worker startup failed"
                )
                self._ready_ok.set()
                return
            if stream_hint:
                with self._lock:
                    self._ready_streams.add(str(stream_hint))
                    all_ready = self._ready_streams == set(self.streams)
                if all_ready:
                    self._ready_ok.set()
            else:
                self._ready_ok.set()
            return
        if kind == "error":
            stream = str(message.get("stream") or stream_hint).strip()
            prefix = f"{stream}: " if stream else ""
            self._set_failure(
                prefix + str(message.get("error") or "camera render failed")
            )
            return
        if kind != "frame":
            self._set_failure(f"camera render worker sent unknown message type: {kind}")
            return
        stream = str(message.get("stream", ""))
        if stream_hint and stream != stream_hint:
            self._set_failure("camera frame came from a different render stream")
            return
        mailbox = self.mailboxes.get(stream)
        if mailbox is None:
            self._set_failure(f"camera render worker sent an unknown stream: {stream}")
            return
        try:
            message_epoch = message["epoch"]
            expected = int(message["sequence"])
        except (KeyError, TypeError, ValueError) as exc:
            self._set_failure(f"invalid camera frame metadata: {exc}")
            return
        with self._lock:
            if self._editing or type(message_epoch) is not int or message_epoch != self._epoch:
                return
        color, depth, sequence, captured_at = mailbox.latest(expected_sequence=expected)
        if color is None or depth is None or sequence != expected:
            # A newer frame overwrote this metadata before the receiver
            # copied it.  The next notification represents the latest slot;
            # dropping this stale one preserves coherence.
            return
        intr = message.get("intrinsics")
        if not isinstance(intr, (tuple, list)) or len(intr) != 6:
            self._set_failure("invalid camera frame intrinsics")
            return
        try:
            frame = SimCameraFrame(
                color_bgr=color,
                depth_raw=depth,
                depth_scale=float(message.get("depth_scale", 0.001)),
                intrinsics=SimCameraIntrinsics(
                    fx=float(intr[0]),
                    fy=float(intr[1]),
                    cx=float(intr[2]),
                    cy=float(intr[3]),
                    width=int(intr[4]),
                    height=int(intr[5]),
                ),
                seq=sequence,
                ts=float(message.get("ts", captured_at)),
                arm_q=message.get("arm_q"),
                camera_world_origin=message.get("camera_world_origin"),
                camera_world_look=message.get("camera_world_look"),
                camera_world_right=message.get("camera_world_right"),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            self._set_failure(f"invalid camera frame metadata: {exc}")
            return
        try:
            render_ms = max(0.0, float(message.get("render_ms", 0.0)))
        except (TypeError, ValueError, OverflowError) as exc:
            self._set_failure(f"invalid camera render timing: {exc}")
            return
        with self._lock:
            if self._editing or message_epoch != self._epoch:
                return
            self._render_count[stream] = int(self._render_count.get(stream, 0)) + 1
            self._render_sum_ms[stream] = (
                float(self._render_sum_ms.get(stream, 0.0)) + render_ms
            )
            self._render_max_ms[stream] = max(
                float(self._render_max_ms.get(stream, 0.0)), render_ms
            )
        try:
            self._on_frame(stream, frame)
        except Exception as exc:
            self._set_failure(f"frame callback: {str(exc)[:480]}")
            return
        with self._lock:
            self._completed[stream] = int(self._completed.get(stream, 0)) + 1
            self._last_sequence[stream] = sequence
            self._last_frame_epoch[stream] = message_epoch


__all__ = [
    "CameraRenderSpec",
    "CameraStateSnapshot",
    "CameraRenderWorker",
    "SharedRgbdMailbox",
    "movable_urdf_joint_names",
    "resolve_single_dof_indices",
]
