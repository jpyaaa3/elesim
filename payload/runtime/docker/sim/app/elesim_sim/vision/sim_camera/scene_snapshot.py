"""Capture a single physics state for the visual replicas at a camera deadline."""
from __future__ import annotations

from dataclasses import replace

from elesim_sim.simulation.mock_objects import cylinder_radius

import time
from typing import Any, Mapping, Optional

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from elesim_sim.simulation.genesis.utils import to_numpy_1d_copy as _to_numpy_1d

from .async_worker import CameraStateSnapshot, resolve_single_dof_indices
from .pose_dispatch import MeasuredFrame, mounted_pose


class SceneCameraSnapshots:
    """SimScene snapshot methods. Only a captured ticket may leave the physics thread."""

    def _seed_camera_joint_cache(self, entity: Any, names: tuple[str, ...]) -> None:
        """Read a named joint set at most once for the lifetime of a scene."""

        missing = tuple(name for name in names if name not in self._camera_joint_position_cache)
        if not missing:
            return
        try:
            indices = resolve_single_dof_indices(entity, tuple(missing))
            values = self._to_numpy_1d(
                entity.get_dofs_position(dofs_idx_local=list(indices))
            )
            if values.size != len(indices):
                raise RuntimeError(
                    f"{values.size} values for {len(indices)} camera joints"
                )
            self._camera_joint_position_cache.update(
                {name: float(value) for name, value in zip(missing, values)}
            )
        except Exception as exc:
            raise RuntimeError(f"camera joint state unavailable: {exc}") from exc

    def _camera_root_from_entity_once(self, entity: Any) -> None:
        """Seed the visual root pose without repeating device readbacks."""

        if self._camera_root_pos_cache is None:
            pos = self._to_numpy_1d(entity.get_pos())
            if pos.size < 3:
                raise RuntimeError(
                    f"camera root position has {pos.size} values; expected 3"
                )
            self._camera_root_pos_cache = tuple(float(value) for value in pos[:3])
        if self._camera_root_quat_cache is None:
            quat = self._to_numpy_1d(entity.get_quat())
            if quat.size < 4:
                raise RuntimeError(
                    f"camera root quaternion has {quat.size} values; expected 4"
                )
            self._camera_root_quat_cache = tuple(float(value) for value in quat[:4])

    @staticmethod
    def _camera_vectors(*raw):
        # Exactly one host fence for a measured CUDA pose. Keep support for
        # CPU arrays and mixed backends without casting their individual dtypes.
        if all(getattr(v, "is_cuda", False) and v.device == raw[0].device
               and v.dtype == raw[0].dtype for v in raw):
            import torch
            packed = torch.cat([v.detach().reshape(-1) for v in raw])
            values = packed.cpu().numpy().astype(float, copy=False)
            return np.split(values, np.cumsum([v.numel() for v in raw[:-1]]))
        return tuple(_to_numpy_1d(v) for v in raw)

    def _camera_visual_state(
        self,
        *,
        measured: bool = False,
        mock: Optional[dict] = None,
    ) -> tuple[
        Optional[tuple[float, ...]],
        Optional[tuple[float, float, float]],
        Optional[tuple[float, float, float, float]],
        Optional[tuple[float, ...]],
        Optional[tuple[float, float, float]],
        Optional[tuple[float, float, float, float]],
    ]:
        """Collect render state; RGB-D deadlines require measured geometry."""

        entity = self.go2_entity if self.go2_entity is not None else getattr(self.mover, "entity", None)
        measured = measured or getattr(self.mover, "control_mode", None) == "position"
        if entity is not None and not measured:
            self._seed_camera_joint_cache(entity, self.camera_joint_names)
            self._seed_camera_joint_cache(entity, self.camera_hand_eye_joint_names)
            self._camera_root_from_entity_once(entity)

        mover_map_getter = getattr(self.mover, "camera_joint_position_map", None)
        if not measured and callable(mover_map_getter):
            try:
                self._camera_joint_position_cache.update(
                    {
                        str(name): float(value)
                        for name, value in dict(mover_map_getter()).items()
                    }
                )
            except Exception as exc:
                raise RuntimeError(f"camera arm state unavailable: {exc}") from exc

        root_pos = self._camera_root_pos_cache
        root_quat = self._camera_root_quat_cache
        go2_state_getter = getattr(self.go2, "camera_render_state", None)
        if not measured and callable(go2_state_getter):
            try:
                go2_map, go2_pos, go2_quat = go2_state_getter()
                self._camera_joint_position_cache.update(
                    {str(name): float(value) for name, value in dict(go2_map).items()}
                )
                root_pos = tuple(float(value) for value in go2_pos)
                root_quat = tuple(float(value) for value in go2_quat)
                self._camera_root_pos_cache = root_pos
                self._camera_root_quat_cache = root_quat
            except Exception as exc:
                raise RuntimeError(f"camera GO2 state unavailable: {exc}") from exc

        # Capture object and robot at the same render deadline. A combined
        # host transfer keeps the measured object off the control channel.
        target = (self.mock_object_entities.get(mock["asset_id"])
                  if mock and cylinder_radius(mock.get("asset_id")) is not None else None)
        if measured:
            if entity is None:
                raise RuntimeError('measured camera state needs a robot entity')
            arm_names = (tuple(getattr(self.mover, "joint_names", ()))
                         if entity is getattr(self.mover, "entity", None) else ())
            names = tuple(dict.fromkeys(self.camera_joint_names + self.camera_hand_eye_joint_names + arm_names))
            if names:
                if entity is not self._camera_measured_entity or names != self._camera_measured_names:
                    self._camera_dof_indices = tuple(resolve_single_dof_indices(entity, names))
                    self._camera_measured_entity = entity
                    self._camera_measured_names = names
                all_joints = self.mover is not None and getattr(self.mover, "entity", None) is entity and (
                    getattr(self.mover, "_direct_tensor_options", {}).get("device") is not None
                )
            from elesim_sim.simulation.genesis.camera_pose import CameraPoseReader

            binding = CameraPoseReader.binding(entity, target) if names and all_joints else None
            if binding is not None:
                reader = self._camera_pose_reader
                if reader is None or any(a is not b for a, b in zip(binding, reader.binding_key)):
                    reader = self._camera_pose_reader = CameraPoseReader(binding)
                position, quaternion, *measured_joints = reader.read()
            else:
                self._camera_pose_reader = None
                capture = getattr(self.go2, "measured_camera_pose", None)
                pose = capture(entity) if names and target is None and callable(capture) else None
                if pose is not None:
                    position, quaternion, joints = pose
                    measured_joints = [joints]
                    all_joints = True
                else:
                    raw = [entity.get_pos(), entity.get_quat()]
                    if names:
                        raw.append(entity.get_dofs_position() if all_joints else
                                   entity.get_dofs_position(dofs_idx_local=list(self._camera_dof_indices)))
                    if target is not None:
                        raw.extend((target.get_pos(), target.get_quat()))
                    position, quaternion, *measured_joints = self._camera_vectors(*raw)
            if names:
                values = measured_joints[0]
                if all_joints:
                    values = values[list(self._camera_dof_indices)]
                if values.size!=len(names) or not np.isfinite(values).all():
                    raise RuntimeError('invalid measured camera joints')
                self._camera_joint_position_cache.update(zip(names,map(float,values)))
            if position.size!=3 or quaternion.size!=4 or not np.isfinite(np.r_[position,quaternion]).all():
                raise RuntimeError('invalid measured camera root')
            root_pos=tuple(map(float,position));root_quat=tuple(map(float,quaternion))

        if target is not None:
            if measured:
                obj_pos, obj_quat = measured_joints[-2:]
            else:
                obj_pos, obj_quat = self._camera_vectors(target.get_pos(), target.get_quat())
            mock['position'] = obj_pos[:3].tolist()
            mock['euler_deg'] = Rot.from_quat(obj_quat[[1, 2, 3, 0]]).as_euler('xyz', degrees=True).tolist()

        def values_for(names: tuple[str, ...]) -> Optional[tuple[float, ...]]:
            if not names:
                return None
            missing = tuple(
                name for name in names if name not in self._camera_joint_position_cache
            )
            if missing:
                raise RuntimeError(
                    "camera joint state missing: " + ", ".join(missing)
                )
            return tuple(float(self._camera_joint_position_cache[name]) for name in names)

        hand_root_pos, hand_root_quat = mounted_pose(
            root_pos, root_quat, self._camera_hand_eye_mount_pos_body,
            self._camera_hand_eye_mount_rot_body,
        )
        return (
            values_for(self.camera_joint_names),
            root_pos,
            root_quat,
            values_for(self.camera_hand_eye_joint_names),
            hand_root_pos,
            hand_root_quat,
        )

    def _camera_state_snapshot(
        self,
        *,
        arm_q: Optional[tuple[float, float, float, float]],
        sim_time_s: Optional[float],
        mock_snapshot: Optional[Mapping[str, Any]] = None,
        require_measured: bool = False,
    ) -> CameraStateSnapshot:
        """Collect one bounded state sample for the visual replica.

        The sample is taken only at a camera deadline.  It is deliberately
        smaller than a frame and is never used for feedback or control.
        """
        capture_time_s=time.time()
        mock = dict(mock_snapshot or {})
        (
            robot_joint_positions,
            root_pos,
            root_quat,
            hand_eye_robot_joint_positions,
            hand_eye_root_pos,
            hand_eye_root_quat,
        ) = self._camera_visual_state(measured=require_measured or arm_q is not None, mock=mock)
        if self.mover is not None and (require_measured or arm_q is not None):
            if (self._camera_measured_entity is not None and
                    getattr(self.mover, "entity", None) is self._camera_measured_entity and
                    getattr(self.mover, "joint_names", ())):
                q = self.mover.four_dof_q([self._camera_joint_position_cache[name] for name in self.mover.joint_names])
            else:
                q = self.mover.measured_4dof_q()
            arm_q=(q.linear_m,q.roll_rad,q.theta1_rad,q.theta2_rad)
        return self._camera_metadata(
            mock, arm_q, sim_time_s, capture_time_s,
            robot_joint_positions=robot_joint_positions,
            root_pos=root_pos,
            root_quat_wxyz=root_quat,
            hand_eye_robot_joint_positions=hand_eye_robot_joint_positions,
            hand_eye_root_pos=hand_eye_root_pos,
            hand_eye_root_quat_wxyz=hand_eye_root_quat,
        )

    def _camera_metadata(self, mock, arm_q, sim_time_s, capture_time_s, **geometry):
        observer = self.observer_view
        observer_pos = (
            tuple(float(value) for value in observer.pos)
            if observer is not None
            else None
        )
        observer_lookat = (
            tuple(float(value) for value in observer.lookat)
            if observer is not None
            else None
        )
        position = mock.get("position")
        euler = mock.get("euler_deg")
        target = self.sim_target_xyz
        return CameraStateSnapshot(
            epoch=int(self.camera_render_epoch),
            sim_step=int(self.sim_step_count),
            sim_time_s=float(sim_time_s or 0.0),
            arm_q=arm_q,
            **geometry,
            mock_asset_id=str(mock.get("asset_id", "")),
            mock_position=(tuple(float(value) for value in position) if isinstance(position, (list, tuple)) and len(position) == 3 else None),
            mock_euler_deg=(tuple(float(value) for value in euler) if isinstance(euler, (list, tuple)) and len(euler) == 3 else None),
            target_position=(
                tuple(float(value) for value in target)
                if target is not None and len(target) == 3
                else None
            ),
            observer_pos=observer_pos,
            observer_lookat=observer_lookat,
            ik_target_position=self.ik_target_position,
            ik_target_direction=self.ik_target_direction,
            debug_visible=self.ik_debug_visible,
            arm_ghost_q=self.arm_ghost_q, arm_ghost_base=self.arm_ghost_base,
            capture_time_s=capture_time_s,
        )

    def _capture_lidar_pose(self, sim_time_s, *, moving_target):
        """Force a measured ticket even without an arm command or camera."""
        return self._capture_camera_pose(arm_q=None, sim_time_s=sim_time_s,
            mock_snapshot=self._render_mock_snapshot, require_measured=True, moving_target=moving_target)

    def _capture_camera_pose(self, *, arm_q, sim_time_s, mock_snapshot, require_measured=False,
                             moving_target=None):
        item = self._camera_pose_ticket(arm_q=arm_q, sim_time_s=sim_time_s,
            mock_snapshot=mock_snapshot, require_measured=require_measured)
        # Camera-only frames between LiDAR deadlines must not put a falling
        # target back at the last commanded position in the visual replica.
        target = self.sim_target_entity
        if moving_target is None:
            moving_target = target is not None and not target.base_link.is_fixed
        if not moving_target:
            return item
        xyz, wxyz = self._camera_vectors(target.get_pos(), target.get_quat())
        state = item.metadata if isinstance(item, MeasuredFrame) else item
        updated = replace(state, target_position=tuple(map(float, xyz)),
                          target_quat_wxyz=tuple(map(float, wxyz)))
        return replace(item, metadata=updated) if isinstance(item, MeasuredFrame) else updated

    def _camera_pose_ticket(self, *, arm_q, sim_time_s, mock_snapshot, require_measured):
        # The first sample binds the gather and validates the ordered names.
        # Unsupported scenes, rebinds and startup barriers use the inline path.
        reader = self._camera_pose_reader
        mover = self.mover
        if ((arm_q is not None or require_measured) and reader is not None
                and (self._pose_dispatch is not None or require_measured)
                and mover is not None and mover.entity is self._camera_measured_entity
                and self.go2_entity is mover.entity and mover.joint_names):
            mock = dict(mock_snapshot or {})
            target = (self.mock_object_entities.get(mock["asset_id"])
                      if cylinder_radius(mock.get("asset_id")) is not None else None)
            binding = reader.binding(mover.entity, target)
            arm = tuple(mover.joint_names)
            names = tuple(dict.fromkeys(self.camera_joint_names + self.camera_hand_eye_joint_names + arm))
            if (binding is not None and all(a is b for a, b in zip(binding, reader.binding_key))
                    and names == self._camera_measured_names):
                offset = self._camera_hand_eye_mount_pos_body
                return MeasuredFrame(
                    self._camera_metadata(mock, arm_q, sim_time_s, time.time()),
                    reader.enqueue(), self._camera_dof_indices, names,
                    self.camera_joint_names, self.camera_hand_eye_joint_names, arm,
                    mover.arm_projection, tuple(offset) if offset is not None else None,
                    self._camera_hand_eye_mount_rot_body,
                )
        return self._camera_state_snapshot(
            arm_q=arm_q, sim_time_s=sim_time_s, mock_snapshot=mock_snapshot,
            **({"require_measured": True} if require_measured else {}),
        )

    def _finish_camera_pose(self, name, item):
        # One bounded consumer handles both streams in order. It never reads
        # the current scene. A completed ticket belongs only to its own epoch.
        snapshot = item.resolved if isinstance(item, MeasuredFrame) else item
        with self._pose_order:
            if (snapshot.epoch != self.camera_render_epoch
                    or (snapshot.epoch, snapshot.sim_step) <= self._forced_pose.get(name, (-1, -1))):
                return
            if not self.camera_render_worker.submit(snapshot, (name,)):
                raise RuntimeError("render process rejected camera pose")

    def _submit_camera_pose(self, name, item, *, force=False):
        if self._pose_dispatch is None:
            return self.camera_render_worker.submit(item, (name,))
        if not force:
            return self._pose_dispatch.submit(name, item)
        # Explicit single shots (including while paused) require actual
        # acceptance. Never let an older in-flight pose overtake that shot.
        snapshot = item.resolved if isinstance(item, MeasuredFrame) else item
        with self._pose_order:
            if not self.camera_render_worker.submit(snapshot, (name,)):
                return False
            self._forced_pose[name] = snapshot.epoch, snapshot.sim_step
            return True

    def _shared_camera_snapshot(self):
        # Hand-eye is queried first and needs measured geometry. When it is
        # not due, the observer can still use its cheaper visual state.
        snapshot = None

        def capture(**kwargs):
            nonlocal snapshot
            if snapshot is None:
                snapshot = self._capture_camera_pose(**kwargs)
            return snapshot

        return capture
