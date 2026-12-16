"""CPU projection of a captured pose. No live scene, solver or operator reads."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_sim.simulation.arm_projection import ArmProjection
from .async_worker import CameraStateSnapshot


def mounted_pose(pos, quat, offset, rotation):
    if pos is None or quat is None or offset is None or rotation is None:
        return pos, quat
    base = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
    origin = np.asarray(pos, dtype=float) + base.apply(offset)
    xyzw = (base * rotation).as_quat()
    return tuple(map(float, origin)), tuple(map(float, xyzw[[3, 0, 1, 2]]))


@dataclass(frozen=True)
class MeasuredFrame:
    """A forced capture and the consumer may resolve the same ticket."""
    metadata: CameraStateSnapshot
    read: Callable
    indices: tuple[int, ...]
    names: tuple[str, ...]
    robot: tuple[str, ...]
    hand: tuple[str, ...]
    arm: tuple[str, ...]
    projection: ArmProjection
    offset: tuple[float, ...] | None
    rotation: Rotation | None

    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)
    _frame: CameraStateSnapshot | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def resolved(self) -> CameraStateSnapshot:
        # A lock on the descriptor would serialize unrelated DMA waits.
        with self._lock:
            if self._frame is None:
                object.__setattr__(self, "_frame", self._project())
            return self._frame

    def _project(self) -> CameraStateSnapshot:
        position, quaternion, joints, *target = self.read()
        if (position.size != 3 or quaternion.size != 4
                or not np.isfinite(position).all() or not np.isfinite(quaternion).all()):
            raise RuntimeError("invalid measured camera root")
        values = joints[list(self.indices)]
        if values.size != len(self.names) or not np.isfinite(values).all():
            raise RuntimeError("invalid measured camera joints")
        joints_by_name = dict(zip(self.names, map(float, values)))
        pos, quat = tuple(map(float, position)), tuple(map(float, quaternion))
        hand_pos, hand_quat = mounted_pose(pos, quat, self.offset, self.rotation)
        mock = {}
        if target:
            xyz, wxyz = target
            orientation = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_euler("xyz", degrees=True)
            mock.update(mock_position=tuple(map(float, xyz[:3])), mock_euler_deg=tuple(map(float, orientation)))

        def extract(names):
            return tuple(joints_by_name[key] for key in names) or None

        return replace(
            self.metadata, arm_q=self.projection.angles(extract(self.arm)),
            robot_joint_positions=extract(self.robot), root_pos=pos, root_quat_wxyz=quat,
            hand_eye_robot_joint_positions=extract(self.hand),
            hand_eye_root_pos=hand_pos, hand_eye_root_quat_wxyz=hand_quat, **mock,
        )
