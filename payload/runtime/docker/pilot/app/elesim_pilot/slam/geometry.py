"""Rigid transforms T_ab map points in b to a; optical z depth is in metres."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from elesim_pilot.vision.floor_calibration import camera_transform
from elesim_pilot.vision.partial_cloud import ArmCameraModel


def inverse(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -out[:3, :3] @ T[:3, 3]
    return out


def transform(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def body_motion(sensor_delta, old_mount, new_mount):
    """Cancel the measured arm motion at *both* ends of an odometry edge."""
    return old_mount @ camera_transform(sensor_delta) @ inverse(new_mount)


class Wrist:
    def __init__(self, arm_file, hand_eye_file, body_from_plate):
        mount = camera_transform(body_from_plate)
        self.arm = ArmCameraModel(arm_file, hand_eye_file, base_world_transform=mount)
        digest = hashlib.sha256(bytes.fromhex(self.arm.model_digest))
        digest.update(Path(hand_eye_file).read_bytes())
        digest.update(mount.astype('<f8').tobytes())
        self.digest = digest.hexdigest()

    def __call__(self, q):
        return self.arm.camera_pose(q)

    def robot_filter(self):
        from .self_filter import RobotFilter

        return RobotFilter(self)


def unproject(depth_m, K, *, stride=1, near=.12, far=10.):
    y, x = np.nonzero((depth_m[::stride, ::stride] >= near) &
                      (depth_m[::stride, ::stride] <= far))
    y, x = y * stride, x * stride
    z = depth_m[y, x]
    return np.column_stack(((x - K[0, 2]) * z / K[0, 0],
                            (y - K[1, 2]) * z / K[1, 1], z))
