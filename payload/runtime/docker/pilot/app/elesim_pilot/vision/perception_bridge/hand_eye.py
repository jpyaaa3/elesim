from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from elesim_pilot.robot.arm.iklib.kinematics import (
    _forward_link_tf,
    base_world_transform_from_context,
)

from .transforms import make_transform_from_pose, make_transform_from_world_pose, transform_point


def _hand_eye_payload(data: dict[str, Any]) -> dict[str, Any]:
    optical = data.get("optical_frame")
    return optical if isinstance(optical, dict) else data


def load_hand_eye_transform(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"hand-eye config not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    payload = _hand_eye_payload(data)
    parent = str(payload.get("parent_frame", "node9"))
    child = str(payload.get("child_frame", "camera_color_optical_frame"))
    translation = payload.get("translation_m", [0.0, 0.0, 0.0])
    quat = payload.get("quaternion_xyzw", [0.0, 0.0, 0.0, 1.0])
    T = make_transform_from_pose(translation, quat)
    meta = {
        "parent_frame": parent,
        "child_frame": child,
        "path": str(p.resolve()),
    }
    return T, meta


def camera_world_transform(
    context: dict[str, Any],
    q4: Sequence[float],
    T_parent_camera: np.ndarray,
    *,
    parent_frame: str,
) -> np.ndarray:
    link_tf = _forward_link_tf(context, q4)
    if parent_frame not in link_tf:
        raise RuntimeError(f"hand-eye parent frame '{parent_frame}' missing from FK result")
    p_parent, R_parent = link_tf[parent_frame]
    T_world_parent = make_transform_from_world_pose(p_parent, R_parent)
    return T_world_parent @ np.asarray(T_parent_camera, dtype=float).reshape(4, 4)


class RepeatedBendCameraFK:
    """Exact end-frame FK for the two five-link, parallel-axis segments."""

    @classmethod
    def from_context(cls, context, parent_frame):
        names = [context['linear_joint_name'], context['roll_joint_name'],
                 *context['bend_joint_names']]
        chain = context['fk_joint_chain'][:12]
        root = context['fk_root_link']
        if (context['n_seg'] != 5 or len(names) != 12 or len(set(names)) != 12
                or [j['name'] for j in chain] != names or chain[-1]['child'] != parent_frame):
            return None
        identity = np.eye(3)
        if any(
            j['parent'] != parent or j['type'] != kind
            or not np.array_equal(j['axis_parent'], axis)
            or not np.array_equal(j.get('child_rot_parent', identity), identity)
            for j, parent, kind, axis in zip(chain, [root, *(j['child'] for j in chain[:-1])],
                                            ['prismatic', *['revolute']*11],
                                            [[1, 0, 0]]*2 + [[0, 1, 0]]*10)
        ):
            return None
        origins = np.array([j['origin_parent'] for j in chain], dtype=float)
        if not np.all(origins[2:, 1:] == 0):
            return None
        # The compiled path matches the generic FK only while these links have
        # unique producers. A later branch may use them but cannot replace one.
        path_links = {root, *(j['child'] for j in chain)}
        if len(path_links) != 13 or any(j['child'] in path_links for j in context['fk_joint_chain'][12:]):
            return None
        root_tf = make_transform_from_world_pose(
            context['part_pose_root'].get(root, np.zeros(3)),
            context['part_rot_root'].get(root, identity),
        )
        return cls(root_tf, origins[0]+origins[1], origins[2:7, 0], origins[7:12, 0])

    def __init__(self, root_transform, offset, segment1, segment2):
        self.root_transform = root_transform
        self.offset = tuple(offset)
        self.segment1 = tuple(segment1)
        self.segment2 = tuple(segment2)

    @staticmethod
    def _translation(z, lengths):
        # Each link translates before its bend. The real and imaginary
        # components are the longitudinal and negated vertical offsets.
        d0, d1, d2, d3, d4 = lengths
        return (((d4*z+d3)*z+d2)*z+d1)*z+d0

    def camera_pose(self, context, q, mount):
        linear, roll, bend1, bend2 = q
        z1 = complex(math.cos(bend1), math.sin(bend1))
        z2 = complex(math.cos(bend2), math.sin(bend2))
        first_rotation = z1**5
        bend_rotation = first_rotation*z2**5
        travel = self._translation(z1, self.segment1)+first_rotation*self._translation(z2, self.segment2)
        c, s = math.cos(roll), math.sin(roll)
        u, v = bend_rotation.real, bend_rotation.imag
        x, y, z = self.offset
        parent_pose = np.array([
            [u, 0., v, x+linear+travel.real],
            [s*v, c, -s*u, y+s*travel.imag],
            [-c*v, s, c*u, z-c*travel.imag],
            [0., 0., 0., 1.],
        ])
        return base_world_transform_from_context(context) @ self.root_transform @ parent_pose @ mount


def camera_point_to_world(
    context: dict[str, Any],
    q4: Sequence[float],
    T_parent_camera: np.ndarray,
    point_camera: np.ndarray | list[float],
    *,
    parent_frame: str,
) -> np.ndarray:
    T_world_camera = camera_world_transform(context, q4, T_parent_camera, parent_frame=parent_frame)
    return transform_point(T_world_camera, point_camera)


def world_point_to_camera(
    context: dict[str, Any],
    q4: Sequence[float],
    T_parent_camera: np.ndarray,
    point_world: np.ndarray | list[float],
    *,
    parent_frame: str,
) -> np.ndarray:
    T_world_camera = camera_world_transform(context, q4, T_parent_camera, parent_frame=parent_frame)
    T_camera_world = np.linalg.inv(np.asarray(T_world_camera, dtype=float).reshape(4, 4))
    return transform_point(T_camera_world, point_world)


def camera_axes_world(
    context: dict[str, Any],
    q4: Sequence[float],
    T_parent_camera: np.ndarray,
    *,
    parent_frame: str,
    axis_len_m: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T_world_camera = camera_world_transform(context, q4, T_parent_camera, parent_frame=parent_frame)
    origin = transform_point(T_world_camera, [0.0, 0.0, 0.0])
    look = transform_point(T_world_camera, [0.0, 0.0, float(axis_len_m)]) - origin
    right = transform_point(T_world_camera, [float(axis_len_m), 0.0, 0.0]) - origin
    return origin, look, right
