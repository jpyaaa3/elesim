"""Independent command admission for the five-node-per-segment ZED Mini assembly."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


# Body, upper head and lower head in base coordinates, metres.
_BOXES = (
    ((0., 0., 0.), (.1881, .04675, .057)),
    ((.285, 0., .01), (.05, .05, .045)),
    ((.293, 0., -.06), (.047, .047, .047)),
)
_MARGIN = .020


def joint_row(q):
    return np.array((q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad), dtype=float)


class ArmClearance:
    def __init__(self, model: Path, spawn, *, assembly: Path):
        meta = json.loads((model / "metadata.json").read_text())
        if hashlib.sha256((assembly / "arm.urdf").read_bytes()).hexdigest() != meta["sources"]["arm.urdf"]:
            raise ValueError("Sim assembly does not match the arm collision model")
        for name in ("arm.urdf", "robot.yml"):
            if hashlib.sha256((model / name).read_bytes()).hexdigest() != meta["artifacts"][name]:
                raise ValueError(f"Sim arm collision model mismatch: {name}")
        if spawn.n_seg not in (None, 5) or not np.isclose(spawn.pitch, .05):
            raise ValueError("unsupported Sim arm clearance geometry")
        self.mount = np.asarray(spawn.go2_mount_offset_m, float)
        up = Rotation.from_euler("xyz", spawn.go2_spawn_euler_deg, degrees=True).as_matrix()[2]
        self.floor_plane = (float(spawn.go2_spawn_height), up)
        kin = yaml.safe_load((model / "robot.yml").read_text())["robot_cfg"]["kinematics"]
        spheres = kin["collision_spheres"]
        frames = {f"node{i}": (i, np.eye(4)) for i in range(10)}
        joints = ET.parse(model / "arm.urdf").findall("joint")
        for joint in joints:
            child = joint.find("child").get("link")
            if not child.startswith("gripper"):
                continue
            node, parent = frames[joint.find("parent").get("link")]
            origin = joint.find("origin")
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
            frames[child] = node, parent @ transform
        rows = []
        for name, (node, transform) in frames.items():
            # A sphere at mid-stroke, enlarged to cover both claw extremes.
            travel = {"gripper_claw_left": -.01, "gripper_claw_right": .01}.get(name, 0.)
            for item in spheres[name]:
                center = np.array(item["center"]) + [0., 0., travel]
                point = transform[:3, :3] @ center + transform[:3, 3]
                rows.append((node, *point, item["radius"] + abs(travel)))
        if len(rows) != 347 or not np.isfinite(rows).all():
            raise ValueError("unexpected ZED Mini collision sphere model")
        node, self.dx, self.dy, self.dz, self.radius = np.asarray(rows).T
        self.node = node.astype(int)

    def update_base(self, position, quat_wxyz):
        # Publish one immutable pair so the DDS thread never mixes samples.
        vertical = Rotation.from_quat(np.roll(quat_wxyz, -1)).as_matrix()[2]
        self.floor_plane = (float(position[2]), vertical)

    def gaps(self, rows, *, plane=None):
        linear, roll, a, b = np.asarray(rows, float).reshape(-1, 4).T[:, :, None]
        i = np.arange(1, 11)
        angle = a * np.minimum(i, 5) + b * np.maximum(i - 5, 0)
        c, s = np.cos(angle), np.sin(angle)
        n = self.node
        x = self.mount[0] + linear + .041 + .05 * (np.cumsum(c, 1) - c)[:, n]
        z = -.05 * (np.cumsum(s, 1) - s)[:, n]
        x += c[:, n] * self.dx + s[:, n] * self.dz
        z += c[:, n] * self.dz - s[:, n] * self.dx
        y = self.mount[1] + np.cos(roll) * self.dy - np.sin(roll) * z
        z = self.mount[2] + .103 + np.cos(roll) * z + np.sin(roll) * self.dy
        height, up = self.floor_plane if plane is None else plane
        floor = height + up[0]*x + up[1]*y + up[2]*z
        body = np.full(len(x), np.inf)
        for center, half in _BOXES:
            squared = sum(np.maximum(abs(p-o)-r, 0.)**2 for p, o, r in zip((x,y,z), center, half))
            body = np.minimum(body, (np.sqrt(squared) - self.radius).min(axis=1))
        return body, (floor - self.radius).min(axis=1)

    def check(self, rows):
        rows = np.asarray(rows, float).reshape(-1, 4)
        if not len(rows) or not np.isfinite(rows).all():
            raise ValueError("invalid arm trajectory")
        plane = self.floor_plane
        for i in range(0, len(rows), 128):
            for part, gap in zip(("Go2 body", "floor"), self.gaps(rows[i:i+128], plane=plane)):
                if not np.isfinite(gap).all() or gap.min() <= _MARGIN:
                    raise ValueError(f"Sim arm blocked near {part}: {gap.min()*1000:.1f} mm clearance")

    def check_target(self, previous, target):
        start = joint_row(previous)
        delta = np.abs(np.subtract(target, start))
        steps = int(np.ceil(np.max(delta / [.004, .035, .007, .007])))
        if steps > 512:
            raise ValueError("arm target exceeds interpolation budget")
        self.check(np.linspace(start, target, max(1, steps) + 1)[1:])
