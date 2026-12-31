"""Instantaneous virtual Go2 LiDAR, evaluated on one measured Sim snapshot.

The angular grid is a synthetic test profile. The only public result of a
capture is XYZ in the local radar frame. Poses stay inside this renderer.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_protocol.environment_artifact import EnvironmentArtifact
from elesim_protocol.scene_artifact import regular_file

from .arm_ghost import origin
from .mock_objects import cylinder_radius, load_mock_object
from .scene_artifact import scene_floor_recipe, verify_scene_revision
from .target_geometry import jar_mesh


_NEAR, _FAR = .10, 12.
_COLUMNS = 180
_LEAF_BATCH = 4096


def _directions():
    yaw, pitch = np.meshgrid(np.linspace(-np.pi, np.pi, _COLUMNS, endpoint=False),
                             np.linspace(-.62, .80, 32))
    return np.stack((np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw),
                     np.sin(pitch)), axis=-1).reshape(-1, 3)


def _vector(values, size):
    v = np.asarray(values, dtype=float)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError("missing or invalid measured LiDAR scene pose")
    return v


def _rotation(wxyz):
    q = _vector(wxyz, 4)
    if abs(q @ q - 1.) > .001:
        raise ValueError("invalid measured LiDAR scene quaternion")
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _slabs(p, d, low, high):
    # The padding also covers a ray parallel to a face on its boundary.
    inv = 1. / np.where(abs(d) < 1e-13, 1e-13, d)
    a = (low - 1e-10 - p) * inv
    b = (high + 1e-10 - p) * inv
    near = np.maximum(0., np.minimum(a, b).max(axis=1))
    far = np.maximum(a, b).min(axis=1)
    return np.where(near <= far, near, np.inf)


class _Mesh:
    """Two-sided triangles with a cached binary hierarchy of bounding boxes."""

    def __init__(self, vertices, faces):
        triangles = np.asarray(vertices, dtype=float)[np.asarray(faces, dtype=int)]
        if not len(triangles) or not np.isfinite(triangles).all():
            raise ValueError("invalid LiDAR mesh")
        # Split groups along their longest centroid axis. Repeating a few
        # triangles makes the nodes of each level contiguous and balanced.
        count = 1 << (len(triangles) - 1).bit_length()
        groups = (np.arange(count)[None, :] * len(triangles)) // count
        centers = triangles.mean(axis=1)
        while groups.shape[1] > 1:
            candidates = centers[groups]
            axes = np.ptp(candidates, axis=1).argmax(axis=1)
            values = candidates[np.arange(len(groups)), :, axes]
            half = groups.shape[1] // 2
            split = np.argpartition(values, half, axis=1)
            groups = np.take_along_axis(groups, split, axis=1).reshape(-1, half)
        self.triangles = triangles[groups.ravel()]
        lower, upper = self.triangles.min(axis=1), self.triangles.max(axis=1)
        self.bounds = []
        while True:
            self.bounds.append(((lower.T - 1e-10).copy(), (upper.T + 1e-10).copy()))
            if len(lower) == 1:
                break
            lower = np.minimum(lower[::2], lower[1::2])
            upper = np.maximum(upper[::2], upper[1::2])

    def __call__(self, p, d):
        if len(d) * len(self.triangles) <= _LEAF_BATCH:
            return self._small_cast(p, d)
        # Each stack entry is a batch of (ray, node) candidates. Split wide
        # batches before descending, even if many overlapping AABBs survive.
        best = np.full(len(d), np.inf)
        inv = 1. / np.where(abs(d.T) < 1e-13, 1e-13, d.T)
        stack = [(len(self.bounds) - 1, np.arange(len(d)), np.zeros(len(d), int))]
        while stack:
            level, rays, nodes = stack.pop()
            lower, upper = self.bounds[level]
            near, far = 0., np.minimum(best[rays], _FAR + 1e-8)
            for lo, hi, value, inverse in zip(lower, upper, p, inv):
                scale = inverse[rays]
                a, b = (lo[nodes] - value) * scale, (hi[nodes] - value) * scale
                near = np.maximum(near, np.minimum(a, b))
                far = np.minimum(far, np.maximum(a, b))
            keep = near <= far
            rays, nodes = rays[keep], nodes[keep]
            if not len(nodes):
                continue
            if not level:
                hits = self._intersect(p, d[rays], nodes)
                np.minimum.at(best, rays, hits)
                continue
            for start in range(0, len(nodes), 16384):
                chunk = slice(start, start + 16384)
                left = 2 * nodes[chunk]
                stack.append((level - 1, np.tile(rays[chunk], 2), np.concatenate((left, left + 1))))
        return best

    def _small_cast(self, p, d):
        # A few candidate directions against a small link cost less as one
        # batch of leaf boxes. Each padded leaf is contained by every ancestor,
        # so their tests are redundant here. Keep the same near/far arithmetic.
        inv = 1. / np.where(abs(d.T) < 1e-13, 1e-13, d.T)
        lower, upper = self.bounds[0]
        near, far = 0., _FAR + 1e-8
        for lo, hi, value, scale in zip(lower, upper, p, inv):
            a, b = (lo - value) * scale[:, None], (hi - value) * scale[:, None]
            near = np.maximum(near, np.minimum(a, b))
            far = np.minimum(far, np.maximum(a, b))
        rays, nodes = np.nonzero(near <= far)
        best = np.full(len(d), np.inf)
        if len(nodes):
            np.minimum.at(best, rays, self._intersect(p, d[rays], nodes))
        return best

    def _intersect(self, p, d, nodes):
        a, b, c = self.triangles[nodes].transpose(1, 0, 2)
        e1, e2 = b - a, c - a
        h, q = np.cross(d, e2), np.cross(p - a, e1)
        det = _dot(e1, h)
        inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det) > 1e-14)
        u, v, t = _dot(p - a, h) * inv, _dot(d, q) * inv, _dot(e2, q) * inv
        hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
        return np.where(hit, t, np.inf)


def _obj(path):
    # Only the installed URDF or already validated artifact paths reach this
    # parser. Ignore texture indices and never open OBJ material references.
    vertices, faces = [], []
    for row in regular_file(path, 32 << 20).splitlines():
        fields = row.split()
        if not fields:
            continue
        if fields[0] == b"v":
            vertices.append(tuple(map(float, fields[1:4])))
        elif fields[0] == b"f":
            if len(fields) != 4:
                raise ValueError("LiDAR requires triangular scene and robot meshes")
            faces.append(tuple(int(token.split(b"/", 1)[0]) - 1 for token in fields[1:]))
    return _Mesh(vertices, faces)


def _round_shape(radius, height=None):
    """Sphere or capped local-z cylinder, including axial and inside rays."""
    def cast(p, d):
        v, x = (d, p) if height is None else (d[:, :2], p[:2])
        a, b, c = _dot(v, v), np.einsum("ij,j->i", v, x), x @ x - radius**2
        delta = b*b - a*c
        root = np.sqrt(np.maximum(delta, 0.))
        near = np.maximum(0., (-b - root) / np.maximum(a, 1e-25))
        far = (-b + root) / np.maximum(a, 1e-25)
        valid = (delta >= 0.) & ((a > 1e-25) | (c <= 0.))
        if height is not None:
            dz = np.where(abs(d[:, 2]) < 1e-13, 1e-13, d[:, 2])
            bottom, top = (-height/2 - p[2])/dz, (height/2 - p[2])/dz
            near = np.maximum(near, np.minimum(bottom, top))
            far = np.minimum(np.where(a <= 1e-25, np.inf, far), np.maximum(bottom, top))
        return np.where(valid & (near <= far), near, np.inf)
    return cast


def _collider(geometry, directory):
    """Return the exact cast and a containing sphere in the same local axes."""
    if geometry.tag == "box":
        half = np.fromstring(geometry.attrib["size"], sep=" ") / 2
        return (lambda p, d: _slabs(p, d, -half, half)), np.zeros(3), np.linalg.norm(half)
    if geometry.tag == "sphere":
        radius = float(geometry.attrib["radius"])
        return _round_shape(radius), np.zeros(3), radius
    if geometry.tag == "cylinder":
        radius, length = float(geometry.attrib["radius"]), float(geometry.attrib["length"])
        return _round_shape(radius, length), np.zeros(3), math.hypot(radius, length / 2)
    if geometry.tag == "mesh":
        path = directory / geometry.attrib["filename"]
        if path.suffix.lower() != ".obj" or "scale" in geometry.attrib:
            raise ValueError("unsupported robot mesh for LiDAR")
        mesh = _obj(path)
        lo, hi = (v[:, 0] for v in mesh.bounds[-1])
        return mesh, (lo + hi) / 2, np.linalg.norm(hi - lo) / 2
    raise ValueError("unsupported robot shape for LiDAR")


def _candidate_rays(rays, lengths, offset, radius):
    # For an emitter outside the sphere, the tangent cone has half-angle
    # asin(radius / distance). Keep all directions on or inside that cone.
    # Expand the sphere beyond the slab/triangle tolerances and leave extreme
    # scales or an enclosed emitter to the original intersection routine.
    tangent2 = offset @ offset - (radius + 1e-6)**2
    if not 0 < tangent2 < _FAR**2:
        return None
    projection = np.einsum("ij,j->i", rays, offset)
    return np.flatnonzero(projection >= math.sqrt(tangent2) * lengths - 1e-9)


class _Robot:
    """Use the installed joint tree, including the independent claw joints."""

    def __init__(self, spec):
        path = Path(spec.urdf_path)
        model = ET.parse(path)
        joint = model.find("joint[@name='radar_joint']")
        if (joint is None or joint.get("type") != "fixed"
                or joint.find("parent").get("link") != "base"):
            raise ValueError("body LiDAR requires the Go2 fixed radar_joint")
        self.mount = origin(joint.find("origin"))
        self.mount.setflags(write=False)
        self.names = tuple(spec.robot_joint_names)
        movable = [j.attrib["name"] for j in model.findall("joint") if j.get("type") != "fixed"]
        if sorted(self.names) != sorted(movable):
            raise ValueError("LiDAR requires the complete measured robot joint set")
        self.joints = []
        known = {"base"}
        pending = list(model.findall("joint"))
        while pending:
            before = len(pending)
            for joint in pending.copy():
                parent = joint.find("parent").get("link")
                if parent not in known:
                    continue
                child = joint.find("child").get("link")
                known.add(child)
                kind = joint.attrib["type"]
                index = axis = None
                if kind != "fixed":
                    index = self.names.index(joint.attrib["name"])
                    axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
                self.joints.append((parent, child, origin(joint.find("origin")), kind, index, axis))
                pending.remove(joint)
            if len(pending) == before:
                raise ValueError("disconnected LiDAR self-mask URDF")
        self.parts = []
        for link in model.findall("link"):
            name = link.attrib["name"]
            for part in link.findall("collision") or link.findall("visual"):
                shape = part.find("geometry")[0]
                housing = (float(shape.attrib["radius"]) if name == "Head_lower"
                           and shape.tag == "sphere" else 0.)
                self.parts.append((name, origin(part.find("origin")), *_collider(shape, path.parent), housing))

    def self_ranges(self, values, rays, ranges):
        q = _vector(values, len(self.names))
        if not len(rays):
            return
        frames = {"base": np.eye(4)}
        for parent, child, transform, kind, index, axis in self.joints:
            pose = frames[parent] @ transform
            if kind == "prismatic":
                pose[:3, 3] += pose[:3, :3] @ (q[index] * axis)
            elif kind in ("continuous", "revolute"):
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(q[index] * axis).as_matrix()
            elif kind != "fixed":
                raise ValueError("unsupported LiDAR self-mask joint")
            frames[child] = pose

        lengths = np.sqrt(_dot(rays, rays))
        for name, local, cast, center, radius, housing in self.parts:
            pose = frames[name] @ local
            point = (self.mount[:3, 3] - pose[:3, 3]) @ pose[:3, :3]
            # Only the lower head's containing sphere encloses the emitter.
            if housing and point @ point < housing**2:
                continue
            local_rays = rays @ pose[:3, :3]
            ids = _candidate_rays(local_rays, lengths, center - point, radius)
            if ids is None:
                np.minimum(ranges, cast(point, local_rays), out=ranges)
            elif len(ids):
                ranges[ids] = np.minimum(ranges[ids], cast(point, local_rays[ids]))


def _target(spec):
    shape = spec.target_shape.strip().lower()
    if shape == "jar":
        return _Mesh(*jar_mesh(spec.target_radius, spec.target_height))
    height = max(.01, spec.target_height) if shape == "cylinder" else None
    return _round_shape(max(.01, spec.target_radius), height)


def _mock(path):
    radius = cylinder_radius(path.stem)
    if radius is not None:
        return _round_shape(radius, 1.1)
    asset = load_mock_object(path.parent, path.name)
    # The installed box has convex quads. Never invent a fan across a
    # concavity or a warped face whose triangulation is renderer-dependent.
    vertices = np.asarray(asset.vertices)
    faces = []
    for f in asset.faces:
        if len(f) > 3:
            points = vertices[list(f)]
            edge = np.roll(points, -1, axis=0) - points
            normals = np.cross(edge, np.roll(edge, -1, axis=0))
            if np.any(normals @ normals[0] <= 0) or not np.allclose((points - points[0]) @ normals[0], 0.):
                raise ValueError("triangulate nonconvex LiDAR mock faces")
        faces.extend((f[0], i, j) for i, j in zip(f[1:], f[2:]))
    return _Mesh(asset.vertices, faces)


class LidarGeometry:
    """Build once in the sensor worker for the active scene revision.

    Use the same staggered azimuths on every capture. Alternating the columns
    can bias frame-to-frame plane fitting even when the robot is stationary.
    """

    def __init__(self, spec, *, stride=1):
        if type(stride) is not int or not 1 <= stride <= 4:
            raise ValueError("expected LiDAR stride in 1..4")
        self.robot = _Robot(spec)
        self.body_from_lidar = self.robot.mount
        rays = _directions()
        if stride > 1:
            row, column = np.divmod(np.arange(len(rays)), _COLUMNS)
            rays = rays[(column - row) % stride == 0]
        self._local = rays
        self._body_rays = rays @ self.body_from_lidar[:3, :3].T
        fingerprint = hashlib.sha256(b"elesim-sim-lidar-v1")
        for data in (self.body_from_lidar, rays, [_NEAR, _FAR]):
            fingerprint.update(np.asarray(data, dtype="<f8").tobytes())
        self.calibration_id = fingerprint.hexdigest()
        self._floor, revision = scene_floor_recipe(
            spec.floor, spec.scene_manifest, replica_revision=spec.scene_revision)
        self._static = []
        if spec.scene_manifest:
            artifact = verify_scene_revision(spec.scene_manifest, revision)
            paths = ([artifact.visual_file] if isinstance(artifact, EnvironmentArtifact)
                     else [obj.mesh_file for obj in artifact.objects])
            self._static = [_obj(path) for path in paths]
            verify_scene_revision(spec.scene_manifest, revision)
        self._mocks = {Path(p).stem: _mock(Path(p)) for p in spec.mock_assets}
        self._target = _target(spec) if spec.target_enable else None
        self._dynamic = spec.target_gravity

    def scan(self, snapshot):
        body_rays = self._body_rays
        rotation = _rotation(snapshot.root_quat_wxyz)
        point = _vector(snapshot.root_pos, 3) + rotation @ self.body_from_lidar[:3, 3]
        rays = body_rays @ rotation.T
        distance = np.full(len(rays), np.inf)
        if self._floor:
            np.divide(-point[2], rays[:, 2], out=distance, where=abs(rays[:, 2]) > 1e-12)
            distance[distance < 0] = np.inf
        for mesh in self._static:
            np.minimum(distance, mesh(point, rays), out=distance)
        if snapshot.mock_asset_id:
            cast = self._mocks.get(snapshot.mock_asset_id)
            if cast is None:
                raise ValueError("unrecognized LiDAR mock asset")
            pos = _vector(snapshot.mock_position, 3)
            rot = Rotation.from_euler("xyz", _vector(snapshot.mock_euler_deg, 3), degrees=True).as_matrix()
            np.minimum(distance, cast((point - pos) @ rot, rays @ rot), out=distance)
        if self._target is not None:
            pos = _vector(snapshot.target_position, 3)
            rot = _rotation(snapshot.target_quat_wxyz) if self._dynamic else np.eye(3)
            np.minimum(distance, self._target((point - pos) @ rot, rays @ rot), out=distance)

        # Cull *after* closest-hit selection so near surfaces and robot parts
        # block farther geometry even outside the sensor's usable interval.
        ids = np.flatnonzero((distance >= _NEAR) & (distance <= _FAR))
        body = np.full(len(ids), np.inf)
        self.robot.self_ranges(snapshot.robot_joint_positions, body_rays[ids], body)
        visible = ids[distance[ids] < body]
        return (self._local[visible] * distance[visible, None]).astype(np.float32)
