"""Bake the current Sim visuals into rigid, colour-separated vent display meshes.

The world-frame vertices describe the first grab. Only parts marked sliding
receive the recorded positive X displacement. No controller or physics replay.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.geometry import Wrist, transform
from elesim_pilot.slam.recording import read_recording
from elesim_sim.config import load_app_config
from elesim_sim.simulation.robot_colors import _lidar_vertices, _part
from workbench.research.analysis.slam_arm_display import _visual
from workbench.research.analysis.slam_vent_clearance import _LENSES, _vector


_PAYLOAD = Path(__file__).resolve().parents[4] / "payload"
_DATA = _PAYLOAD / "data"
_ASSEMBLY = _DATA / "models/assemblies/zed-mini"
_BASE = np.eye(4)
_BASE[2, 3] = .32


def _motion(session, plate):
    bundle = session/"environment/bundle"
    scene = json.loads((bundle/"scene.json").read_bytes())
    source = (bundle/"metadata/trajectory.json").read_bytes()
    if sha256(source).hexdigest() != scene["files"]["trajectory"]["sha256"]:
        raise ValueError("trajectory digest mismatch")
    trajectory = json.loads(source)
    meta, frames = read_recording(session/"sensors")
    times, joints = zip(*((frame.stamp, frame.q) for frame in frames))
    stamps, q = np.asarray(times), np.stack(joints)
    wrist = Wrist(_DATA/"models/arm/default.json", _DATA/"calibration/cameras/zed_mini.hand_eye.json", plate)
    if (meta["calibration"] != wrist.digest or scene["calibration_id"] != wrist.digest
            or scene["units"] != "m" or scene["axes"] != "Z-up"):
        raise ValueError("not the mounted ZED Mini world calibration")
    if (len(stamps) < 2 or q.shape != (len(stamps), 4) or np.any(q[:, 1:])
            or np.any(np.diff(q[:, 0]) < 0.)
            or not np.allclose(q[[0, -1], 0], [-.13, 0.], rtol=0., atol=1e-12)):
        raise ValueError("expected a straight 130 mm extension")
    bodies = np.asarray(trajectory["world_from_body"])
    cameras = np.asarray(trajectory["world_from_camera"])
    if (not np.array_equal(trajectory["timestamps"], stamps)
            or bodies.shape != (len(q), 4, 4) or cameras.shape != bodies.shape
            or not np.allclose(bodies, _BASE, atol=1e-9, rtol=0.)
            or not np.allclose(cameras, _BASE @ np.stack([wrist(row) for row in q]), atol=1e-9, rtol=0.)):
        raise ValueError("world trajectory does not match the measured wrist and stationary body")
    return meta["sha256"], stamps-stamps[0], q[:, 0]-q[0, 0], cameras


def _origin(node):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", _vector(node.get("rpy"))).as_matrix()
    pose[:3, 3] = _vector(node.get("xyz"))
    return pose


def _poses(tree, thigh):
    poses, sliding = {"base": _BASE}, set()
    pending = tree.findall("joint")
    while pending:
        size = len(pending)
        for joint in pending.copy():
            parent = joint.find("parent").get("link")
            if parent not in poses:
                continue
            child = joint.find("child").get("link")
            pose = poses[parent] @ _origin(joint.find("origin"))
            if child.endswith(("_thigh", "_calf")):
                angle = thigh if child.endswith("_thigh") else -2.*thigh
                axis = _vector(joint.find("axis").get("xyz"))
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(angle*axis).as_matrix()
            if joint.get("name") == "j_plate_housing":
                axis = pose[:3, :3] @ _vector(joint.find("axis").get("xyz"))
                if joint.get("type") != "prismatic" or not np.allclose(axis, [1., 0., 0.]):
                    raise ValueError("unexpected arm slider")
                pose[:3, 3] -= .13 * axis
                sliding.add(child)
            if parent in sliding:
                sliding.add(child)
            poses[child] = pose
            pending.remove(joint)
        if len(pending) == size:
            raise ValueError("incomplete robot joint tree")
    return poses, sliding


def _standing(tree):
    # Keep body Z and the arm trajectory fixed. With .8/-1.6 the four
    # offset rubber sole spheres penetrate the ground by about .23 mm.
    feet = {}
    for link in tree.findall("link"):
        name = link.get("name")
        if name.endswith("_foot"):
            shape = link.find("collision")
            feet[name] = (_vector(shape.find("origin").get("xyz")),
                          float(shape.find("geometry/sphere").get("radius")))
    if len(feet) != 4:
        raise ValueError("expected four spherical foot contacts")

    def gap(angle):
        poses, _ = _poses(tree, angle)
        return min(transform(poses[name], center)[2] - radius for name, (center, radius) in feet.items())

    before = gap(.8)
    angle = brentq(gap, .799, .801)
    return angle, dict(nominal_rad=[.8, -1.6], displayed_rad=[angle, -2*angle],
                       nominal_foot_gap_m=before, foot_gap_m=gap(angle),
                       basis="Minimum URDF foot collision sphere height at fixed base Z=0.32 m")


def _dae(path):
    # The shipped MeshLab exports have a single untransformed geometry.
    # Positions are in URDF link axes (calf extends along -Z).
    tree = ET.parse(path)
    node, = tree.findall(".//{*}visual_scene/{*}node")
    mesh, = tree.findall(".//{*}geometry/{*}mesh")
    if len(node) != 1 or node.find("{*}instance_geometry") is None:
        raise ValueError("unexpected COLLADA transform")
    source = mesh.find("{*}vertices/{*}input[@semantic='POSITION']").get("source")[1:]
    xyz = mesh.find(f"{{*}}source[@id='{source}']/{{*}}float_array")
    vertices = np.fromstring(xyz.text, sep=" ").reshape(-1, 3)
    triangles, = mesh.findall("{*}triangles")
    stride = 1 + max(int(x.get("offset")) for x in triangles.findall("{*}input"))
    offset = int(triangles.find("{*}input[@semantic='VERTEX']").get("offset"))
    indices = np.fromstring(triangles.findtext("{*}p"), sep=" ", dtype=int)
    faces = indices.reshape(int(triangles.get("count")), 3, stride)[:, :, offset]
    if faces.min() < 0 or faces.max() >= len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("invalid Go2 visual geometry")
    return vertices, faces


def _meshes(root, poses, sliding, colors):
    groups, loaded = {}, {}
    for link in root.findall("link"):
        name = link.get("name")
        for visual in link.findall("visual"):
            filename = visual.find("geometry/mesh").get("filename")
            path = _ASSEMBLY/filename
            if filename not in loaded:
                if path.suffix == ".dae":
                    loaded[filename] = _dae(path)
                else:
                    points, triangles = _visual(_ASSEMBLY, link)
                    loaded[filename] = points, triangles-1
            vertices, faces = loaded[filename]
            world = transform(poses[name] @ _origin(visual.find("origin")), vertices)
            part = _part(filename, name)
            if part.startswith("node"):
                part = "node"
            batches = {part: faces}
            if part == "go2_base":
                mask = _lidar_vertices(SimpleNamespace(vertices=vertices, faces=faces))[faces]
                if not mask.any() or not np.array_equal(mask.any(axis=1), mask.all(axis=1)):
                    raise ValueError("ambiguous LiDAR paint boundary")
                batches = {part: faces[~mask[:, 0]], "go2_lidar": faces[mask[:, 0]]}
            for paint, ids in batches.items():
                keep, remap = np.unique(ids, return_inverse=True)
                key = (name in sliding, tuple(colors[paint][:3]))
                groups.setdefault(key, []).append((name, paint, world[keep], remap.reshape(-1, 3)))
    return groups


def _write_part(path, entries, moving, rgb):
    vertices = np.concatenate([v for _, _, v, _ in entries])
    with path.open("x") as stream:
        np.savetxt(stream, vertices, fmt="v %.9g %.9g %.9g")
        offset = 1
        for _, _, v, faces in entries:
            np.savetxt(stream, faces+offset, fmt="f %d %d %d")
            offset += len(v)
    return dict(file=path.name, sliding=moving, rgb=list(rgb), vertices=len(vertices),
                triangles=sum(len(f) for _, _, _, f in entries), links=[n for n, *_ in entries],
                materials=sorted({paint for _, paint, _, _ in entries}),
                bounds_m=[vertices.min(0).tolist(), vertices.max(0).tolist()])


def build_robot(session: Path, output: Path) -> dict:
    bundle = json.loads((_ASSEMBLY/"bundle.json").read_bytes())
    for filename, entry in bundle["files"].items():
        if filename.endswith((".obj", ".dae")) or filename in ("robot.urdf", "robot.physics.urdf"):
            if sha256((_ASSEMBLY/filename).read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"changed robot assembly file {filename}")
    tree = ET.parse(_ASSEMBLY/"robot.urdf")
    physics = ET.parse(_ASSEMBLY/"robot.physics.urdf")
    for path in ("link/visual", "joint/origin", "joint/axis", "joint/parent", "joint/child"):
        if [ET.tostring(x) for x in tree.findall(path)] != [ET.tostring(x) for x in physics.findall(path)]:
            raise ValueError("visual and physics URDF frames disagree")
    angle, stance = _standing(physics)
    poses, sliding = _poses(tree, angle)
    # The Wrist digest includes the exact binary mount from the URDF.
    plate = _origin(tree.find("joint[@name='j_go2_base_arm_plate']/origin"))
    digest, times, dx, cameras = _motion(session, plate)
    lenses = transform(poses["camera"], _LENSES) + dx[:, None, None]*[1., 0., 0.]
    expected = np.stack([transform(p, np.array([[0., 0., 0.], [.063, 0., 0.]])) for p in cameras])
    error = float(np.linalg.norm(lenses-expected, axis=2).max())
    if error > 1e-5:
        raise ValueError("CAD lenses do not match the optical trajectory")
    cfg = load_app_config(str(_PAYLOAD/"config/sim/config.yaml"), mode="remote")
    groups = _meshes(tree, poses, sliding, cfg.urdf_export_config.part_color_rgba_by_name)
    output.mkdir(parents=True, exist_ok=False)
    parts = [_write_part(output/f"robot_{i:02}.obj", entries, moving, rgb)
             for i, ((moving, rgb), entries) in enumerate(groups.items())]
    report = dict(parts=parts, dx_m=dx.tolist(), times=times.tolist(), sensor_digest=digest,
                  bundle_id=bundle["bundle_id"], world_from_body=_BASE.tolist(), stance=stance,
                  claw_slide_m=0., max_lens_error_m=error)
    with (output/"robot.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_robot(args.session, args.output)
