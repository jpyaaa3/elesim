"""Export two world-frame CAD meshes for a recorded straight vent insertion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from elesim_pilot.slam.geometry import Wrist, transform
from elesim_pilot.slam.recording import read_recording
from .slam_vent_clearance import _geometry, _vector


def _visual(root, link):
    visual, = link.findall("visual")
    mesh, = visual.findall("geometry/mesh")
    origin = visual.find("origin")
    if (any(np.any(_vector(origin.get(k))) for k in ("xyz", "rpy"))
            or np.any(_vector(mesh.get("scale", "1 1 1")) != 1.)):
        raise ValueError("unexpected visual transform")
    lines = (root / mesh.get("filename")).read_text().splitlines()
    vertices = np.array([_vector(s[2:]) for s in lines if s.startswith("v ")])
    faces = np.asarray([[int(p.split("/")[0]) for p in s.split()[1:]]
                        for s in lines if s.startswith("f ")])
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 1 or faces.max() > len(vertices):
        raise ValueError("invalid CAD triangles")
    return vertices, faces


def export(root, data):
    model = ArmSelfCollision(data / "models/planning/zed-mini")
    plate, checked, bundle = _geometry(data, model)
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", plate)
    meta, frames = read_recording(root / "sensors")
    if meta["source"] != "synthetic-duct" or meta["calibration"] != wrist.digest:
        raise ValueError("unexpected fixture or hand-eye model")
    stamps, joints = zip(*((f.stamp, f.q) for f in frames))
    q = np.stack(joints)
    offsets = q[:, 0] - q[0, 0]
    if (np.any(q[:, 1:]) or np.any(np.diff(offsets) < 0)
            or not np.allclose(q[[0, -1], 0], [-.13, 0.], rtol=0., atol=1e-12)):
        raise ValueError("expected a straight 130 mm extension")
    world_plate = plate.copy()
    world_plate[2, 3] += .32
    poses = [model.link_poses(row) for row in q]
    assembly = data / "models/assemblies/zed-mini"
    urdf = ElementTree.parse(assembly / "arm.urdf")
    parts = {"fixed": [], "sliding": []}
    max_error = 0.
    for name in checked:
        vertices, faces = _visual(assembly, urdf.find(f"./link[@name='{name}']"))
        moving = name != model.base
        first = transform(world_plate @ poses[0][name], vertices)
        for dx, fk in zip(offsets, poses):
            expected = first + [dx, 0., 0.] if moving else first
            actual = transform(world_plate @ fk[name], vertices)
            max_error = max(max_error, float(np.linalg.norm(actual-expected, axis=1).max()))
        parts["sliding" if moving else "fixed"].append((name, first, faces))
    if max_error > 1e-12:
        raise ValueError("translation does not reproduce all CAD vertices")
    output = root / "arm-display"
    output.mkdir(exist_ok=False)
    report = dict(bundle=bundle, sensor_digest=meta["sha256"], world_offset_m=[0., 0., .32],
                  time_s=(np.array(stamps)-stamps[0]).tolist(), sliding_dx_m=offsets.tolist(),
                  max_vertex_error_m=max_error, claw_position="open, zero slide",
                  max_abs_roll_bend_rad=float(np.abs(q[:, 1:]).max()))
    for part, entries in parts.items():
        v = np.concatenate([points for _, points, _ in entries])
        with (output / f"{part}.obj").open("x") as out:
            np.savetxt(out, v, fmt="v %.17g %.17g %.17g")
            offset = 0
            for _, points, faces in entries:
                np.savetxt(out, faces + offset, fmt="f %d %d %d")
                offset += len(points)
        report[part] = dict(links=[name for name, _, _ in entries], vertices=len(v),
                            triangles=sum(len(f) for _, _, f in entries),
                            bounds_m=[v.min(axis=0).tolist(), v.max(axis=0).tolist()])
    (output / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    args = parser.parse_args()
    print(json.dumps(export(args.root, args.data)))
