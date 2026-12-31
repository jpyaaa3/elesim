"""Independent optical and mechanical measurements from Genesis scan snapshots.

No Sim world pose or source mesh is consumed by the mapper. This evaluator
opens the finished trial, joins by exact published scan ID and checks the
whole measured tool against the clear rectangular envelope of the fixture.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from elesim_protocol.environment_artifact import EnvironmentArtifact
from elesim_protocol.scene_artifact import SceneArtifact

from .slam_step_poses import _body, _origin, _Wrist


def _read(path):
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Aperture:
    front: float
    cap: float
    low_y: float
    high_y: float
    low_z: float
    high_z: float

    def __post_init__(self):
        if not (np.isfinite(list(vars(self).values())).all() and self.front < self.cap and
                self.low_y < self.high_y and self.low_z < self.high_z):
            raise ValueError("invalid fixture envelope")

    def gap(self, xyz):
        # Use the tightest rectangular envelope over the entire duct.
        # Including vertices in front of the wall is conservative for a
        # link straddling the entry plane. Extremes bound all triangle edges.
        low, high = xyz.min(axis=0), xyz.max(axis=0)
        if high[0] < self.front:
            return float(self.front - high[0])
        return float(min(low[1]-self.low_y, self.high_y-high[1],
                         low[2]-self.low_z, self.high_z-high[2], self.cap-high[0]))


class _Tool:
    """Position the camera shell, flange and two moving claws from the physics URDF."""

    def __init__(self, data, names):
        self.chain = _Wrist(data, names)
        root = data/"models/assemblies/zed-mini"
        inventory = _read(root/"bundle.json")["files"]
        tree = ET.parse(root/"robot.physics.urdf")
        self.node = np.linalg.inv(self.chain.optical)
        self.parts = []
        for name in ("camera", "gripper_base", "gripper_claw_left", "gripper_claw_right"):
            collision, = tree.findall(f"link[@name='{name}']/collision")
            mesh = collision.find("geometry/mesh")
            key = mesh.get("filename")
            if not key.startswith("assets/") or ".." in Path(key).parts:
                raise ValueError("invalid installed tool mesh")
            raw = (root/key).read_bytes()
            if sha256(raw).hexdigest() != inventory[key]["sha256"]:
                raise ValueError("changed installed tool mesh")
            vertices = np.array([line.split()[1:4] for line in raw.splitlines() if line.startswith(b"v ")], float)
            if len(vertices) < 4 or not np.isfinite(vertices).all():
                raise ValueError("missing installed mesh vertices")
            vertices *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            transform = _origin(collision)
            axis, index = np.zeros(3), None
            if name != "gripper_base":
                joint = tree.find(f"joint[@name='j_gripper_base_{name.removeprefix('gripper_')}']")
                if joint.find("child").get("link") != name:
                    raise ValueError("unexpected gripper attachment")
                transform = _origin(joint) @ transform
                if name.startswith("gripper_claw_"):
                    index = names.index(joint.get("name"))
                    axis = _origin(joint)[:3, :3] @ np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            self.parts.append((name, vertices @ transform[:3, :3].T + transform[:3, 3], axis, index))
        self.node = self.node @ _origin(tree.find("joint[@name='j_node9_gripper_base']"))

    def sample(self, row, aperture):
        camera = _body(row) @ self.chain.measured(row)
        flange = camera @ self.node
        gaps = {}
        for name, vertices, axis, index in self.parts:
            slide = 0. if index is None else row["robot_joint_positions"][index]
            xyz = (vertices + slide * axis) @ flange[:3, :3].T + flange[:3, 3]
            gaps[name] = aperture.gap(xyz)
        return camera, gaps


# These bounds are valid only for the corresponding immutable fixture.
_DUCT = Aperture(.84, 2.14, -.17, .17, .29, .66)
_REVISION = "91e5cff240ca6e083a60c7b216eafef715174667f21fc17afe01800e6057e74d"


def _fixture(trial, meta):
    if meta.get("painted"):
        # PNG codecs can produce different bytes on two hosts. Pin both
        # geometric assets separately from the recorded scene revision.
        scene = EnvironmentArtifact.load(trial/"room/painted-room/scene.json")
        if (scene.revision != meta["scene_revision"] or scene.scene_id != "synthetic_painted_vent"
                or sha256(scene.visual_file.read_bytes()).hexdigest() !=
                "d96901d3439e77847eeab73bc27b642b4df7555539417f2d82fb22d86be582bb"
                or sha256(scene.collision_file.read_bytes()).hexdigest() !=
                "689c5db2e997d08fda336b40ea39dd3a6fa8f31eca2e6254099f5a55dbb85895"):
            raise ValueError("unrecognized textured fixture")
        return scene, Aperture(.84, 2.14, -.17, .17, .36, .66)
    scene = SceneArtifact.load(trial/"room/vent-room/scene.json")
    if scene.revision != _REVISION:
        raise ValueError("unrecognized insertion fixture")
    return scene, _DUCT


def measure(trial, poses, data):
    meta = _read(trial/"summary.json")
    scene, aperture = _fixture(trial, meta["fixture"])
    steps = _read(trial/"steps.json")
    signal = _read(trial/"truth.json")
    score = _read(poses/"report.json")
    if (not meta["fixed"] or not meta["vent"] or not meta["send_depth"] or
            meta["control"] != "vent" or meta["physics"] != "cpu" or
            any(signal[k] != score[k] for k in ("source", "boot")) or
            sha256((trial/"truth.json").read_bytes()).hexdigest() != score["truth_sha256"]):
        raise ValueError("expected the verified fixed-body insertion trial")
    checks = [row["fixture_contacts"] for row in steps["rows"]]
    if (len(checks) != meta["fixture"]["ticks"] or not checks or
            meta["fixture"]["contact_ticks"] or meta["fixture"]["max_pairs"] or
            any(type(c) is not int or c != 0 for c in checks)):
        raise ValueError("missing contact observations or collision during insertion")
    floor_pairs = 0
    if meta["fixture"].get("painted"):
        for step in steps["rows"]:
            for c in step["imported_contacts"]:
                x, y, z = map(abs, c["xyz"])
                if (not c["foot_floor"] or c["link"] not in {"FL_foot", "FR_foot", "RL_foot", "RR_foot"}
                        or not (x < .60 and y < .60 and z < .01)):
                    raise ValueError("unexpected imported geometry contact")
                floor_pairs += 1
        if floor_pairs != meta["fixture"]["foot_floor_pairs"]:
            raise ValueError("inconsistent foot support count")
    mover = _Tool(data, signal["robot_joint_names"])
    if mover.chain.urdf_sha256 != score["urdf_sha256"]:
        raise ValueError("different physics assembly")
    a, b = (x["t"] for x in steps["stamps"]["on"])
    clock = {row["seq"]: row["t"] for row in _read(trial/"publications.json") if row["ok"]}
    with (poses/"nodes.csv").open(newline="") as f:
        nodes = {int(r["seq"]): r for r in csv.DictReader(f)}
    rows = []
    for sample in signal["samples"]:
        k = sample["seq"]
        stamp = clock[k]
        if not a <= stamp < b:
            continue
        T, gaps = mover.sample(sample, aperture)
        xyz = T[:3, 3]
        row = nodes.get(k, {})
        paired = bool(row.get("wrist_truth_x"))
        if paired:
            reference = np.array([row["wrist_truth_"+j] for j in "xyz"], float)
            if float(row["image_skew_ms"]) != 0. or not np.allclose(reference, xyz, atol=1e-7, rtol=0):
                raise ValueError("wrist snapshot and independently scored photo disagree")
        direction = float(np.degrees(np.arccos(T[0, 2].clip(-1., 1.))))
        rows.append(dict(t=stamp, elapsed=stamp-a, step=sample["sim_step"], seq=k,
                         paired=paired, x=xyz[0], y=xyz[1], z=xyz[2],
                         aim_deg=direction, insertion_m=xyz[0]-aperture.front,
                         **{"gap_"+key: value for key, value in gaps.items()}))
    if (len(rows) < 2 or np.any(np.diff([r["t"] for r in rows]) <= 0) or
            np.any(np.diff([r["step"] for r in rows]) <= 0)):
        raise ValueError("invalid or missing insertion samples")
    inside = [r for r in rows if r["insertion_m"] > 0]
    if (not rows[0]["insertion_m"] < 0 < rows[-1]["insertion_m"] or
            not any(r["paired"] for r in inside)):
        raise ValueError("no measured lens crossing with a paired exposure in the duct")
    gaps = {k:min(r[k] for r in inside) for k in rows[0] if k.startswith("gap_")}
    if min(gaps.values()) <= 0:
        raise ValueError("tool did not clear the rectangular duct envelope")
    result = dict(source=signal["source"], boot=signal["boot"], digest=score["sensor_digest"],
                  scene_revision=scene.revision, aperture_m=vars(aperture),
                  contact_checks=len(checks), contact_steps=0, floor_pairs=floor_pairs,
                  samples=len(rows), paired=sum(r["paired"] for r in rows),
                  entered_pairs=sum(r["paired"] for r in inside),
                  start_m=rows[0]["insertion_m"], end_m=rows[-1]["insertion_m"],
                  travel_m=rows[-1]["x"]-rows[0]["x"], max_inside_m=max(r["insertion_m"] for r in rows),
                  first_positive_s=inside[0]["elapsed"], min_clearance_inside_m=gaps,
                  max_aim_deg=max(r["aim_deg"] for r in rows),
                  peak_sag_m=max(.46794-r["z"] for r in rows),
                  scope="Collision pairs at step boundaries and tool bounds at published poses only.")
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    args = parser.parse_args()
    result, rows = measure(args.trial, args.poses, args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"motion.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (args.output/"report.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
