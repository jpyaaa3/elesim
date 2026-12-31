"""Development-only check of Pilot's self filter against the Sim collision tree.

Run python3 -m workbench.research.experiments.slam.robot_returns --output DIR.
Sim normally suppresses robot echoes. Here the simulator's URDF ray caster
provides labels *before* suppression. Only raw XYZ, extrinsics, capture/point
times and synthetic measured arm samples reach the filter. No Genesis stepping,
motion commands, hardware or qualification fixtures are involved.
"""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation
from elesim_sim.simulation.arm_ghost import origin
from elesim_sim.simulation.lidar_geometry import _directions, _FAR, _NEAR, _Robot

from .pipe import _duct, arm_q_at


_SELF = ("body", "legs", "arm", "gripper", "camera")
_OPTICAL = ("gripper_claw_left", "gripper_claw_right", "other_robot")
_SCENE = ("side_wall", "duct", "front_wall", "floor", "room")
_TIMES = (.28, .49, .57, .65, .75, .86, 1., 1.25, 1.9, 2.85, 3.4, 4.35)
_BENDS = ["j_wedge_node0", *(f"j_node{i}_node{i+1}" for i in range(9))]
_SHAPE = (90, 160)
_K = np.array([[56., 0., 79.5], [0., 56., 44.5], [0., 0., 1.]])
_BASELINE = .063


def arm(t):
    # Inspect downward and to one side while clear of the entrance. Straighten
    # before entering the straight duct. Kinematic observations only.
    q = arm_q_at(t)
    if t < 1.5:
        q[1:] += np.sin(np.pi*t/1.5)**2 * np.array([.32, .085, -.047])
    return q


def _positions(t, names):
    q = arm(t)
    claw = .01*(1+np.sin(4*t))
    values = dict(j_plate_housing=q[0], j_housing_wedge=q[1],
                  j_gripper_base_claw_left=-claw, j_gripper_base_claw_right=claw)
    values.update({name: q[2+i//5] for i, name in enumerate(_BENDS)})
    for leg, sign in zip(("FL", "FR", "RL", "RR"), (1, -1, -1, 1)):
        swing = sign*.06*np.sin(5*t)
        values[f"{leg}_hip_joint"] = .5*swing
        values[f"{leg}_thigh_joint"] = .8+swing
        values[f"{leg}_calf_joint"] = -1.6-swing
    return [values[name] for name in names]


def _group(link):
    if link.startswith(("FL_", "FR_", "RL_", "RR_")):
        return "legs"
    if link in ("base", "Head_upper", "Head_lower"):
        return "body"
    if link.startswith("gripper_"):
        return "gripper"
    return "camera" if link == "camera" else "arm"


@dataclass(frozen=True)
class Returns:
    xyz: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray | None
    beam_ids: np.ndarray


class Rig:
    def __init__(self, data):
        path = data/"models/assemblies/zed-mini/robot.physics.urdf"
        tree = ET.parse(path)
        self.urdf_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.plate = origin(tree.find("joint[@name='j_go2_base_arm_plate']/origin"))
        eye = json.loads((data/"calibration/cameras/zed_mini.hand_eye.json").read_text())
        self.eye_parent = eye["parent_frame"]
        self.hand_eye = np.eye(4)
        self.hand_eye[:3, 3] = eye["translation_m"]
        self.hand_eye[:3, :3] = Rotation.from_quat(eye["quaternion_xyzw"]).as_matrix()
        self.names = [j.get("name") for j in tree.findall("joint") if j.get("type") != "fixed"]
        self.robot = _Robot(SimpleNamespace(urdf_path=path, robot_joint_names=self.names))
        # Reuse Sim's exact mesh and primitive intersections, separating parts
        # only to identify the nearest link group on each ray.
        self.parts = []
        for label in _SELF:
            part = copy(self.robot)
            part.parts = [p for p in self.robot.parts if _group(p[0]) == label]
            self.parts.append(part)
        self.rays = _directions()
        self.body_rays = self.rays @ self.robot.mount[:3, :3].T
        self.room = _duct(17)
        # The development duct appends five panels, one support and four
        # front-wall slabs to the room. Add a close wall on the robot's left.
        start = len(self.room.boxes)-10
        self.scene_labels = np.array(["room"]*start + ["duct"]*5 + ["room"]
                                     + ["front_wall"]*4 + ["side_wall"])
        wall = [[[-1., .26, -.32], [1., .28, 1.8]]]
        self.room.boxes = np.concatenate((self.room.boxes, wall))

    def world_sensor(self, t, mount):
        pose = mount.copy()
        pose[0, 3] += -.12 + .03*t
        return pose

    def eye_pose(self, t, right=False):
        # Walk Sim's URDF tree directly. Neither Pilot FK nor its fitted
        # capsules participate in positioning the independent optical rays.
        values = _positions(t, self.names)
        links = {"base": np.eye(4)}
        for parent, child, base, kind, i, axis in self.robot.joints:
            pose = links[parent] @ base
            if kind == "prismatic":
                pose[:3, 3] += pose[:3, :3] @ (values[i]*axis)
            elif kind == "revolute":
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(values[i]*axis).as_matrix()
            links[child] = pose
        eye = links[self.eye_parent] @ self.hand_eye
        if right:
            eye[:3, 3] += _BASELINE*eye[:3, 0]
        return eye

    def eye_labels(self, t, *, right=False):
        y, x = np.indices(_SHAPE)
        rays = np.column_stack(((x.ravel()-_K[0, 2])/_K[0, 0], (y.ravel()-_K[1, 2])/_K[1, 1],
                                np.ones(x.size)))
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        camera = self.eye_pose(t, right)
        directions = rays @ camera[:3, :3].T
        ranges = np.full((len(_OPTICAL)+1, len(rays)), np.inf)
        for i, label in enumerate(_OPTICAL):
            # The lens housing surrounds the ray origin. All other parts,
            # including the two independently displaced claw meshes, compete
            # with the scene for the first intersection at each pixel centre.
            part = copy(self.robot)
            part.mount = camera
            part.parts = [p for p in self.robot.parts if p[0] != "camera"
                          and (p[0] if p[0] in _OPTICAL else "other_robot") == label]
            part.self_ranges(_positions(t, self.names), directions, ranges[i])
        _, ranges[-1], face = self.room.rays(self.world_sensor(t, camera), rays)
        labels = np.where(face == 4, "floor", self.scene_labels[face//6]).astype("U18")
        winner = ranges.argmin(axis=0)
        own = winner < len(_OPTICAL)
        labels[own] = np.array(_OPTICAL)[winner[own]]
        return labels.reshape(_SHAPE)

    def scan(self, stamp, *, rolling):
        """First returns plus separate, deliberately hidden arm samples.

        The rolling profile interleaves eight groups of columns over 40 ms.
        Each group has its own pose and joint measurements. This tests timing
        with a deterministic synthetic pattern, not a model of a Unitree sweep.
        """
        count = len(self.rays)
        offsets = ((np.arange(count) % 8 - 3.5)*.005 if rolling else np.zeros(count))
        ranges = np.full((len(_SELF)+1, count), np.inf)
        labels = np.empty(count, dtype="U10")
        for dt in np.unique(offsets):
            ids = np.flatnonzero(offsets == dt)
            t = stamp+dt
            values = _positions(t, self.names)
            for i, model in enumerate(self.parts):
                distance = np.full(len(ids), np.inf)
                model.self_ranges(values, self.body_rays[ids], distance)
                ranges[i, ids] = distance
            laser = self.world_sensor(t, self.robot.mount)
            _, ranges[-1, ids], face = self.room.rays(laser, self.rays[ids])
            labels[ids] = np.where(face == 4, "floor", self.scene_labels[face//6])

        def returns(distance, category, valid):
            ids = np.flatnonzero(valid & (distance >= _NEAR) & (distance <= _FAR))
            return Returns((self.rays[ids]*distance[ids, None]).astype(np.float32),
                           category[ids], offsets[ids] if rolling else None, ids)

        # A near hit still occludes farther points even below minimum range.
        nearest = ranges.min(axis=0)
        winner = ranges.argmin(axis=0)
        own = winner < len(_SELF)
        labels[own] = np.array(_SELF)[winner[own]]
        visible = returns(nearest, labels, np.isfinite(nearest))

        # Counterfactual only. The housing can hide most of the upper arm.
        # Retain one otherwise visible arm/tool hit behind the chassis on
        # those rays. Do not count these samples as actual sensor coverage.
        arm_ranges = ranges[2:-1]
        distal = arm_ranges.min(axis=0)
        names = np.array(_SELF[2:])[arm_ranges.argmin(axis=0)]
        hidden = returns(distal, names, (nearest < distal) & (distal < ranges[-1]))
        return {"visible": visible, "occluded_arm": hidden}


def _samples(stamp):
    # Independent joint clock at 50 Hz with a 3 ms phase shift, bracketing
    # all point times. Stale samples never bracket any of the observations.
    return {name: [(t, arm(t)) for t in times] for name, times in (
        ("matched", stamp + np.arange(-2, 3)*.020 + .003),
        ("missing", ()),
        ("stale", (stamp-.12, stamp-.10)),
    )}


def _measure(mask, rig, cloud, stamp, samples):
    start = perf_counter_ns()
    keep = mask.lidar_mask(cloud.xyz, rig.robot.mount, stamp, offsets=cloud.offsets, samples=samples)
    elapsed_ms = (perf_counter_ns()-start)*1e-6
    return {"mask_ms": elapsed_ms, "counts": _counts(cloud.labels, keep, _SELF)}


def _counts(labels, keep, self_labels):
    if keep.dtype != np.bool_ or keep.shape != labels.shape:
        raise ValueError("invalid per-observation mask")
    counts = {}
    for name in self_labels + _SCENE:
        group = labels == name
        counts[name] = [int(group.sum()), int((group & keep).sum())]
    if sum(total for total, _ in counts.values()) != keep.size:
        raise ValueError("unclassified reference return")
    return counts


def _summary(rows, self_labels=_SELF):
    def counts(names):
        total, kept = np.sum([row["counts"][k] for row in rows for k in names], axis=0)
        return dict(total=int(total), kept=int(kept), removed=int(total-kept))

    result = dict(by_label={k: counts((k,)) for k in self_labels + _SCENE},
                  self_returns=counts(self_labels), world_returns=counts(_SCENE))
    if "mask_ms" in rows[0]:
        times = [r["mask_ms"] for r in rows]
        p50, p99 = np.percentile(times, [50, 99])
        result.update(mask_ms=dict(p50=float(p50), p99=float(p99), max=max(times)))
    return result


def _camera_study(mask, rig):
    blank = np.zeros((*_SHAPE, 3), dtype=np.uint8)
    eyes = {"left": [], "right": []}
    digest = hashlib.sha256(_K.tobytes())
    for seq, stamp in enumerate(_TIMES, 1):
        q = arm(stamp)
        digest.update(q.tobytes())
        frame = Observation(seq, stamp, q, blank, _K, right_bgr=blank)
        result = mask.apply(frame, T_BL=None, baseline_m=_BASELINE)
        for name, keep in zip(eyes, (result.valid_mask, result.right_valid_mask)):
            labels = rig.eye_labels(stamp, right=name == "right")
            digest.update(labels.tobytes())
            eyes[name].append(dict(stamp=stamp, counts=_counts(labels, keep, _OPTICAL)))
    return dict(scope="synthetic wide rectified pinhole, URDF nearest surfaces, camera shell excluded",
                shape=_SHAPE, K=_K.tolist(), baseline_m=_BASELINE, mask_model=mask.model,
                counts="pixels, each frame pair is [total, kept]", urdf_sha256=rig.urdf_sha256,
                input_sha256=digest.hexdigest(), frames=eyes,
                eyes={k: _summary(rows, _OPTICAL) for k, rows in eyes.items()})


def evaluate(data):
    from elesim_pilot.slam.self_filter import RobotFilter

    rig = Rig(data)
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json", rig.plate)
    mask = RobotFilter(wrist)
    rows, profiles = [], {}
    digest = hashlib.sha256(rig.robot.mount.astype("<f8").tobytes())
    digest.update(bytes.fromhex(wrist.digest))
    for profile in ("instant", "rolling"):
        cases = {}
        for stamp in _TIMES:
            histories = _samples(stamp)
            digest.update(np.asarray(stamp, dtype="<f8").tobytes())
            for name, samples in histories.items():
                digest.update(name.encode())
                digest.update(np.asarray([(t, *q) for t, q in samples], dtype="<f8").tobytes())
            for scope, cloud in rig.scan(stamp, rolling=profile == "rolling").items():
                for array in (cloud.xyz, cloud.labels, cloud.beam_ids, cloud.offsets):
                    if array is not None:
                        digest.update(array.tobytes())
                for name, history in histories.items():
                    result = _measure(mask, rig, cloud, stamp, history)
                    rows.append(dict(profile=profile, scope=scope, history=name, stamp=stamp,
                                     q=arm(stamp).tolist(), **result))
                    cases.setdefault(scope, {}).setdefault(name, []).append(result)
        profiles[profile] = {scope: {k: _summary(v) for k, v in cases[scope].items()} for scope in cases}
    report = dict(scope="synthetic development only, Sim URDF collision surfaces, no hardware",
                  visible="first returns, including simulated echoes normally suppressed by Sim",
                  occluded_arm="counterfactual arm/tool returns hidden by the chassis, excluded from visible",
                  timing="lidar_mask only, including interpolation, excluding ray casts and scoring",
                  rolling="8 column groups, 5 ms apart, 50 Hz joint samples with +3 ms phase",
                  counts="frames.json pairs are [total, kept]", scans_per_profile=len(_TIMES),
                  body_from_lidar=rig.robot.mount.tolist(), input_sha256=digest.hexdigest(),
                  urdf_sha256=rig.urdf_sha256, wrist_digest=wrist.digest, mask_model=mask.model,
                  profiles=profiles)
    return report, rows, _camera_study(mask, rig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report, rows, camera = evaluate(args.data)
    for name, result in (("report", report), ("frames", rows), ("camera", camera)):
        (args.output/(name+".json")).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(report["input_sha256"])


if __name__ == "__main__":
    main()
