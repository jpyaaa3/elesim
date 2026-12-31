"""Paired development probe of fixed sparse Sim lidar and Pilot tracking.

The scene, joint motion and beam labels stay in the generator and evaluator.
Only the single-channel recording is passed to Pilot. The clock is simulated,
without Genesis dynamics, DDS, camera frames, physical sensors or pacing.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.replay import save_result
from elesim_pilot.slam.tracker import Tracker
from elesim_sim.simulation.lidar_geometry import LidarGeometry
from elesim_sim.vision.sim_camera.async_worker import (
    CameraRenderSpec, CameraStateSnapshot, movable_urdf_joint_names,
)
from workbench.research.analysis.slam_score import _distance, _pose_errors, pose_metrics


_PROFILES = {"dense25": (1, 25), "half25": (2, 25), "third25": (3, 25),
             "sparse25": (4, 25), "dense10": (1, 10)}
_ROUTES = ("straight", "turn")
_SIGMA, _DROP, _ICP = .008, .08, 3072
_ROOM = [[-1.9, -1.75, 0.], [2.75, 1.9, 2.10]]
# World axis-aligned targets. Leave a gap above the floor so its points
# cannot give credit for observing the lower edge of a missed obstacle.
_TARGETS = {
    "box80_near": [[1.39, -.04, .195], [1.51, .04, .355]],
    "post30": [[1.49, -.515, .10], [1.52, -.485, .58]],
    "box80_far": [[1.99, .54, .195], [2.11, .62, .355]],
}


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _scene(root, data):
    """Three targets, four walls, ceiling and Sim's own ground plane."""
    root.mkdir()
    vertices, faces = [], []
    for box_index, box in enumerate((_ROOM, *_TARGETS.values())):
        base = len(vertices) + 1
        vertices.extend(product(*zip(*box)))
        for axis, side in product((1, 2, 4), (0, 1)):
            if not box_index and axis == 1 and not side:
                continue
            a, b, c, d = [base+i for i in range(8) if bool(i & axis) == side]
            # Inward room faces, outward target faces.
            if (side != (axis == 2)) != (box_index == 0):
                b, c = c, b
            faces.extend(((a, b, c), (b, d, c)))
    mesh = root / "room.obj"
    mesh.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in vertices)
                    + "".join(f"f {a} {b} {c}\n" for a, b, c in faces))
    obj = dict(object_id="room", label="room and probes", role="obstacle", mesh_file=mesh.name,
               sha256=sha256(mesh.read_bytes()).hexdigest(), observed_points=len(vertices), predicted_points=0)
    manifest = root / "scene.json"
    _write(manifest, dict(schema_version=1, scene_id="sparsity", frame_id="world", units="m",
                          provenance={}, objects=[obj]))
    robot = str((data / "models/assemblies/zed-mini/robot.physics.urdf").absolute())
    return CameraRenderSpec(robot, (0., 0., .32), (0., 0., 0.), False, False, .01,
                            (0., 0., -9.81), 4, True, robot_joint_names=movable_urdf_joint_names(robot),
                            scene_manifest=str(manifest), scene_revision=sha256(manifest.read_bytes()).hexdigest())


def _pose(spec, route, tick, duration_s):
    u = tick / (100 * duration_s)
    t = np.pi*u
    body = np.eye(4)
    if route == "straight":
        body[:3, 3] = (.45*u, 0., .32)
    elif route == "turn":
        body[:3, 3] = (.29*u, .24*np.sin(t), .32+.012*np.sin(6*t))
        body[:3, :3] = Rotation.from_euler(
            "xyz", [.025*np.sin(4*t), .025*np.sin(6*t), .82*np.sin(2*t)]).as_matrix()
    else:
        raise ValueError("unknown motion")
    q = {name: .8 if "thigh" in name else -1.6 if "calf" in name else 0.
         for name in spec.robot_joint_names}
    q["j_plate_housing"] = -.13 + .035*np.sin(t)**2
    q["j_housing_wedge"] = .3*np.sin(2*t)
    for name in ("j_wedge_node0", *(f"j_node{i}_node{i+1}" for i in range(9))):
        q[name] = .095*np.sin(t)**2
    quat = Rotation.from_matrix(body[:3, :3]).as_quat()
    return body, CameraStateSnapshot(1, tick, tick/100, root_pos=tuple(body[:3, 3]),
                                     root_quat_wxyz=tuple(np.roll(quat, 1)),
                                     robot_joint_positions=tuple(q[name] for name in spec.robot_joint_names))


def _beams(points):
    """Decode the emitted directions before adding any noise."""
    x, y, z = points.astype(float).T
    column = (np.rint(np.arctan2(y, x)*90/np.pi).astype(int)+90) % 180
    pitch = np.arctan2(z, np.hypot(x, y))
    row = np.rint((pitch+.62)*31/1.42).astype(int)
    beam = row*180 + column
    if np.any((row < 0) | (row >= 32)) or np.any(np.diff(beam) <= 0):
        raise ValueError("unexpected beam pattern")
    return beam


def _sparse(ids, stride):
    row, col = np.divmod(ids, 180)
    return (col-row) % stride == 0


def _world(transform, points):
    return points @ transform[:3, :3].T + transform[:3, 3]


def _labels(points):
    # First-hit positions determine the target identity, before any perturbation.
    labels = np.zeros(len(points), dtype=np.uint8)
    for i, bounds in enumerate(_TARGETS.values(), 1):
        labels[_distance(points, [bounds]) < 3e-6] = i
    return labels


@dataclass(frozen=True)
class _Shot:
    tick: int
    body: np.ndarray
    points: np.ndarray
    ids: np.ndarray
    labels: np.ndarray
    masked: np.ndarray
    exposed: np.ndarray


def _capture(spec, geometry, route, duration_s, path):
    dense = geometry[1]
    _, initial = _pose(spec, route, 0, duration_s)
    shots = {name: [] for name in _PROFILES}
    ticks = sorted(set(range(0, 100*duration_s+1, 4)) | set(range(0, 100*duration_s+1, 10)))
    joints, bodies = [], []
    for tick in ticks:
        body, sample = _pose(spec, route, tick, duration_s)
        bodies.append(body)
        joints.append(sample.robot_joint_positions)
        points = dense.scan(sample)
        ids = _beams(points)
        labels = _labels(_world(body @ dense.body_from_lidar, points))
        # Hold only the arm at its initial value, at the identical body pose.
        held = dense.scan(replace(sample, robot_joint_positions=initial.robot_joint_positions))
        fixed = _beams(held)
        fixed_labels = _labels(_world(body @ dense.body_from_lidar, held))
        for name, (stride, hz) in _PROFILES.items():
            if tick % (100//hz):
                continue
            cloud, beams, kinds, baseline, objects = points, ids, labels, fixed, fixed_labels
            if stride > 1:
                subset = _sparse(ids, stride)
                cloud = geometry[stride].scan(sample)
                if cloud.tobytes() != points[subset].tobytes():
                    raise ValueError(f"{name} geometry differs on shared rays at tick {tick}")
                beams, kinds = ids[subset], labels[subset]
                held_subset = _sparse(fixed, stride)
                baseline, objects = fixed[held_subset], fixed_labels[held_subset]
            masked = objects[~np.isin(baseline, beams, assume_unique=True)]
            exposed = kinds[~np.isin(beams, baseline, assume_unique=True)]
            shots[name].append(_Shot(tick, body, cloud, beams, kinds, masked, exposed))
    np.savez(path / "trajectory.npz", ticks=ticks, bodies=bodies, joints=joints,
             joint_names=spec.robot_joint_names)
    return shots


def _measure(shot, seed):
    # Pair by physical clock and beam, including 10/25 Hz coincidences. No
    # dependence on the number of visible returns or order of the trials.
    rng = np.random.default_rng([seed, shot.tick])
    keep = rng.random(5760)[shot.ids] >= _DROP
    noise = rng.normal(0., _SIGMA, (5760, 3))[shot.ids[keep]]
    return (shot.points[keep] + noise).astype(np.float32), keep


def _estimate(sensors, output, wrist):
    """No access to scene labels, arm state, beam IDs, reference or clock schedule."""
    meta, stream = read_recording(sensors)
    if meta["channels"] != ["lidar"]:
        raise ValueError("expected LiDAR only")
    tracker = Tracker(wrist, meta, "lidar", icp_points=_ICP)
    for frame in stream:
        tracker.push(frame)
    if sorted(tracker.seq + [s for s, _ in tracker.failures]) != list(range(meta["count"])):
        raise ValueError("unaccounted observation")
    result = dict(tracked=len(tracker.seq), failures=tracker.failures, accepted=tracker.seq,
                  longest_loss_frames=int(np.diff([-1, *tracker.seq, meta["count"]]).max()-1),
                  endpoint_tracked=bool(tracker.seq and tracker.seq[-1] == meta["count"] - 1),
                  calibration=meta["lidar_calibration"], sensor_digest=meta["sha256"])
    if len(tracker.seq) < 2 or tracker.seq[0] != 0:
        return dict(result, error="no usable trajectory from the initial pose")
    try:
        report = save_result(tracker, sensors, output, meta)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(result, error=str(exc))
    return dict(result, loops=report["accepted_loops"], map_points=report["points"])


def _metrics(truth, seq, estimates, hz):
    delta, angle = _pose_errors(truth[seq], truth[0] @ estimates)
    return dict(ate_rmse_m=float(np.sqrt(np.mean(delta**2))), max_m=float(delta.max()),
                ate_rmse_deg=float(np.sqrt(np.mean(angle**2))), max_deg=float(angle.max()),
                endpoint_m=float(delta[-1]) if seq[-1] == len(truth) - 1 else None,
                **pose_metrics(seq, truth, estimates, fps=hz))


def _p95(samples):
    return float(np.percentile(samples, 95)) if len(samples) else None


def _reference(shots, mount):
    """Common dense 25 Hz witnesses. One measured sample per occupied cm cell."""
    result = {}
    for i, key in enumerate(_TARGETS, 1):
        points = np.vstack([_world(s.body @ mount, s.points[s.labels == i]) for s in shots])
        _, first = np.unique(np.floor(points/.01), axis=0, return_index=True)
        result[key] = points[first]
    return result


def _trial(root, name, shots, geometry, seed, wrist, reference):
    root.mkdir(parents=True)
    stride, hz = _PROFILES[name]
    sensors = root / "sensors"
    mount = geometry.body_from_lidar

    def observations():
        for seq, s in enumerate(shots):
            cloud, _ = _measure(s, seed)
            stamp = 1 + s.tick / 100
            yield Observation(seq, stamp, lidar=cloud, lidar_stamp=stamp, deskewed=True)

    write_recording(sensors, observations(), source="sim-sparsity", boot="development",
                    calibration=wrist.digest, baseline_m=None, T_BL=mount,
                    lidar_calibration=geometry.calibration_id)
    report = _estimate(sensors, root / "map", wrist)
    report.update(stride=stride, hz=hz, seed=seed, frames=len(shots), targets={})
    truth = np.stack([s.body for s in shots])
    predictions, tree = {}, None
    if "error" not in report:
        with np.load(root / "map/estimate.npz", allow_pickle=False) as data:
            seq = data["seq"].astype(int)
            if not np.array_equal(seq, report["accepted"]) or seq[0] != 0:
                raise ValueError("invalid initial gauge or pose sequence")
            report["raw"] = _metrics(truth, seq, data["uncorrected_bodies"], hz)
            report["graph"] = _metrics(truth, seq, data["bodies"], hz)
            predictions = dict(zip(seq, truth[0] @ data["bodies"], strict=True))
            world = _world(truth[0], data["points"])
            tree = cKDTree(world)
            report["surface_p95_m"] = _p95(_distance(world, [_ROOM, *_TARGETS.values()]))

    samples = []
    errors = {key: ([], []) for key in _TARGETS}
    for seq, s in enumerate(shots):
        measured, keep = _measure(s, seed)
        labels = s.labels[keep]
        obs = dict(tick=s.tick, clean=len(s.ids), kept=len(measured),
                   arm_masked=len(s.masked), arm_exposed=len(s.exposed), targets={})
        for i, (key, box) in enumerate(_TARGETS.items(), 1):
            target = measured[labels == i]
            obs["targets"][key] = dict(clean=int(np.sum(s.labels == i)), kept=len(target),
                                       arm_masked=int(np.sum(s.masked == i)),
                                       arm_exposed=int(np.sum(s.exposed == i)))
            raw, mapped = errors[key]
            raw.extend(_distance(_world(s.body @ mount, target), [box]))
            if seq in predictions:
                mapped.extend(_distance(_world(predictions[seq] @ mount, target), [box]))
        samples.append(obs)
    for field in ("clean", "kept", "arm_masked", "arm_exposed"):
        report[field] = sum(s[field] for s in samples)
    for key, points in reference.items():
        clean, kept = (np.array([s["targets"][key][k] for s in samples]) for k in ("clean", "kept"))
        raw, mapped = errors[key]
        result = dict(clean_hits=int(clean.sum()), clean_empty_frames=int(np.sum(clean == 0)),
                      kept_hits=len(raw), empty_frames=int(np.sum(kept == 0)),
                      arm_masked=sum(s["targets"][key]["arm_masked"] for s in samples),
                      arm_exposed=sum(s["targets"][key]["arm_exposed"] for s in samples),
                      below_10_frames=int(np.sum(kept < 10)), sensor_p95_m=_p95(raw),
                      tracked_hits=len(mapped), projected_p95_m=_p95(mapped), dense_witnesses=len(points))
        if tree is not None and len(points):
            distance = tree.query(points)[0]
            result.update(within_2cm=float(np.mean(distance <= .02)), within_5cm=float(np.mean(distance <= .05)))
        report["targets"][key] = result
    _write(root / "samples.json", samples)
    _write(root / "metrics.json", report)
    return report


def _paired(folder, profile):
    """Attribute additional visibility losses to the stride at the same 25 Hz."""
    dense, sparse = (json.loads((folder / name / "samples.json").read_text())
                     for name in ("dense25", profile))
    result = {}
    for key in _TARGETS:
        counts = []
        for a, b in zip(dense, sparse, strict=True):
            full, subset = (s["targets"][key]["kept"] for s in (a, b))
            if a["tick"] != b["tick"] or subset > full:
                raise ValueError("unpaired sparse sample")
            counts.append((full, subset))
        full, subset = np.array(counts).T
        result[key] = dict(dense_visible_frames=int(np.sum(full > 0)),
                           sparse_misses=int(np.sum((full > 0) & (subset == 0))),
                           dense_ge10_frames=int(np.sum(full >= 10)),
                           sparse_below10_when_dense_ge10=int(np.sum((full >= 10) & (subset < 10))))
    return result


def run(output, *, seeds=(17, 29, 41), duration_s=3, routes=_ROUTES, data=Path("payload/data")):
    if (not seeds or len(seeds) != len(set(seeds)) or any(type(s) is not int or s < 0 for s in seeds)
            or type(duration_s) is not int or not 1 <= duration_s <= 10
            or not routes or len(set(routes)) != len(routes) or not set(routes) <= set(_ROUTES)):
        raise ValueError("expected distinct seeds and routes, duration 1..10 seconds")
    output.mkdir(parents=True, exist_ok=False)
    spec = _scene(output / "scene", data)
    geometry = {stride: LidarGeometry(spec, stride=stride) for stride in range(1, 5)}
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    wrist = Wrist(data / "models/arm/default.json", data / "calibration/cameras/zed_mini.hand_eye.json", plate)
    summary = dict(scope="Synthetic instantaneous scans. Prescribed poses, no dynamics, DDS or physical timing.",
                   duration_s=duration_s, seeds=seeds, profiles=_PROFILES, icp_points=_ICP, targets_m=_TARGETS,
                   xyz_sigma_m=_SIGMA, return_drop_probability=_DROP, scene_revision=spec.scene_revision,
                   robot_sha256=sha256(Path(spec.urdf_path).read_bytes()).hexdigest(), trials={}, paired={})
    for route in routes:
        folder = output / route
        folder.mkdir()
        shots = _capture(spec, geometry, route, duration_s, folder)
        reference = _reference(shots["dense25"], geometry[1].body_from_lidar)
        for seed, name in product(seeds, _PROFILES):
            path = Path(route, str(seed), name)
            result = _trial(output / path, name, shots[name], geometry[_PROFILES[name][0]], seed, wrist, reference)
            summary["trials"][str(path)] = result
            print(path, result["tracked"], "/", result["frames"],
                  result.get("error", result.get("graph", {}).get("ate_rmse_m")), flush=True)
        for seed in seeds:
            prefix = f"{route}/{seed}"
            for name, (stride, hz) in _PROFILES.items():
                if stride > 1 and hz == 25:
                    summary["paired"][f"{prefix}/{name}"] = _paired(folder / str(seed), name)
            # The original r87 comparison used the route and seed alone for stride four.
            summary["paired"][prefix] = summary["paired"][f"{prefix}/sparse25"]
    _write(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 29, 41))
    parser.add_argument("--duration-s", type=int, default=3)
    parser.add_argument("--routes", nargs="+", choices=_ROUTES, default=_ROUTES)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    run(**vars(parser.parse_args()))
