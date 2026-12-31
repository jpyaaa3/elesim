"""Score a finished Pilot LiDAR session against isolated Sim publication records.

Run python3 -m workbench.research.analysis.slam_step_poses --session SLAM_DIR
--truth truth.json --output NEW_DIR. No Sim import or estimator is required.
All trajectories share one rigid alignment fixed by the first mapped body.

Fixed-interval RPE uses 0.20 ± 0.01 Sim seconds and 0.050 ± 0.005 metres
of cumulative 3D ground-truth travel, independently for each trajectory.
Each reference start has at most one candidate per interval, the nearest
later sample within tolerance (inclusive, earliest tie, no interpolation).
Body candidates use the full published window. Wrist candidates use only
exactly paired exposures and optical poses from measured physical joints.
Only complete runs of mapped scans, and for wrist also consecutive camera
frames, contribute to RMSE. A gap can never contribute a scored motion.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.recording import read_recording
from .slam_score import _ESTIMATE, _load, _pose_errors, _poses, _rmse, _trajectory


def _vector(value, n):
    a = np.asarray(value)
    if a.shape != (n,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"expected {n} finite measured values")
    return a.astype(float)


def _transform(xyz, rotation):
    pose = np.eye(4)
    pose[:3, :3] = rotation.as_matrix()
    pose[:3, 3] = xyz
    return pose


def _body(sample):
    q = _vector(sample["root_quat_wxyz"], 4)
    if abs(q @ q - 1.) > .001:
        raise ValueError("invalid Sim root quaternion")
    return _transform(_vector(sample["root_pos"], 3), Rotation.from_quat(np.roll(q, -1)))


def _origin(joint):
    origin = joint.find("origin")
    xyz, rpy = (np.fromstring(origin.get(key, "0 0 0"), sep=" ") for key in ("xyz", "rpy"))
    return _transform(xyz, Rotation.from_euler("xyz", rpy))


class _Wrist:
    """Walk the installed URDF using the actual ten bend readings or two equal groups."""

    def __init__(self, data, names):
        path = data/"models/assemblies/zed-mini/robot.physics.urdf"
        self.urdf_sha256 = sha256(path.read_bytes()).hexdigest()
        tree = ET.parse(path)
        eye_bytes = (data/"calibration/cameras/zed_mini.hand_eye.json").read_bytes()
        eye = json.loads(eye_bytes)
        self.optical = _transform(eye["translation_m"], Rotation.from_quat(eye["quaternion_xyzw"]))
        self.lidar = _origin(tree.find("joint[@name='radar_joint']"))
        plate = _origin(tree.find("joint[@name='j_go2_base_arm_plate']"))
        digest = sha256(sha256((data/"models/arm/default.json").read_bytes()).digest())
        digest.update(eye_bytes)
        digest.update(plate.astype("<f8").tobytes())
        self.calibration = digest.hexdigest()
        if len(set(names)) != len(names):
            raise ValueError("duplicate measured joint names")
        self.size = len(names)
        chain = {j.find("child").get("link"): j for j in tree.findall("joint")}
        link = eye["parent_frame"]
        self.links = []
        while link != "base":
            joint = chain[link]
            kind = joint.get("type")
            axis = None if kind == "fixed" else np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            self.links.append((joint.get("name"), kind, _origin(joint), axis))
            link = joint.find("parent").get("link")
        self.links.reverse()
        self.indices = [names.index(name) for name, kind, *_ in self.links if kind != "fixed"]
        if len(self.indices) != 12:
            raise ValueError("expected slide, roll and ten physical bend joints")

    def _fk(self, values):
        pose = np.eye(4)
        joints = iter(values)
        for _, kind, parent, axis in self.links:
            pose = pose @ parent
            if kind == "prismatic":
                pose[:3, 3] += pose[:3, :3] @ (axis*next(joints))
            elif kind == "revolute":
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(axis*next(joints)).as_matrix()
        return pose @ self.optical

    def measured(self, sample):
        return self._fk(_vector(sample["robot_joint_positions"], self.size)[self.indices])

    def projected(self, q):
        return self._fk(np.repeat(_vector(q, 4), [1, 1, 5, 5]))


def _wire_stamp(value):
    # Reproduce the DDS sec/nanosec representation. Never pick a nearby pose.
    sec = int(value)
    return sec + int((value-sec)*1e9)/1e9


def _truth(raw, model, meta):
    if (any(raw[k] != meta[k] for k in ("source", "boot", "lidar_calibration", "T_BL"))
            or model.calibration != meta["calibration"]
            or not np.allclose(model.lidar, meta["T_BL"], atol=1e-10, rtol=0.)):
        raise ValueError("source, boot or calibration differs from recorded sensors")
    samples = raw["samples"]
    for key in ("seq", "sim_step", "sim_time_s", "capture_time_s"):
        values = _vector([s[key] for s in samples], len(samples))
        if (not len(values) or values[0] < 0. or np.any(np.diff(values) <= 0.)
                or (key in ("seq", "sim_step") and any(type(s[key]) is not int for s in samples))):
            raise ValueError(f"invalid or non-increasing truth {key}")
    cameras = {}
    for sample in [*samples, *raw.get("camera_samples", [])]:
        if sample["epoch"] != samples[0]["epoch"]:
            raise ValueError("simulation epoch changed")
        _body(sample)
        _vector(sample["arm_q"], 4)
        _vector(sample["robot_joint_positions"], model.size)
        stamp = _wire_stamp(sample["capture_time_s"])
        if stamp in cameras:
            if any(sample[k] != cameras[stamp][k] for k in
                   ("sim_time_s", "root_pos", "root_quat_wxyz", "robot_joint_positions", "arm_q")):
                raise ValueError("conflicting camera truth at same capture time")
        cameras[stamp] = sample
    return {s["seq"]: s for s in samples}, cameras


def _observations(stream, published):
    # Release image arrays as the recording iterator verifies their digests.
    frames = {}
    for frame in stream:
        s = published.get(frame.seq)
        clock = frame.capture_clock
        if (s is None or frame.lidar is None or clock is None or clock.clock_kind != "sim_wall"
                or clock.raw_s != s["capture_time_s"] or frame.stamp != _wire_stamp(clock.raw_s)
                or frame.lidar_stamp != frame.stamp):
            raise ValueError(f"unmatched LiDAR sequence or capture stamp: {frame.seq}")
        if (frame.q is None) != (frame.image_stamp is None):
            raise ValueError("expected one measured arm pose per paired wrist image")
        frames[frame.seq] = dict(q=frame.q, stamp=frame.stamp, image_seq=frame.image_seq,
                                 image_stamp=frame.image_stamp, points=len(frame.lidar),
                                 usable=len(frame.lidar) if frame.lidar_valid is None else int(frame.lidar_valid.sum()))
    return frames


def _coverage(ids, span):
    index = np.array(ids, dtype=int)
    return dict(count=len(ids), fraction=len(ids)/span,
                max_missing=int(np.diff(np.r_[-1, index, span]).max()-1))


def _motion(poses, times):
    xyz = poses[:, :3, 3]
    delta = xyz[-1]-xyz[0]
    forward = poses[:, :2, 0]
    yaw = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    return dict(duration_s=float(times[-1]-times[0]),
                path_m=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
                horizontal_path_m=float(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1).sum()),
                displacement_m=float(np.linalg.norm(delta)), horizontal_displacement_m=float(np.linalg.norm(delta[:2])),
                world_delta_m=delta.tolist(), vertical_span_m=float(np.ptp(xyz[:, 2])),
                yaw_change_deg=float(np.rad2deg(yaw[-1]-yaw[0])),
                yaw_span_deg=float(np.rad2deg(np.ptp(yaw))))


def _metrics(reference, raw, gauge, ids, span, rows, prefix):
    if not len(ids):
        return dict(samples=0)
    reference, raw = np.asarray(reference), np.asarray(raw)
    estimated = gauge @ raw
    trans, angle = _pose_errors(reference, estimated)
    metrics = _trajectory(reference, raw, gauge, np.asarray(ids), span,
                          heading_axis=0 if prefix == "body" else 2)
    metrics.update(samples=len(ids), p95_m=float(np.percentile(trans, 95)), max_m=float(trans.max()),
                   p95_deg=float(np.percentile(angle, 95)), max_deg=float(angle.max()),
                   last_m=float(trans[-1]), last_deg=float(angle[-1]))
    for i, key in enumerate(ids):
        row = rows[key]
        row[prefix+"_error_m"] = float(trans[i])
        row[prefix+"_error_deg"] = float(angle[i])
        for role, pose in (("truth", reference[i]), ("estimated", estimated[i])):
            q = Rotation.from_matrix(pose[:3, :3]).as_quat()
            for name, value in zip(("x", "y", "z", "qx", "qy", "qz", "qw"), [*pose[:3, 3], *q]):
                row[f"{prefix}_{role}_{name}"] = float(value)
    return metrics


def _motion_effects(reference, predicted, ids, times, rows):
    """Compare adjacent captures by actual movement, without joining gaps."""
    left = np.flatnonzero(np.diff(ids) == 1)
    if not len(left):
        return {}
    dt = np.diff(times)[left]
    motion, turn = _pose_errors(reference[left], reference[left+1])
    step = np.linalg.inv(reference[left]) @ reference[left+1]
    estimate = np.linalg.inv(predicted[left]) @ predicted[left+1]
    trans, angle = _pose_errors(step, estimate)
    for i, key in enumerate(ids[left+1]):
        rows[key].update(step_m=float(motion[i]), step_deg=float(turn[i]), sim_dt_s=float(dt[i]),
                         rpe_m=float(trans[i]), rpe_deg=float(angle[i]))
    result = {}
    for key, speed in (("linear_m_s", motion/dt), ("angular_deg_s", turn/dt)):
        median = float(np.median(speed))
        result[key] = dict(median=median)
        for group, keep in (("at_or_below", speed <= median), ("above", speed > median)):
            result[key][group] = dict(pairs=int(keep.sum()), rpe_rmse_m=_rmse(trans[keep]),
                                      rpe_rmse_deg=_rmse(angle[keep]))
    return result


def _intervals(reference, times, seq, predicted, mapped, *, images=None):
    """Count possible truth pairs before rejecting any missing intermediate poses."""
    n = len(seq)
    times = _vector(times, n)
    if n and (times[0] < 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("invalid or non-increasing Sim exposure time")
    truth = np.asarray(reference).reshape(n, 4, 4)
    estimate = np.asarray(predicted).reshape(len(mapped), 4, 4)
    lookup = np.full(n, -1, dtype=int)
    lookup[np.searchsorted(seq, mapped)] = np.arange(len(mapped))
    # A missing truth sample or image is a break even if both endpoints
    # have poses. The recording and truth already require increasing IDs.
    contiguous = np.diff(seq) == 1
    if images is not None:
        contiguous &= np.diff(images) == 1
    runs = np.cumsum(np.r_[False, ~contiguous])
    path = np.zeros(n)
    path[1:] = np.cumsum(np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1))

    def score(axis, target, tolerance, unit):
        # Bracket the target. Equal distances and stationary plateaus
        # resolve to the earliest observation, including at the tail.
        goal = axis + target
        hi = np.minimum(np.searchsorted(axis, goal), n-1)
        lo = np.maximum(hi-1, 0)
        eps = 1e-12
        pick = np.where(abs(axis[lo]-goal) <= abs(axis[hi]-goal)+eps, lo, hi)
        end = np.searchsorted(axis, axis[pick])
        start = np.flatnonzero(abs(axis[end]-goal) <= tolerance+eps)
        end = end[start]
        complete = ((runs[start] == runs[end]) & (lookup[start] >= 0)
                    & (lookup[end]-lookup[start] == end-start))
        i, j = start[complete], end[complete]
        expected = np.linalg.inv(truth[i]) @ truth[j]
        actual = np.linalg.inv(estimate[lookup[i]]) @ estimate[lookup[j]]
        trans, angle = _pose_errors(expected, actual)
        span = axis[j]-axis[i]
        return {"possible": len(start), "valid": len(i), "rmse_m": _rmse(trans), "rmse_deg": _rmse(angle),
                f"target_{unit}": target, f"tolerance_{unit}": tolerance,
                f"min_{unit}": float(span.min()) if len(i) else None,
                f"max_{unit}": float(span.max()) if len(i) else None}

    return dict(time=score(times, .20, .01, "s"), path=score(path, .05, .005, "m"))


def evaluate(session, truth, data=Path("payload/data")):
    if session.resolve() in truth.resolve().parents:
        raise ValueError("truth must stay outside the Pilot session")
    raw = json.loads(truth.read_text())
    model = _Wrist(data, raw["robot_joint_names"])
    meta, stream = read_recording(session/"sensors")
    published, exposures = _truth(raw, model, meta)
    frames = _observations(stream, published)
    summary = json.loads((session/"map/report.json").read_text())
    estimate = _load(session/"map/estimate.npz", _ESTIMATE, {"camera_seq"})
    seq = estimate["seq"]
    if (summary["sensor_digest"] != meta["sha256"] or summary["mode"] != "lidar"
            or summary["frames"] != len(frames) or summary["tracked"] != len(seq)
            or seq.ndim != 1 or seq.dtype.kind not in "ui" or not len(seq)
            or np.any(seq[1:] <= seq[:-1]) or not set(seq.tolist()) <= frames.keys()):
        raise ValueError("map and recording identity or sequence mismatch")
    seq = [int(k) for k in seq]
    image_nodes = [k for k in seq if frames[k]["q"] is not None]
    camera_seq = estimate.get("camera_seq", estimate["seq"])
    if camera_seq.dtype.kind not in "ui" or camera_seq.tolist() != image_nodes:
        raise ValueError("camera sequence differs from mapped observations")
    cameras = _poses(estimate["cameras"], len(image_nodes))
    predicted = _poses(estimate["bodies"], len(seq))
    reference = np.stack([_body(published[k]) for k in seq])
    gauge = reference[0] @ np.linalg.inv(predicted[0])
    first, last = min(frames), max(frames)
    span = last-first+1
    ids = np.array([k-first for k in seq])
    times = np.array([published[k]["sim_time_s"] for k in seq])
    rows = {}
    for i, k in enumerate(seq):
        frame = frames[k]
        s = published[k]
        rows[k-first] = dict(seq=k, sim_step=s["sim_step"], sim_time_s=s["sim_time_s"],
                             capture_time_s=s["capture_time_s"], points=frame["points"], usable=frame["usable"],
                             image_seq=frame["image_seq"], image_stamp=frame["image_stamp"])
    body = _metrics(reference, predicted, gauge, ids, span, rows, "body")
    effects = _motion_effects(reference, predicted, ids, times, rows)
    exact_ids, exact, exact_prediction, projected, skews = [], [], [], [], []
    for k, camera in zip(image_nodes, cameras, strict=True):
        frame = frames[k]
        image_stamp = frame["image_stamp"]
        skew = (image_stamp-frame["stamp"])*1000.
        skews.append(abs(skew))
        rows[k-first]["image_skew_ms"] = skew
        projected.append(_body(published[k]) @ model.projected(frame["q"]))
        sample = exposures.get(image_stamp)
        if sample is not None:
            if not np.allclose(frame["q"], sample["arm_q"], rtol=0., atol=1e-6):
                raise ValueError("camera arm pose differs at matching capture time")
            exact.append(_body(sample) @ model.measured(sample))
            exact_ids.append(k-first)
            exact_prediction.append(camera)
            rows[k-first]["image_sim_time_s"] = sample["sim_time_s"]
    camera_ids = [k-first for k in image_nodes]
    wrist = _metrics(exact, exact_prediction, gauge, exact_ids, span, rows, "wrist")
    nominal = _metrics(projected, cameras, gauge, camera_ids, span, rows, "nominal")
    window = [k for k in published if first <= k <= last]
    centers = np.stack([_body(published[k]) for k in window])
    arm = np.stack([published[k]["arm_q"] for k in window])
    window_times = np.array([published[k]["sim_time_s"] for k in window])
    motion = _motion(centers, window_times)
    motion.update(arm_span_m_rad=np.ptp(arm, axis=0).tolist(),
                  mapped_truth=_motion(reference, times), mapped_estimate=_motion(gauge @ predicted, times))
    coverage = dict(published=len(published), published_before=sum(k < first for k in published),
                    published_after=sum(k > last for k in published), in_window=len(window),
                    seq_span=span, recorded=_coverage([k-first for k in frames], span),
                    body=_coverage(ids, span), paired_camera=_coverage(camera_ids, span),
                    exact_camera=_coverage(exact_ids, span),
                    max_body_interval_sim_s=float(np.diff(times).max()) if len(times)>1 else None)
    intervals = dict(
        definition="Nearest later reference per start within inclusive tolerance, earliest tie. "
                   "Sim time and cumulative 3D truth travel. Body uses the published window, "
                   "wrist uses exact image exposures. Valid pairs require all intervening mapped "
                   "scans and, for wrist, consecutive exact images.",
        body=_intervals(centers, window_times, window, predicted, seq),
        wrist=_intervals(exact, [rows[i]["image_sim_time_s"] for i in exact_ids], exact_ids,
                         exact_prediction, exact_ids, images=[rows[i]["image_seq"] for i in exact_ids]))
    report = dict(source=meta["source"], boot=meta["boot"], sensor_digest=meta["sha256"],
                  truth_sha256=sha256(truth.read_bytes()).hexdigest(), urdf_sha256=model.urdf_sha256,
                  scope="Published synthetic scans from first through last recorded sequence",
                  anchor_seq=seq[0], world_from_map=gauge.tolist(),
                  exact_wrist="At image timestamp only, full measured URDF joints and nominal left hand-eye",
                  nominal_wrist="LiDAR-time body and observed four-axis arm with equal bend groups",
                  max_abs_image_skew_ms=max(skews, default=None), coverage=coverage, motion=motion,
                  body=body, wrist=wrist, wrist_at_scan_with_measured_q=nominal, motion_effects=effects,
                  interval_rpe=intervals)
    mapped = set(seq)
    coverage_rows = [dict(seq=k, sim_step=s["sim_step"], capture_time_s=s["capture_time_s"],
                          sim_time_s=s["sim_time_s"], in_window=first <= k <= last,
                          recorded=k in frames, mapped=k in mapped, camera_mapped=k-first in rows
                          and rows[k-first]["image_seq"] is not None, exact_camera=k-first in rows
                          and "wrist_error_m" in rows[k-first]) for k, s in published.items()]
    return report, list(rows.values()), coverage_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    args = parser.parse_args()
    if args.session.resolve() in args.output.resolve().parents:
        parser.error("scores must stay outside the Pilot session")
    report, rows, coverage = evaluate(args.session, args.truth, args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, records in (("nodes", rows), ("coverage", coverage)):
        fields = dict.fromkeys(k for row in records for k in row)
        with (args.output/(name+".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(records)
    (args.output/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
