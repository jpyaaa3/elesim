"""Offline, evaluator-only view coverage for synthetic scan policies.

python3 -m workbench.research.analysis.slam_scan_score POLICY OUTPUT.json [--replay RESULT]

Each recorded left pixel contributes a ray. No wrist depth is used. A surface
cell hit by one or more pixels is an opportunity to observe color, not proof of
a successful texture bake. LiDAR uses the actual body-mounted returns. Sampling
area depends on the grid pitch, so paired experiments share one reference grid.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from elesim_pilot.slam.recording import read_recording
from .slam_score import _ESTIMATE, _TRUTH, _load, _poses, score as score_replay


_PITCH = .05


class _Surfaces:
    """Equal subdivisions of each face of an enclosing box and solid obstacles."""

    def __init__(self, boxes):
        boxes = np.asarray(boxes, float)
        if (boxes.ndim != 3 or boxes.shape[1:] != (2, 3) or not 1 <= len(boxes) <= 64
                or np.any(boxes[:, 1] <= boxes[:, 0]) or np.max(np.abs(boxes)) > 1e3):
            raise ValueError("invalid reference geometry")
        self.boxes = boxes
        span = boxes[:, 1] - boxes[:, 0]
        self.shape = np.ceil(span / _PITCH).astype(int)
        self.size = span / self.shape
        # Keep opposite sides and intersecting objects in distinct grids.
        count = np.roll(self.shape, 1, axis=1) * np.roll(self.shape, -1, axis=1)
        if 2 * count.sum() > 250_000:
            raise ValueError("reference grid budget exceeded")
        area = np.roll(self.size, 1, axis=1) * np.roll(self.size, -1, axis=1)
        self.area = np.repeat(area.ravel(), 2 * count.ravel())
        self.offset = np.cumsum(np.r_[0, np.repeat(count, 2)])

    def hits(self, pose, local, *, lidar=False):
        """First surface along each pixel ray or verified ideal laser return."""
        occupied = np.zeros(len(self.area), bool)
        for start in range(0, len(local), 100_000):
            index = self._indices(pose, local[start:start + 100_000], lidar)
            occupied[index] = True
        return occupied

    def _indices(self, pose, local, lidar):
        origin = pose[:3, 3]
        direction = local @ pose[:3, :3].T
        parallel = np.abs(direction) < 1e-12
        inv = np.divide(1., direction, where=~parallel, out=np.zeros_like(direction))
        best = np.full(len(local), np.inf)
        face = np.full(len(local), -1)
        rows = np.arange(len(local))
        for i, (lo, hi) in enumerate(self.boxes):
            # Rays leave the enclosure and enter the closest solid object.
            if bool(np.all((lo < origin) & (origin < hi))) != (i == 0):
                raise ValueError("sensor outside enclosure or inside an obstacle")
            a, b = (lo - origin) * inv, (hi - origin) * inv
            near = np.where(parallel, -np.inf, np.minimum(a, b))
            far = np.where(parallel, np.inf, np.maximum(a, b))
            misses = np.any(parallel & ((origin < lo) | (origin > hi)), axis=1)
            axis = near.argmax(1) if i else far.argmin(1)
            t = (near if i else far)[rows, axis]
            valid = ~misses & (near.max(1) <= far.min(1)) & (t > 0) & (t < best)
            upper = (direction[rows, axis] > 0) if not i else (direction[rows, axis] < 0)
            best[valid] = t[valid]
            face[valid] = 6 * i + 2 * axis[valid] + upper[valid]
        if (face < 0).any():
            raise ValueError("invalid reference ray")
        if lidar and np.any(np.abs(best - 1.) * np.linalg.norm(local, axis=1) > 2e-5):
            raise ValueError("expected ideal first-return LiDAR in the reference scene")
        points = origin + direction * (1. if lidar else best[:, None])
        box = face // 6
        cell = np.floor((points - self.boxes[box, 0]) / self.size[box]).astype(int)
        cell = np.clip(cell, 0, self.shape[box] - 1)
        u, v = (face // 2 + 1) % 3, (face // 2 + 2) % 3
        return self.offset[face] + cell[rows, u] * self.shape[box, v] + cell[rows, v]


class _Coverage:
    def __init__(self, area):
        self.area = area
        self.camera = np.zeros(len(area), int)
        self.lidar = np.zeros(len(area), int)
        self.first = None

    def update(self, camera, lidar):
        added = {}
        for key, counts, hits in (("camera", self.camera, camera), ("lidar", self.lidar, lidar)):
            added[key] = float(self.area[hits & (counts == 0)].sum())
            counts += hits
        overlap = float(self.area[(self.camera > 0) & (self.lidar > 0)].sum())
        if self.first is None:
            self.first = dict(**added, texture=overlap)
        return dict(new_camera_m2=added["camera"], new_lidar_m2=added["lidar"],
                    cumulative_texture_on_lidar_m2=overlap)

    def summary(self, duration):
        result = {}
        for key, counts in (("camera", self.camera), ("lidar", self.lidar),
                            ("texture", self.camera * (self.lidar > 0))):
            unique = float(self.area[counts > 0].sum())
            initial = self.first[key] if self.first else 0.
            gain = unique - initial
            data = dict(union_m2=unique, initial_m2=initial, gain_m2=gain,
                        gain_m2_per_s=gain / duration)
            if key == "texture":
                denominator = result["lidar"]["union_m2"]
                data["fraction_of_lidar"] = unique / denominator if denominator else None
                result["texture_on_lidar"] = data
            else:
                total = float(np.sum(self.area * counts))
                data.update(frame_sum_m2=total,
                            redundancy=max(0., 1. - unique / total) if total else None)
                result[key] = data
        return result


def _document(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 << 20:
        raise ValueError("invalid scan metadata")
    return json.loads(path.read_bytes())


def _tracking(truth, replay, digest):
    report = _document(replay / "report.json")
    if report["sensor_digest"] != digest:
        raise ValueError("replay belongs to a different recording")
    estimate = replay / "estimate.npz"
    metrics = score_replay(truth, estimate)
    if any(report[k] != metrics[k] for k in ("tracked", "frames")):
        raise ValueError("tracking count mismatch")
    data = _load(estimate, _ESTIMATE)
    metrics.update(mode=report["mode"], lost_frames=metrics["frames"] - metrics["tracked"],
                   tracking_s=float(data["timings_s"].sum()))
    return metrics, set(data["seq"].tolist())


def score(root, *, replay=None):
    """Read one completed synthetic policy, optionally paired with a blind replay."""
    root = Path(root)
    sensor, frames = read_recording(root / "sensors")
    params = _document(root / "evaluation" / "parameters.json")
    policy = _document(root / "policy.json")
    count = sensor["count"]
    if (sensor["source"] != "synthetic-room" or params["noise"] is not False
            or params["sensors"] != sensor["sha256"] or sensor["T_BL"] is None
            or policy["sensor_digest"] != sensor["sha256"] or policy["seed"] != params["seed"]
            or not 0 <= policy["planning_s"] < np.inf
            or not 2 <= count <= 5000 or count != params["count"] or count != policy["count"]):
        raise ValueError("expected a matched ideal synthetic recording")
    truth_file = root / "evaluation" / "truth.npz"
    ref = _load(truth_file, _TRUTH | {"K", "image_shape"})
    cameras = _poses(ref["cameras"], count)
    bodies = _poses(ref["bodies"], count)
    grid = _Surfaces(ref["boxes"])
    raw, tracked = _Coverage(grid.area), _Coverage(grid.area)
    metrics, accepted = (None, set()) if replay is None else _tracking(
        truth_file, Path(replay), sensor["sha256"])
    # Captures and rendering settings common to paired policies, excluding
    # the varied joint paths, optical poses and rendered image bytes.
    settings = {k: sensor[k] for k in ("calibration", "channels", "T_BL", "baseline_m")}
    settings.update({k: policy[k] for k in ("seed", "rates_m_rad_s", "settle_ticks", "home_m_rad")})
    paired = sha256(json.dumps(dict(**settings, pitch=_PITCH, count=count),
                               sort_keys=True, allow_nan=False).encode())
    for key in ("boxes", "bodies", "K", "image_shape"):
        paired.update(ref[key].tobytes())
    images, lasers = sha256(), sha256()
    stamps, joints, timeline, colors = [], [], [], set()
    previous_scan = None
    for i, frame in enumerate(frames):
        if (frame.seq != i or frame.lidar is None or frame.point_time_s is not None
                or frame.lidar_stamp not in (None, frame.stamp)
                or not np.array_equal(frame.K, ref["K"])
                or not np.array_equal(frame.bgr.shape[:2], ref["image_shape"])):
            raise ValueError("expected aligned frames with a shared camera model")
        stamps.append(frame.stamp)
        joints.append(frame.q)
        if i == 0:
            y, x = np.indices(frame.bgr.shape[:2])
            rays = np.stack((x, y, np.ones_like(x)), -1).reshape(-1, 3) @ np.linalg.inv(frame.K).T
        color = sha256(frame.bgr).digest()
        if not i:
            paired.update(color)
            paired.update(cameras[0].tobytes())
        colors.add(color)
        images.update(color)
        laser = sha256(frame.lidar).digest()
        lasers.update(laser)
        # Repeated static scans are counted at their real timestamps.
        if not i or not np.array_equal(cameras[i], cameras[i-1]):
            view = grid.hits(cameras[i], rays)
        elif color != previous_color:
            raise ValueError("inconsistent images for the same ideal pose")
        previous_color = color
        if laser != previous_scan or not np.array_equal(bodies[i], bodies[i-1]):
            scan = grid.hits(bodies[i] @ sensor["T_BL"], frame.lidar, lidar=True)
        previous_scan = laser
        entry = raw.update(view, scan)
        if i in accepted:
            tracked.update(view, scan)
        timeline.append(dict(seq=i, elapsed_s=frame.stamp - stamps[0],
                             tracked=None if metrics is None else i in accepted, **entry))
    duration = stamps[-1] - stamps[0]
    travel = np.abs(np.diff(joints, axis=0)).sum(axis=0)
    if (not np.isclose(policy["duration_s"], duration)
            or not np.allclose(travel, policy["arm_travel_m_rad"])
            or not np.allclose(joints[0], policy["home_m_rad"])
            or not np.allclose(np.diff(stamps) * policy["hz"], 1.)):
        raise ValueError("inconsistent policy time or arm travel")
    paired.update(np.asarray(stamps).tobytes())
    paired.update(joints[0].tobytes())
    return dict(
        schema_version=1, policy=policy["policy"], mode=policy["mode"], seed=params["seed"],
        frames=count, duration_s=duration, arm_travel_m_rad=travel.tolist(),
        planning_s=policy["planning_s"], manual_status=policy["manual_status"],
        sensor_digest=sensor["sha256"],
        paired_sha256=paired.hexdigest(), images_sha256=images.hexdigest(),
        unique_left_images=len(colors), lidar_sha256=lasers.hexdigest(),
        camera_path_m=float(np.linalg.norm(np.diff(cameras[:, :3, 3], axis=0), axis=1).sum()),
        body_path_m=float(np.linalg.norm(np.diff(bodies[:, :3, 3], axis=0), axis=1).sum()),
        sample_pitch_m=_PITCH,
        scope="synthetic reference cell footprints, ideal visibility, no texture bake or SLAM claim",
        texture="intersection of cumulative left-image and LiDAR footprints, even across frames",
        redundancy="one minus union area divided by summed per-frame distinct cell area",
        raw=raw.summary(duration), tracking=metrics,
        tracked_opportunity=tracked.summary(duration) if metrics is not None else None,
        timeline=timeline)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    inputs = [args.root / "sensors", args.root / "evaluation", args.replay]
    if any(p and args.output_json.resolve().is_relative_to(p.resolve()) for p in inputs):
        raise ValueError("score output overlaps inputs")
    result = score(args.root, replay=args.replay)
    document = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("x", encoding="utf-8") as stream:
        stream.write(document)


if __name__ == "__main__":
    main()
