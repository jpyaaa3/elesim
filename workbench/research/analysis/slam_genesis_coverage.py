"""Evaluator-only room coverage for Genesis wrist policies.

Only room surfaces witnessed by the rendered left depth or an actual laser
return count. A closer depth (including the arm) blocks the room behind it.
The cumulative intersection is an opportunity to texture LiDAR geometry.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from elesim_pilot.slam.recording import read_recording
from .slam_scan_score import _Coverage, _PITCH, _Surfaces, _document, _tracking
from .slam_score import _TRUTH, _load, _poses


def _camera_hits(grid, camera, K, depth):
    """Intersect unnormalised optical rays, so the ray parameter is metric Z."""
    lo, hi = grid.boxes[0]
    origin = camera[:3, 3]
    if not np.all((lo < origin) & (origin < hi)):
        raise ValueError("camera outside room enclosure")
    hits = np.zeros(len(grid.area), dtype=bool)
    pixels = depth.ravel()
    counts = dict(pixels=len(pixels), missing=0, nearer=0, farther=0, matched=0)
    for start in range(0, len(pixels), 65536):
        block = pixels[start:start+65536]
        indices = np.flatnonzero(block > 0)
        counts["missing"] += len(block) - len(indices)
        if not len(indices):
            continue
        y, x = np.divmod(indices + start, depth.shape[1])
        rays = np.column_stack(((x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones(len(x))))
        direction = rays @ camera[:3, :3].T
        span = np.where(direction > 0, hi - origin, lo - origin)
        exits = np.divide(span, direction, out=np.full_like(span, np.inf),
                          where=np.abs(direction) > 1e-12)
        z = exits.min(axis=1)
        # Allow integer-mm depth rounding and the thin painted layer on the wall.
        tolerance = .005 + .0025*z
        residual = block[indices] - z
        agrees = np.abs(residual) <= tolerance
        counts["nearer"] += int(np.count_nonzero(residual < -tolerance))
        counts["farther"] += int(np.count_nonzero(residual > tolerance))
        counts["matched"] += int(np.count_nonzero(agrees))
        if agrees.any():
            hits[grid._indices(camera, rays[agrees], lidar=False)] = True
    return hits, counts


def score(root: Path, result: Path) -> dict:
    """Score a complete fixed-body trial and the subset retained by its replay."""
    root, result = Path(root), Path(result)
    metadata, frames = read_recording(root / "sensors")
    labels = root / "evaluation"
    params = _document(labels / "parameters.json")
    count = metadata["count"]
    if (params["case"] != "S02" or params["sensors"] != metadata["sha256"]
            or params["count"] != count or not 2 <= count <= 5000
            or params["sample_hz"] != 4 or metadata["T_BL"] is None):
        raise ValueError("expected a matching 4 Hz Genesis S02 trial")
    truth_file = labels / "truth.npz"
    truth = _load(truth_file, _TRUTH | {"K", "image_shape"})
    if truth["boxes"].shape != (1, 2, 3):
        raise ValueError("expected one room enclosure")
    cameras, bodies = (_poses(truth[k], count) for k in ("cameras", "bodies"))
    grid = _Surfaces(truth["boxes"])
    tracking, accepted = _tracking(truth_file, result, metadata["sha256"])
    # The generic trajectory scorer also computes ideal camera frustum coverage
    # without the robot. Never report that as measured coverage here.
    surface = tracking.pop("surface")
    tracking["point_to_room"] = {k: surface[k] for k in ("points", "rmse_m", "p50_m", "p95_m")}
    rays = _load(result / "rays.npz", {"origins", "timestamps"})
    if (tracking["mode"] not in ("lidar", "rgbd", "stereo", "fixed")
            or rays["origins"].shape != (surface["points"], 3)):
        raise ValueError("inconsistent replay observations")
    raw, tracked = _Coverage(grid.area), _Coverage(grid.area)
    diagnostics = Counter()
    stamps, joints, timeline = [], [], []
    images, lasers = sha256(), sha256()
    for i, frame in enumerate(frames):
        if (frame.seq != i or frame.depth_m is None or frame.lidar is None
                or frame.point_time_s is not None or frame.lidar_stamp not in (None, frame.stamp)
                or frame.image_stamp not in (None, frame.stamp)
                or not np.array_equal(frame.K, truth["K"])
                or not np.array_equal(frame.depth_m.shape, truth["image_shape"])):
            raise ValueError("expected simultaneous measured depth and LiDAR with shared optics")
        stamps.append(frame.stamp)
        joints.append(frame.q)
        images.update(frame.bgr)
        lasers.update(frame.lidar)
        view, counts = _camera_hits(grid, cameras[i], frame.K, frame.depth_m)
        diagnostics.update(counts)
        scan = grid.hits(bodies[i] @ metadata["T_BL"], frame.lidar, lidar=True)
        entry = raw.update(view, scan)
        if i in accepted:
            tracked.update(view, scan)
        timeline.append(dict(seq=i, elapsed_s=frame.stamp-stamps[0], tracked=i in accepted,
                             depth=counts, lidar_returns=len(frame.lidar), **entry))
    if (not np.allclose(np.diff(stamps), 1/params["sample_hz"], atol=1e-6, rtol=0.)
            or not np.array_equal(rays["timestamps"], np.asarray(stamps)[sorted(accepted)])):
        raise ValueError("inconsistent capture clock or replay timestamps")
    duration = stamps[-1] - stamps[0]
    return dict(
        schema_version=1, mode=tracking["mode"], sensor_digest=metadata["sha256"],
        images_sha256=images.hexdigest(), lidar_sha256=lasers.hexdigest(),
        frames=count, duration_s=duration, sample_pitch_m=_PITCH,
        arm_travel_m_rad=np.abs(np.diff(joints, axis=0)).sum(axis=0).tolist(),
        camera_path_m=float(np.linalg.norm(np.diff(cameras[:, :3, 3], axis=0), axis=1).sum()),
        body_path_m=float(np.linalg.norm(np.diff(bodies[:, :3, 3], axis=0), axis=1).sum()),
        depth=dict(**diagnostics, tolerance="abs(measured Z - first room Z) <= 0.005 m + 0.0025 Z"),
        scope="Measured room cells. Gain from first included frame over full trial duration.",
        texture="Intersection of cumulative camera and laser cells, even across frames.",
        redundancy="One minus union area divided by summed per-frame distinct cell area.",
        raw=raw.summary(duration), tracked_opportunity=tracked.summary(duration),
        tracking=tracking, timeline=timeline)
