"""Independent evaluator for the analytical SLAM room.

One world transform from the first matched body sample is shared by all
trajectories and the final map. No scale fit, trajectory fit or map ICP.
Tilt and relative heading are measured separately before that alignment.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from scipy.spatial import cKDTree


_TRUTH = {"bodies", "cameras", "boxes"}
_ESTIMATE = {"seq", "bodies", "cameras", "uncorrected_bodies", "points", "timings_s"}
_BUDGET = 256 * 1024**2


def _load(path, required, optional=frozenset()):
    """Check the NPY shapes against actual archive sizes before numpy allocates."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _BUDGET:
        raise ValueError("invalid or oversized evaluation archive")
    with zipfile.ZipFile(path) as archive:
        files = archive.infolist()
        names = {f.filename.removesuffix(".npy") for f in files}
        if (not required <= names <= required | optional or len(names) != len(files)
                or sum(f.file_size for f in files) > _BUDGET):
            raise ValueError("unknown fields, missing arrays or invalid evaluation size")
        for member in files:
            with archive.open(member) as stream:
                if not member.filename.endswith(".npy") or np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("expected NPY v1 arrays")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                if (dtype.kind not in "iuf" or len(shape) > 3 or any(d < 0 for d in shape)
                        or math.prod(shape) * dtype.itemsize + stream.tell() != member.file_size):
                    raise ValueError("invalid evaluation array")
    with np.load(path, allow_pickle=False) as archive:
        result = {name: archive[name] for name in names}
    if not all(np.isfinite(arr).all() for arr in result.values()):
        raise ValueError("nonfinite evaluation array")
    return result


def _poses(data, count):
    if data.shape != (count, 4, 4):
        raise ValueError("expected one 4x4 pose per sample")
    poses = np.asarray(data, dtype=float)
    rot = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3], [0., 0., 0., 1.], atol=1e-7, rtol=0.)
            or not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5, rtol=0.)
            or np.any(np.linalg.det(rot) <= 0)):
        raise ValueError("non-rigid pose in trajectory")
    return poses


def _pose_errors(reference, estimate):
    translation = np.linalg.norm(reference[:, :3, 3] - estimate[:, :3, 3], axis=1)
    relative = reference[:, :3, :3].transpose(0, 2, 1) @ estimate[:, :3, :3]
    cosine = (np.trace(relative, axis1=1, axis2=2) - 1) * .5
    rotation = np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))
    return translation, rotation


def _rmse(values):
    return float(np.sqrt(np.mean(values**2))) if len(values) else None


def _orientation(reference, raw, heading_axis, endpoint):
    """A full pose alignment would hide initial gravity disagreement.

    Compare world up expressed in each local frame. Heading uses body +X or
    optical +Z projected horizontally. Remove only the first matched heading
    offset, never re-anchor if that direction is effectively vertical.
    """
    up, estimate = reference[:, 2, :3], raw[:, 2, :3]
    tilt = np.degrees(np.arctan2(np.linalg.norm(np.cross(up, estimate), axis=1),
                                 np.sum(up * estimate, axis=1)))
    forward = reference[:, :2, heading_axis]
    predicted = raw[:, :2, heading_axis]
    valid = ((np.linalg.norm(forward, axis=1) > 1e-6)
             & (np.linalg.norm(predicted, axis=1) > 1e-6))
    if len(valid) and not valid[0]:
        valid[:] = False
    differences = (np.arctan2(predicted[valid, 1], predicted[valid, 0])
                   - np.arctan2(forward[valid, 1], forward[valid, 0]))
    differences -= differences[:1]
    yaw = np.abs(np.degrees(np.arctan2(np.sin(differences), np.cos(differences))))
    return dict(tilt_rmse_deg=_rmse(tilt),
                tilt_p95_deg=float(np.percentile(tilt, 95)) if len(tilt) else None,
                tilt_endpoint_deg=float(tilt[-1]) if endpoint else None,
                relative_yaw_samples=len(yaw), relative_yaw_rmse_deg=_rmse(yaw),
                relative_yaw_endpoint_deg=float(yaw[-1]) if endpoint and valid[-1] else None)


def _trajectory(reference, raw, gauge, seq, total, *, heading_axis=0):
    estimate = gauge @ raw
    # Dropped frames never become apparently ordinary one-step RPE samples.
    left = np.flatnonzero(np.diff(seq) == 1)
    def delta(poses):
        return np.linalg.inv(poses[left]) @ poses[left+1]

    trans, rot = _pose_errors(reference, estimate)
    step_trans, step_rot = _pose_errors(delta(reference), delta(estimate))
    endpoint = bool(len(seq) and seq[-1] == total - 1)
    return dict(ate_rmse_m=_rmse(trans), ate_rmse_deg=_rmse(rot),
                rpe_rmse_m=_rmse(step_trans), rpe_rmse_deg=_rmse(step_rot),
                rpe_pairs=len(left), endpoint_m=float(trans[-1]) if endpoint else None,
                endpoint_deg=float(rot[-1]) if endpoint else None,
                **_orientation(reference, raw, heading_axis, endpoint))


def _stationary(truth, bodies):
    if not len(bodies) or not np.allclose(truth, truth[0], atol=1e-8, rtol=0):
        return None
    trans, rot = _pose_errors(np.broadcast_to(bodies[0], bodies.shape), bodies)
    return dict(max_m=float(trans.max()), p95_m=float(np.percentile(trans, 95)),
                max_deg=float(rot.max()), p95_deg=float(np.percentile(rot, 95)))


def _interval_rpe(truth, estimated, lookup, start, end, path):
    # A strict, increasing index maps every intervening tick iff the two
    # timeline spans match. Keeping endpoints alone cannot bridge a loss.
    valid = (lookup[start] >= 0) & (lookup[end] - lookup[start] == end - start)
    i, j = start[valid], end[valid]
    distance = path[j] - path[i]
    reference = np.linalg.inv(truth[i]) @ truth[j]
    predicted = np.linalg.inv(estimated[lookup[i]]) @ estimated[lookup[j]]
    trans, rot = _pose_errors(reference, predicted)
    return dict(possible=len(start), valid=len(i), rmse_m=_rmse(trans), rmse_deg=_rmse(rot),
                min_path_m=float(distance.min()) if len(i) else None,
                max_path_m=float(distance.max()) if len(i) else None)


def pose_metrics(seq, truth, estimated, *, fps):
    """Evaluate raw or corrected poses against a complete, uniformly sampled trajectory.

    seq indexes the full truth array, one entry per estimated pose. Each truth
    tick can start a one-second window or a window ending at the first sampled
    crossing of 20 cm of truth path length. Report actual path bounds because
    the latter can overshoot. Neither truth nor dropped observations are interpolated.
    """
    if (isinstance(fps, (bool, np.bool_)) or not isinstance(fps, (int, float, np.integer, np.floating))
            or not np.isfinite(fps) or fps < 1 or not float(fps).is_integer()):
        raise ValueError("one-second RPE requires an integral sample rate")
    seq, truth, estimated = map(np.asarray, (seq, truth, estimated))
    if (truth.ndim != 3 or not 1 <= len(truth) <= 5000
            or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (truth, estimated))):
        raise ValueError("expected finite pose arrays and a complete truth trajectory")
    total = len(truth)
    if (seq.ndim != 1 or seq.dtype.kind not in "iu" or np.any(seq < 0) or np.any(seq >= total)
            or np.any(seq[1:] <= seq[:-1])):
        raise ValueError("expected increasing truth frame indices")
    seq = seq.astype(int)
    truth, estimated = _poses(truth, total), _poses(estimated, len(seq))
    lookup = np.full(total, -1, dtype=int)
    lookup[seq] = np.arange(len(seq))
    path = np.r_[0., np.cumsum(np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1))]
    ticks = min(int(fps), total)
    starts = np.arange(total - ticks)
    timed = _interval_rpe(truth, estimated, lookup, starts, starts + ticks, path)
    # A nanometre of tolerance avoids missing an exact crossing after summation.
    ends = np.searchsorted(path, path + .20 - 1e-9)
    starts = np.flatnonzero(ends < total)
    spaced = _interval_rpe(truth, estimated, lookup, starts, ends[starts], path)

    stationary = None
    if len(seq) >= 2 and np.allclose(truth, truth[0], atol=1e-8, rtol=0):
        actual = np.linalg.inv(truth[seq[0]]) @ truth[seq]
        predicted = np.linalg.inv(estimated[0]) @ estimated
        trans, rot = _pose_errors(actual, predicted)
        endpoints = seq[0] == 0 and seq[-1] == total - 1
        stationary = dict(first_seq=int(seq[0]), samples=len(seq),
                          max_m=float(trans.max()), p95_m=float(np.percentile(trans, 95)),
                          max_deg=float(rot.max()), p95_deg=float(np.percentile(rot, 95)),
                          residual_m=float(trans[-1]) if endpoints else None,
                          residual_deg=float(rot[-1]) if endpoints else None)
    return dict(rpe_1s=timed, rpe_20cm=spaced, stationary=stationary)


def _distance(points, boxes):
    """Nearest Euclidean distance to an AABB boundary, including near edges and corners."""
    out = np.full(len(points), np.inf)
    for start in range(0, len(points), 65536):
        batch = points[start:start+65536]
        best = out[start:start+len(batch)]
        for low, high in boxes:
            outside = np.maximum(low - batch, batch - high)
            interior = np.minimum(outside.max(axis=1), 0)
            distance = np.linalg.norm(np.maximum(outside, 0), axis=1) - interior
            np.minimum(best, distance, out=best)
    return out


def _samples(boxes, pitch):
    """Stratify each face in world metres, weighting partial cells by area."""
    samples, weights = [], []
    count = 0
    for low, high in boxes:
        for axis in range(3):
            u, v = (axis+1) % 3, (axis+2) % 3
            a, b = high[u]-low[u], high[v]-low[v]
            m, n = math.ceil(a/pitch), math.ceil(b/pitch)
            count += 2*m*n
            if count > 250_000:
                raise ValueError("reference sampling budget exceeded")
            x, y = np.indices((m, n)).reshape(2, -1)
            for coordinate in (low[axis], high[axis]):
                p = np.empty((m*n, 3))
                p[:, axis] = coordinate
                p[:, u] = low[u] + (x+.5)*a/m
                p[:, v] = low[v] + (y+.5)*b/n
                samples.append(p)
                weights.append(np.full(len(p), a*b/len(p)))
    return np.concatenate(samples), np.concatenate(weights)


def _visible(points, boxes, cameras, K, image_shape):
    """Union over all truth views, even when tracking lost frames or entire regions."""
    if (K.shape != (3, 3) or min(K[0, 0], K[1, 1]) <= 0
            or image_shape.shape != (2,) or min(image_shape) <= 0):
        raise ValueError("invalid truth camera model")
    h, w = image_shape
    seen = np.zeros(len(points), dtype=bool)
    for camera in cameras:
        origin = camera[:3, 3]
        indices = np.flatnonzero(~seen)
        directions = points[indices] - origin
        screen = (directions @ camera[:3, :3]) @ K.T
        u, v, z = screen.T
        in_view = ((z > 0) & (u >= -.5*z) & (u < (w-.5)*z)
                   & (v >= -.5*z) & (v < (h-.5)*z))
        indices = indices[in_view]
        if not len(indices):
            continue
        rays = directions[in_view]
        visible = np.ones(len(rays), dtype=bool)
        # Box zero encloses the room. Interior furniture blocks the segment
        # only when its near intersection precedes the sampled surface.
        for low, high in boxes[1:]:
            parallel = np.abs(rays) < 1e-12
            inverse = np.divide(1., rays, out=np.zeros_like(rays), where=~parallel)
            a, b = (low-origin)*inverse, (high-origin)*inverse
            near = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1)
            far = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
            miss = np.any(parallel & ((origin < low) | (origin > high)), axis=1)
            visible &= miss | (far < 0) | (far < near) | (near >= 1-1e-8)
        seen[indices[visible]] = True
    return seen


def _surface(truth, points):
    boxes = truth["boxes"].astype(float)
    if (boxes.ndim != 3 or boxes.shape[1:] != (2, 3) or not 1 <= len(boxes) <= 64
            or np.any(boxes[:, 1] <= boxes[:, 0])):
        raise ValueError("invalid evaluation boxes")
    distances = _distance(points, boxes)
    result = dict(points=len(points), rmse_m=_rmse(distances),
                  p50_m=float(np.median(distances)) if len(points) else None,
                  p95_m=float(np.percentile(distances, 95)) if len(points) else None)
    if "K" in truth and "image_shape" in truth:
        pitch = .05
        samples, weights = _samples(boxes, pitch)
        visible = _visible(samples, boxes, truth["cameras"], truth["K"], truth["image_shape"])
        area = weights[visible]
        result.update(camera_visible_m2=float(area.sum()), sample_pitch_m=pitch)
        if len(area):
            nearest = cKDTree(points).query(samples[visible])[0]
            for cm in (2, 5, 10):
                result[f"camera_coverage_{cm}cm"] = float(area[nearest <= cm/100].sum()/area.sum())
    return result


def score(truth_file, estimate_file) -> dict:
    """Measure metric errors without converting development data into acceptance gates."""
    truth = _load(truth_file, _TRUTH, {"K", "image_shape"})
    prediction = _load(estimate_file, _ESTIMATE, {"camera_seq"})
    total = len(truth["bodies"])
    if not 1 <= total <= 5000:
        raise ValueError("invalid truth length")
    seq = prediction["seq"]
    if (seq.ndim != 1 or seq.dtype.kind not in "iu" or np.any(seq >= total) or np.any(seq < 0)
            or np.any(seq[1:] <= seq[:-1])):
        raise ValueError("expected increasing truth frame indices")
    seq = seq.astype(int)
    camera_seq = prediction.get("camera_seq", seq)
    if (camera_seq.ndim != 1 or camera_seq.dtype.kind not in "iu"
            or np.any(camera_seq[1:] <= camera_seq[:-1])
            or np.any(camera_seq < 0) or np.any(camera_seq >= total)
            or not np.isin(camera_seq, seq).all()):
        raise ValueError("expected increasing camera indices within tracked body frames")
    camera_seq = camera_seq.astype(int)
    n = len(seq)
    timings = prediction["timings_s"]
    points = prediction["points"]
    if (timings.shape != (n,) or np.any(timings < 0) or points.ndim != 2
            or points.shape[1:] != (3,) or (not n and len(points))):
        raise ValueError("invalid timing or map samples")
    bodies = _poses(truth["bodies"], total)
    cameras = _poses(truth["cameras"], total)
    estimated = _poses(prediction["bodies"], n)
    gauge = bodies[seq[0]] @ np.linalg.inv(estimated[0]) if n else np.eye(4)
    aligned = gauge @ estimated
    points = points @ gauge[:3, :3].T + gauge[:3, 3]
    # A camera outage does not change the body gauge, the set of truth views
    # used for surface coverage, or turn nonconsecutive images into an RPE pair.
    camera = _trajectory(cameras[camera_seq], _poses(prediction["cameras"], len(camera_seq)),
                         gauge, camera_seq, total, heading_axis=2)
    if "camera_seq" in prediction:
        camera.update(tracked=len(camera_seq), coverage=len(camera_seq)/total,
                      first_seq=int(camera_seq[0]) if len(camera_seq) else None,
                      max_gap_frames=int(np.diff(np.r_[-1, camera_seq, total]).max()-1))
    return dict(
        schema_version=1, alignment="one initial body SE(3), metric scale unchanged",
        first_seq=int(seq[0]) if n else None, frames=total, tracked=n, coverage=n/total,
        max_gap_frames=int(np.diff(np.r_[-1, seq, total]).max()-1),
        body=_trajectory(bodies[seq], estimated, gauge, seq, total),
        camera=camera,
        uncorrected_body=_trajectory(
            bodies[seq], _poses(prediction["uncorrected_bodies"], n), gauge, seq, total),
        stationary=_stationary(bodies, aligned),
        latency_p50_s=float(np.median(timings)) if n else None,
        latency_p95_s=float(np.percentile(timings, 95)) if n else None,
        latency_max_s=float(timings.max()) if n else None,
        surface=_surface(truth, points),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth_file", type=Path)
    parser.add_argument("estimate_file", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    result = score(args.truth_file, args.estimate_file)
    document = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("x", encoding="utf-8") as output:
        output.write(document)
    print(document, end="")


if __name__ == "__main__":
    main()
