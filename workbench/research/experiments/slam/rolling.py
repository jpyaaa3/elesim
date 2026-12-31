"""Blind LiDAR replay with and without the times of the same moving rays.

Run python3 -m workbench.research.experiments.slam.rolling OUTPUT. The default
is a circular arc. --accelerated varies speed and reverses the turn direction.
Only the evaluator reads ray truth.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.replay import replay
from workbench.research.analysis.slam_score import _distance, _trajectory

from .perturb_rooms import LASER, PLATE
from .room import Room


HZ = 10
SPEED = .45
YAW_RATE = .50
TURN_HZ = 1.25
PEAK_YAW_RATE = 1.1
# Amplitude (m/s), frequency (Hz), phase (rad) of prescribed velocity changes.
SPEED_TERMS = ((.21, 1.9, .8), (.10, 3.7, -1.3))
RANGE_SIGMA = .003
CONDITIONS = ("untimed", "timed")


def _write(path, payload):
    with path.open("x") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")


def _body(times, *, accelerated=False):
    """Closed-form world poses at scan references or arbitrary beam times."""
    t = np.asarray(times)
    if accelerated:
        # Body yaw oscillates independently of travel along world X. Integrate
        # sinusoidal speed perturbations exactly, also between scan references.
        w = 2*np.pi*TURN_HZ
        yaw = PEAK_YAW_RATE/w * np.sin(w*t)
        x = SPEED*t
        for amplitude, hz, phase in SPEED_TERMS:
            frequency = 2*np.pi*hz
            x += amplitude/frequency * (np.cos(phase)-np.cos(frequency*t+phase))
    else:
        yaw = YAW_RATE*t
    c, s = np.cos(yaw), np.sin(yaw)
    poses = np.repeat(np.eye(4)[None], len(yaw), axis=0)
    poses[:, 0, 0], poses[:, 0, 1] = c, -s
    poses[:, 1, 0], poses[:, 1, 1] = s, c
    if accelerated:
        poses[:, 0, 3] = x
    else:
        poses[:, 0, 3] = SPEED/YAW_RATE*s
        poses[:, 1, 3] = SPEED/YAW_RATE*(1-c)
    return poses


def _beams():
    # A column is fired ring by ring. Every return has its own time, measured
    # from the middle of a 100 ms sweep. This is a synthetic timing pattern.
    pitch = np.tile(np.linspace(-.62, .8, 32), 180)
    phase = (np.arange(len(pitch))+.5)/len(pitch)
    yaw = 2*np.pi*(phase-.5)
    rays = np.column_stack((np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), np.sin(pitch)))
    return rays, (phase-.5)/HZ


def _scan(boxes, reference, directions, offsets, rng, *, accelerated=False):
    sensors = _body(reference+offsets, accelerated=accelerated) @ LASER
    origins = sensors[:, :3, 3]
    world = np.einsum("nij,nj->ni", sensors[:, :3, :3], directions)
    # Ray-box slab intersections with a different origin for every return.
    # Rays leave the enclosing room before hitting any surface beyond it.
    distance = np.full(len(origins), np.inf)
    reciprocal = 1./np.where(abs(world) < 1e-14, 1e-14, world)
    for i, (lo, hi) in enumerate(boxes):
        a, b = (lo-origins)*reciprocal, (hi-origins)*reciprocal
        near, far = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
        if not i:
            if np.any(near >= 0.) or np.any(far <= 0.):
                raise ValueError("beam origin outside room")
            distance = far
        else:
            if np.any((near <= 0.) & (far >= 0.)):
                raise ValueError("laser intersects furniture")
            distance = np.where((near > 0.) & (near <= far), np.minimum(distance, near), distance)
    hits = origins + distance[:, None]*world
    measured = distance + rng.normal(0., RANGE_SIGMA, len(distance))
    cloud = (measured[:, None]*directions).astype(np.float32)
    return cloud, origins, hits


def _cloud_digest(clouds):
    digest = hashlib.sha256()
    for cloud in clouds:
        digest.update(np.asarray(cloud, dtype="<f4").tobytes())
    return digest.hexdigest()


def generate(root, wrist, count, seed, *, accelerated=False):
    if type(count) is not int or not 3 <= count <= 31:
        raise ValueError("expected 3..31 rolling scans")
    boxes = Room(seed).boxes
    directions, offsets = _beams()
    rng = np.random.default_rng(seed)
    times = np.arange(count)/HZ
    frames, origins, hits = [], [], []
    for i, t in enumerate(times):
        raw, starts, ends = _scan(boxes, t, directions, offsets, rng, accelerated=accelerated)
        frames.append(Observation(i, 1.+t, lidar=raw, lidar_stamp=1.+t,
                                  deskewed=False, point_time_s=offsets))
        origins.append(starts)
        hits.append(ends)
    root.mkdir(parents=True, exist_ok=False)
    evaluation = root/"evaluation"
    evaluation.mkdir()
    sensors = {}
    for name in CONDITIONS:
        stream = frames if name == "timed" else (replace(f, point_time_s=None) for f in frames)
        meta = write_recording(root/name/"sensors", stream, source="synthetic-rolling",
                               boot=root.name, calibration=wrist.digest, baseline_m=None,
                               T_BL=LASER, lidar_calibration="analytic-rolling-v1")
        sensors[name] = meta["sha256"]
    np.savez(evaluation/"truth.npz", bodies=_body(times, accelerated=accelerated), boxes=boxes,
             origins=origins, hits=hits, offsets=offsets)
    params = dict(count=count, seed=seed, laser_origin_in_body_m=LASER[:3, 3].tolist(),
                  hz=HZ, speed_m_s=SPEED, yaw_rate_rad_s=YAW_RATE, radial_sigma_m=RANGE_SIGMA,
                  beams_per_scan=len(offsets), first_offset_s=float(offsets[0]),
                  last_offset_s=float(offsets[-1]), sensors=sensors,
                  cloud_sha256=_cloud_digest(f.lidar for f in frames))
    if accelerated:
        del params["speed_m_s"], params["yaw_rate_rad_s"]
        # The five reversals in a two-second trial lie at scan centers.
        reversals = np.flatnonzero(abs(np.cos(2*np.pi*TURN_HZ*times)) < 1e-10)
        params.update(profile="yaw_reversal", reversal_scans=reversals.tolist(),
                      world_x_velocity_bias_m_s=SPEED, velocity_sines_m_s_hz_rad=SPEED_TERMS,
                      yaw_rate_cosine_hz=TURN_HZ, peak_yaw_rate_rad_s=PEAK_YAW_RATE,
                      peak_yaw_acceleration_rad_s2=PEAK_YAW_RATE*2*np.pi*TURN_HZ)
    _write(evaluation/"parameters.json", params)


def _witnesses(raw_ranges, lengths):
    """Recover retained beam IDs without selecting the closest truth hit.

    A rigid transform of both endpoints preserves length. Voxel integration
    retains measured ray pairs but drops their indices. Exclude all ties at
    roundoff precision, reporting their count even if the origins coincide.
    """
    order = np.argsort(raw_ranges)
    raw = raw_ranges[order]
    lo = np.searchsorted(raw, lengths-1e-11)
    hi = np.searchsorted(raw, lengths+1e-11, side="right")
    if np.any(lo == hi):
        raise ValueError("exported ray length differs from every sensor return")
    unique = hi == lo+1
    ids = order[lo[unique]]
    if len(np.unique(ids)) != len(ids) or not len(ids):
        raise ValueError("missing or repeated unique beam witness")
    return unique, ids


def _stats(errors):
    return dict(samples=len(errors), p50_m=float(np.median(errors)),
                p95_m=float(np.percentile(errors, 95)), max_m=float(np.max(errors)))


def _local_error(measured, reference, estimates, truth):
    """Remove each scan's reference body pose to isolate within-sweep error."""
    def local(points, poses):
        return np.einsum("ni,nij->nj", points-poses[:, :3, 3], poses[:, :3, :3])

    return np.linalg.norm(local(measured, estimates)-local(reference, truth), axis=1)


def evaluate(root, name):
    case = root/name
    params = json.loads((root/"evaluation/parameters.json").read_text())
    meta, stream = read_recording(case/"sensors")
    result = case/"replay"
    report = json.loads((result/"report.json").read_text())
    if (report["sensor_digest"] != meta["sha256"] or meta["sha256"] != params["sensors"][name]
            or report["mode"] != "lidar" or params["count"] != meta["count"]):
        raise ValueError("inconsistent replay provenance")
    frames = list(stream)
    if _cloud_digest(f.lidar for f in frames) != params["cloud_sha256"]:
        raise ValueError("raw point arrays changed between conditions")
    with (np.load(root/"evaluation/truth.npz", allow_pickle=False) as truth,
          np.load(result/"estimate.npz", allow_pickle=False) as estimate,
          np.load(result/"rays.npz", allow_pickle=False) as rays):
        seq = estimate["seq"].astype(int)
        bodies = truth["bodies"]
        if (len(bodies) != len(frames) or len(seq) != report["tracked"] or not len(seq)
                or np.any(seq[1:] <= seq[:-1]) or len(estimate["cameras"]) or len(estimate["camera_seq"])
                or sorted(seq.tolist()+[i for i, _ in report["failed"]]) != list(range(len(frames)))
                or report.get("deskewed_scans", 0) != (len(seq) if name == "timed" else 0)):
            raise ValueError("incomplete frame accounting")
        expected_times = truth["offsets"] if name == "timed" else None
        for i, frame in enumerate(frames):
            if (frame.seq != i or frame.stamp != 1.+i/HZ or frame.deskewed is not False
                    or not np.array_equal(frame.point_time_s, expected_times)):
                raise ValueError("unexpected capture timing")
        poses = estimate["bodies"]
        gauge = bodies[seq[0]] @ np.linalg.inv(poses[0])
        body = _trajectory(bodies[seq], poses, gauge, seq, len(frames))
        points = estimate["points"] @ gauge[:3, :3].T + gauge[:3, 3]
        starts = rays["origins"] @ gauge[:3, :3].T + gauge[:3, 3]
        if (points.shape != starts.shape or len(points) != report["points"]
                or not np.array_equal(rays["timestamps"], [frames[i].stamp for i in seq])):
            raise ValueError("inconsistent replay rays")
        raw = np.concatenate([f.lidar for f in frames]).astype(float)
        keep, ids = _witnesses(np.linalg.norm(raw, axis=1), np.linalg.norm(points-starts, axis=1))
        scans = ids//params["beams_per_scan"]
        if not np.isin(scans, seq).all():
            raise ValueError("map contains untracked scans")
        origins = truth["origins"].reshape(-1, 3)[ids]
        hits = truth["hits"].reshape(-1, 3)[ids]
        origin_error = np.linalg.norm(starts[keep]-origins, axis=1)
        hit_error = np.linalg.norm(points[keep]-hits, axis=1)
        surface = _stats(_distance(points, truth["boxes"]))
        local = {}
        if "reversal_scans" in params:
            estimated = (gauge @ poses)[np.searchsorted(seq, scans)]
            local["local_origin"] = _local_error(starts[keep], origins, estimated, bodies[scans])
            local["local_hit"] = _local_error(points[keep], hits, estimated, bodies[scans])
    metrics = dict(tracked=len(seq), failed=report["failed"], body=body, surface=surface,
                   deskewed=report.get("deskewed_scans", 0), ambiguous_ranges=len(points)-len(ids),
                   origin=_stats(origin_error), hit=_stats(hit_error))
    return metrics, ids, dict(origin=origin_error, hit=hit_error, **local)


def common_body_scores(root):
    """Compare identical timestamps without resetting the original body gauges."""
    with np.load(root/"evaluation/truth.npz", allow_pickle=False) as truth:
        bodies = truth["bodies"]
    tracks = {}
    common = np.arange(len(bodies))
    for name in CONDITIONS:
        with np.load(root/name/"replay/estimate.npz", allow_pickle=False) as estimate:
            seq, poses = estimate["seq"].astype(int), estimate["bodies"]
            tracks[name] = (seq, poses, bodies[seq[0]] @ np.linalg.inv(poses[0]))
            common = np.intersect1d(common, seq)
    scores = dict(seq=common.tolist(), total=len(bodies))
    for name, (seq, poses, gauge) in tracks.items():
        scores[name] = _trajectory(bodies[common], poses[np.searchsorted(seq, common)],
                                   gauge, common, len(bodies))
    return scores


def run(root, data=Path("payload/data"), *, count=21, seed=17, accelerated=False):
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json",
                  PLATE)
    generate(root, wrist, count, seed, accelerated=accelerated)
    for name in CONDITIONS:
        replay(root/name/"sensors", root/name/"replay", wrist, "lidar")
    trials = [evaluate(root, name) for name in CONDITIONS]
    # Correction changes the first ray selected per voxel. Also compare exactly
    # the same retained beams across trials, without favoring either voxel set.
    common, left, right = np.intersect1d(trials[0][1], trials[1][1], assume_unique=True,
                                         return_indices=True)
    if not len(common):
        raise ValueError("no common measured rays")
    report = dict(parameters=json.loads((root/"evaluation/parameters.json").read_text()),
                  common_beams=len(common), scope="static room, synthetic rolling LiDAR, constant turn")
    if accelerated:
        report["scope"] = "static room, synthetic rolling LiDAR, variable speed and yaw reversal"
        _write(root/"common_body.json", common_body_scores(root))
        params = report["parameters"]
        reversal = np.isin(common//params["beams_per_scan"], params["reversal_scans"])
    for name, (metrics, _, errors), indices in zip(CONDITIONS, trials, (left, right)):
        paired = {k: v[indices] for k, v in errors.items()}
        metrics.update(common_origin=_stats(paired["origin"]), common_hit=_stats(paired["hit"]))
        if accelerated:
            for group, mask in (("at_reversal", reversal), ("between_reversals", ~reversal)):
                metrics[group] = {k: _stats(v[mask]) if mask.any() else None for k, v in paired.items()}
        report[name] = metrics
    _write(root/"summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--count", type=int, default=21)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--accelerated", action="store_true",
                        help="vary world X speed and oscillate yaw around the vertical axis")
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.data, count=args.count, seed=args.seed,
                         accelerated=args.accelerated), allow_nan=False))
