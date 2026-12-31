"""Verify archived qualification captures and replay cells before scoring.

No fixture, registration, reconstruction or scoring is run here. A recorded
algorithm failure is evidence. Missing or contradictory evidence is an error.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.spatial import cKDTree

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import read_recording
from elesim_protocol.environment_artifact import EnvironmentArtifact
from elesim_protocol.scene_artifact import regular_file
from .slam_score import _load, _poses


_SENSORS = {"fixed": "rgbd", "rgbd": "rgbd", "stereo": "stereo",
            "6000": "lidar", "3072": "lidar", "1536": "lidar"}
_CHANNEL = {"rgbd": "depth_m", "stereo": "right_bgr", "lidar": "lidar"}
_BAKED = {"3072", "rgbd", "stereo"}
_K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
_LASER = np.eye(4)
_LASER[:3, 3] = (.29, 0., -.05)


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _json(path):
    def unique(pairs):
        result = dict(pairs)
        _check(len(result) == len(pairs), f"duplicate field in {path}")
        return result

    data = json.loads(regular_file(path, 8 << 20), object_pairs_hook=unique)
    _check(isinstance(data, dict), f"expected object in {path}")
    json.dumps(data, allow_nan=False)
    return data


def _digest(path):
    return sha256(regular_file(path, 64 << 20)).hexdigest()


def _recordings(root, spec, wrist):
    count = spec["count"]
    outage = spec["case"] == "S09"
    blocked = set(range(10, 26)) if outage else set()
    invalid = {mode: blocked | ({event} if outage else set())
               for mode, event in (("lidar", 4), ("stereo", 31), ("rgbd", 36))}
    meta, streams = {}, {}
    _check(set(spec["sensors"]) == set(_CHANNEL), "missing sensor projection")
    for mode, channel in _CHANNEL.items():
        m, streams[mode] = read_recording(root / mode)
        _check(m["sha256"] == spec["sensors"][mode] and m["count"] == count
               and m["source"] == "synthetic-qualification" and m["boot"] == "trial"
               and m["schema_version"] == 2 and m["calibration"] == wrist.digest
               and m["channels"] == sorted(["bgr", "up_body", channel])
               and m["baseline_m"] == (.063 if mode == "stereo" else None)
               and m["T_BL"] == (_LASER.tolist() if mode == "lidar" else None),
               f"wrong recording identity or channels for {mode}")
        meta[mode] = m

    # Read and authenticate every frame, even if no estimator tracked it.
    hashes = {mode: sha256() for mode in streams}
    joints = []
    for i, group in enumerate(zip(*streams.values(), strict=True)):
        for mode, f in zip(streams, group, strict=True):
            _check(f.seq == i and f.stamp == 1 + i / 15 and f.capture_clock is None
                   and f.bgr.shape == (240, 320, 3) and np.array_equal(f.K, _K)
                   and f.up_body is not None, f"{mode} shared metadata at seq {i}")
            missing = i in invalid[mode] and not (mode == "lidar" and i == 4)
            stale = outage and mode == "lidar" and i == 4
            _check((getattr(f, _CHANNEL[mode]) is None) == missing
                   and f.lidar_stamp == (f.stamp - .20 if stale else None)
                   and (f.lidar is None or len(f.lidar) > 0)
                   and (f.right_bgr is None or np.array_equal(f.right_K, _K)),
                   f"wrong outage or calibration for {mode} at seq {i}")
            for arr in (f.bgr, f.q, f.up_body, f.K, np.float64(f.stamp)):
                hashes[mode].update(arr.tobytes())
        joints.append(group[0].q)
    digests = {h.hexdigest() for h in hashes.values()}
    _check(len(digests) == 1, "RGB, q, up, intrinsics or clock differs across modes")
    return meta, joints, invalid, digests.pop()


def _pairs(pairs, n):
    _check(type(pairs) is list and all(type(p) is list and len(p) == 2
           and all(type(i) is int for i in p) and 0 <= p[0] < p[1] < n for p in pairs)
           and len(set(map(tuple, pairs))) == len(pairs), "invalid loop indices")
    return pairs


def _check_support(event, images, *, capacity):
    # ImageTracks follows at most 480 original corners (or projected returns).
    # Its spread test needs 24 inliers. More than half the residuals must be
    # below 2.5 px, so the reported median must also be strictly below it.
    _check(isinstance(event, dict) and type(event.get("images")) is int
           and event["images"] == images and type(event.get("landmarks")) is int
           and 24 <= event["landmarks"] <= capacity
           and _number(event.get("median_error_px")) and event["median_error_px"] < 2.5,
           "invalid recovery image support")


def _loops(report, row, raw):
    seq = row["accepted"]
    candidates = _pairs(report["loop_candidates"], len(seq))
    accepted = _pairs(report["accepted_loops"], len(seq))
    _check([p for p in candidates if p in accepted] == accepted, "unproposed loop")
    if raw:
        return
    _check(type(row["constraints"]) is list and type(row["recoveries"]) is list,
           "invalid loop records")
    recovered = {}
    for event in row["recoveries"]:
        end, previous, key = (event[k] for k in ("seq", "previous_seq", "keyframe_seq"))
        j, i = seq.index(end), seq.index(key)
        gap = (1 + end / 15) - (1 + previous / 15)
        _check(all(type(v) is int for v in (end, previous, key)) and end not in recovered
               and j > 0 and previous == seq[j-1] and gap > 1. and event["gap_s"] == gap
               and i <= j-3 and {a for a, b in candidates if b == j} == {j-1, i},
               "invalid recovery endpoints")
        # These qualification recordings have a left image at every tick,
        # including the first successful registration after the outage.
        _check_support(event, end-previous, capacity=480)
        if "reserved_support" in event:
            reserved = event["reserved_support"]
            _check_support(reserved, end-previous, capacity=240)
            # The retried visual fit partitions the original identities in
            # two. Both groups separately verify the same final transform.
            _check(row["variant"] in ("rgbd", "stereo")
                   and 24 <= event["landmarks"] - reserved["landmarks"] <= 240,
                   "invalid recovery landmark partition")
        recovered[end] = {previous, key}
    _check(report.get("recoveries", []) == row["recoveries"], "recovery mismatch")
    gaps = {b for a, b in zip(seq, seq[1:]) if (1 + b/15) - (1 + a/15) > 1.}
    _check(set(recovered) == (set() if row["variant"] == "fixed" else gaps), "unaccounted recovery gap")
    for (i, j), edge in zip(accepted, row["constraints"], strict=True):
        _check(edge["seq"] == [seq[i], seq[j]] and all(type(v) is int for v in edge["seq"])
               and edge["recovery"] is (seq[i] in recovered.get(seq[j], ())), "constraint endpoint mismatch")
        delta = np.asarray([edge["delta"]])
        _check(delta.dtype.kind in "fi", "invalid constraint")
        _poses(delta, 1)


def _map(directory, row, mode, mounts, raw, voxel_m):
    report = _json(directory / "report.json")
    seq, n = row["accepted"], row["tracked"]
    _check(report["mode"] == mode and report["sensor_digest"] == row["sensor_digest"]
           and report["frames"] == row["count"] and report["tracked"] == n
           and report["failed"] == row["failures"] and report["voxel_m"] == voxel_m
           and report["min_scans"] == 1 and report["heading_reference"] == "initial_body"
           and report.get("icp_points") == (int(row["variant"]) if mode == "lidar" else None)
           and not {"camera_nodes", "deskewed_scans"} & report.keys(), "replay summary mismatch")
    _check(all(type(report[k]) is int and report[k] >= 0
               for k in ("gravity_samples", "gravity_rejected", "tracked", "frames", "points"))
           and report["gravity_samples"] + report["gravity_rejected"] == (0 if mode == "fixed" else n)
           and report["level"] == ("gravity" if report["gravity_samples"] else "unverified"),
           "inconsistent vertical reference")
    _loops(report, row, raw)
    est = _load(directory / "estimate.npz",
                {"seq", "bodies", "cameras", "uncorrected_bodies", "points", "timings_s"})
    rays = _load(directory / "rays.npz", {"origins", "timestamps"})
    _check(est["seq"].dtype == np.uint64 and np.array_equal(est["seq"], seq)
           and all(a.dtype.kind == "f" for k, a in (*est.items(), *rays.items()) if k != "seq")
           and np.array_equal(rays["timestamps"], [1 + i / 15 for i in seq])
           and est["timings_s"].shape == (n,) and np.all(est["timings_s"] >= 0)
           and np.all(est["timings_s"] * 1000 <= np.asarray(row["push_ms"])[seq] + 1e-6),
           "replay sequence or timing mismatch")
    bodies, cameras, uncorrected = (_poses(est[k], n) for k in ("bodies", "cameras", "uncorrected_bodies"))
    _check(np.array_equal(bodies[0], uncorrected[0])
           and (not raw or np.array_equal(bodies, uncorrected))
           and (mode != "fixed" or np.all(bodies == np.eye(4)))
           and np.allclose(cameras, bodies @ mounts, atol=1e-10, rtol=0),
           "inconsistent body, raw or measured wrist trajectory")
    points, origins = est["points"], rays["origins"]
    _check(0 < report["points"] <= 500_000 and points.shape == origins.shape == (report["points"], 3),
           "invalid map and ray dimensions")
    centers = (bodies @ _LASER if mode == "lidar" else cameras)[:, :3, 3]
    _check(np.all(cKDTree(centers).query(origins)[0] < 1e-10), "ray without matching sensor origin")
    hashes = {name: _digest(directory / name) for name in ("estimate.npz", "rays.npz", "report.json")}
    return report, est, rays["timestamps"], hashes


def _bake(directory, export, meta, result):
    report, est, stamps, hashes = result
    baked = _json(directory / "report.json")
    _check(baked["input_sha256"] == hashes and baked["sensor_digest"] == meta["sha256"]
           and baked["mode"] == report["mode"] and baked["source"] == meta["source"]
           and baked["boot"] == meta["boot"] and baked["tracked"] == report["tracked"]
           and baked["points"] == report["points"] and baked["baked_seq"] == est["seq"].tolist()
           and baked["scene"] == "bundle/scene.json" and baked["heldout"] is None
           and baked["surface_voxel_m"] == .1 and baked["hold_out"] == 0 and baked["view_stride"] == 1
           and baked["world_from_map"] == np.eye(4).tolist() and baked["alignment"] == "configured-identity",
           "bake inputs or selection differ from replay")
    _check(export == {k: baked[k] for k in ("revision", "observed_area_m2", "surface_area_m2",
                                           "patches", "baked_seq")}, "cell export differs from bake")
    manifest = directory / "bundle" / "scene.json"
    artifact = EnvironmentArtifact.load(manifest)
    scene = _json(manifest)
    trajectory = _json(artifact.trajectory_file)
    _check(artifact.revision == baked["revision"] and artifact.sensor == baked["mode"]
           and artifact.calibration_id == meta["calibration"] and artifact.inspection_file is None
           and scene["world_from_map"] == baked["world_from_map"] and scene["alignment"] == baked["alignment"]
           and np.array_equal(trajectory["world_from_body"], est["bodies"])
           and np.array_equal(trajectory["world_from_camera"], est["cameras"])
           and np.array_equal(trajectory["timestamps"], stamps), "inconsistent exported revision or trajectory")
    return artifact.revision


def _variant(root, variant, case, meta, invalid, shared, joints, wrist, voxel_m):
    row = _json(root / "cell.json")
    # Older recordings always used .04 and recorded it only in each phase.
    _check(row.get("voxel_m", .04) == voxel_m, "wrong final map voxel")
    seq, failed, n = row["accepted"], row["failures"], meta["count"]
    _check(row["variant"] == variant and row["sensor_digest"] == meta["sha256"]
           and row["channels"] == meta["channels"] and row["shared_sha256"] == shared
           and row["count"] == n, "cell input mismatch")
    _check(type(row["tracked"]) is int and type(seq) is list and all(type(i) is int for i in seq)
           and seq == sorted(seq)
           and row["tracked"] == len(seq) and not invalid.intersection(seq)
           and type(failed) is list and all(type(i) is int and isinstance(reason, str) and reason.strip()
                                            for i, reason in failed)
           and [i for i, _ in failed] == sorted(set(range(n)) - set(seq))
           and len(failed) + len(seq) == n, "unaccounted or ineligible observation")
    _check(len(row["push_ms"]) == n and all(_number(v) for v in row["push_ms"])
           and all(_number(row[k]) for k in ("cpu_s", "total_s", "cpu_through_tracking_s", "peak_rss_kib")),
           "invalid cell measurements")
    bake = case in {"S07", "S10"} and variant in _BAKED
    phases = ["graph", "raw"] if seq and bake and case == "S07" else ["graph"]
    errors, exports = row["errors"], row["exports"]
    _check(type(errors) is dict and type(exports) is dict
           and (seq or errors == {"graph": "no tracked observations"})
           and set(errors) <= set(phases) and all(isinstance(v, str) and v.strip() for v in errors.values())
           and set(exports) <= (set(phases) if bake else set()) and not set(errors).intersection(exports),
           "unplanned export or error")
    mode = "fixed" if variant == "fixed" else _SENSORS[variant]
    mounts = np.asarray([wrist(joints[i]) for i in seq])
    summary = dict(tracked=len(seq), failed=len(failed), errors=errors, graph=None, raw=None)
    graph = None
    for phase in ("graph", "raw"):
        path, scene = root / phase, root / (phase + "-scene")
        _check(not path.is_symlink() and not scene.is_symlink()
               and scene.exists() == (phase in exports), "missing or undeclared bundle")
        if phase not in phases:
            _check(not path.exists(), "unexpected replay phase")
            continue
        if not path.exists():
            _check(phase in errors, "missing replay without a recorded failure")
            if phase == "graph":
                _check("constraints" not in row and "recoveries" not in row, "constraints without graph")
            continue
        _check(seq and (not bake or phase in exports or phase in errors)
               and (bake or phase not in errors), "missing export or contradictory replay status")
        result = _map(path, row, mode, mounts, phase == "raw", voxel_m)
        report, est, stamps, hashes = result
        if phase == "graph":
            graph = result
        elif graph is not None:
            base, before, times, _ = graph
            _check(all(np.array_equal(est[k], before[k]) for k in ("seq", "uncorrected_bodies", "timings_s"))
                   and np.array_equal(stamps, times) and report["loop_candidates"] == base["loop_candidates"]
                   and report["accepted_loops"] in ([], base["accepted_loops"])
                   and report.get("recoveries") == base.get("recoveries"), "raw differs from graph inputs")
        revision = _bake(scene, exports[phase], meta, result) if phase in exports else None
        summary[phase] = dict(points=report["points"], revision=revision, input_sha256=hashes)
    return summary


def verify_case(capture: Path, results: Path, variants: tuple[str, ...], *, lidar_voxel_m=.04):
    """Return the checked evidence for one capture and its variant directories."""
    _check(lidar_voxel_m in (.02, .04), "invalid LiDAR final map voxel")
    _check(variants and len(set(variants)) == len(variants) and set(variants) <= _SENSORS.keys(),
           "missing, duplicate or unsupported variant")
    labels = capture / "evaluation"
    try:
        spec = _json(labels / "parameters.json")
        case = spec["case"]
        _check(case in {f"S{i:02}" for i in range(1, 11)} and spec["fps"] == 15
               and type(spec["seed"]) is int and isinstance(spec["layout"], str) and spec["layout"]
               and type(spec["count"]) is int and 1 <= spec["count"] <= 5000
               and (case != "S09" or spec["count"] > 36)
               and _digest(labels / "truth.npz") == spec["truth_sha256"], "invalid capture or truth digest")
        views = labels / "views.npz"
        _check(not views.is_symlink() and views.exists() == ("views_sha256" in spec)
               and (not views.exists() or _digest(views) == spec["views_sha256"]), "reference view digest")
        plate = np.eye(4)
        plate[:3, 3] = (.315, 0., .087)
        wrist = Wrist(Path("payload/data/models/arm/default.json"),
                      Path("payload/data/calibration/cameras/zed_mini.hand_eye.json"), plate)
        meta, joints, invalid, shared = _recordings(capture, spec, wrist)
        cells = {}
        for variant in variants:
            sensor = _SENSORS[variant]
            cells[variant] = _variant(results / variant, variant, case, meta[sensor], invalid[sensor],
                                      shared, joints, wrist, lidar_voxel_m if sensor == "lidar" else .04)
        return dict(case=case, layout=spec["layout"], seed=spec["seed"], count=spec["count"],
                    shared_sha256=shared, sensors=spec["sensors"], variants=cells)
    except (KeyError, IndexError, TypeError, AttributeError, BadZipFile, OSError, OverflowError) as exc:
        raise ValueError(f"malformed qualification evidence for {capture}: {exc}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--variants", nargs="+", choices=_SENSORS, default=tuple(_SENSORS))
    parser.add_argument("--lidar-voxel-m", type=float, choices=(.02, .04), default=.04)
    args = parser.parse_args()
    print(json.dumps(verify_case(args.capture, args.results, tuple(args.variants),
                                 lidar_voxel_m=args.lidar_voxel_m), allow_nan=False))
