"""S09 replay of a synthetic S06 drive with uninterrupted LiDAR.

Run python3 -m workbench.research.experiments.slam.blackout S06 OUTPUT.
The three sensor-only recordings are replayed before loading truth. RGB
outages remove the entire image measurement, including wrist q and K.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import read_recording, write_recording
from elesim_pilot.slam.replay import select
from workbench.research.analysis.slam_score import score

from .perturb import estimate
from .perturb_rooms import PLATE


CASES = ("rgb_all", "rgb_gap", "rgb_none")


def _write(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write("\n")


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _window(case, count):
    if case == "rgb_all":
        return 0, 0
    if case == "rgb_none":
        return 0, count
    if case != "rgb_gap" or count < 5:
        raise ValueError("expected a supported case and at least five observations")
    # Leave genuine RGB before and after the middle 60% of the capture.
    return count//5, count-count//5


def derive(sensors, destination, case):
    """Derive one recording using only the original sensor directory."""
    original, stream = read_recording(sensors)
    count = original["count"]
    if not 5 <= count <= 5000 or original["source"] != "synthetic-room":
        raise ValueError("expected an analytical room recording")
    start, stop = _window(case, count)
    stamps = []

    def frames():
        for i, frame in enumerate(stream):
            if (frame.seq != i or frame.lidar is None or len(frame.lidar) < 60
                    or frame.bgr is None or frame.q is None or frame.K is None):
                raise ValueError("expected continuous LiDAR and camera measurements")
            stamps.append(frame.stamp)
            frame = select(frame, "lidar")
            if start <= i < stop:
                frame = replace(frame, q=None, K=None, bgr=None, image_seq=None, image_stamp=None)
            yield frame

    meta = write_recording(destination, frames(), source=original["source"], boot=original["boot"],
                           calibration=original["calibration"], baseline_m=None,
                           T_BL=original["T_BL"], lidar_calibration=original.get("lidar_calibration"))
    missing_span = stamps[stop-1]-stamps[start] if stop > start else 0.
    if case == "rgb_gap" and missing_span <= 1.:
        raise ValueError("middle blackout must span more than one second of missing images")
    return dict(case="S09", condition=case, count=count, sensors=meta["sha256"],
                base_sensors=original["sha256"], dropped=stop-start, start=start,
                end_exclusive=stop, missing_first_to_last_s=missing_span,
                previous_to_resumed_rgb_s=stamps[stop]-stamps[start-1] if case == "rgb_gap" else None)


def _verify_inputs(source, sensors, params):
    base, original = read_recording(source)
    meta, derived = read_recording(sensors)
    if (params["base_sensors"] != base["sha256"] or params["sensors"] != meta["sha256"]
            or meta["count"] != params["count"] or meta["count"] != base["count"]
            or meta["baseline_m"] is not None
            or any(meta.get(k) != base.get(k) for k in
                   ("T_BL", "source", "boot", "calibration", "lidar_calibration"))):
        raise ValueError("recording does not match the blackout schedule")
    available = []
    start, stop = _window(params["condition"], meta["count"])
    for i, (before, after) in enumerate(zip(original, derived, strict=True)):
        camera = not start <= i < stop
        expected = select(before, "lidar")
        if not camera:
            expected = replace(expected, q=None, K=None, bgr=None, image_seq=None, image_stamp=None)
        if any(not np.array_equal(value, getattr(after, key)) for key, value in vars(expected).items()):
            raise ValueError("unexpected changes to the original measurements")
        if after.bgr is not None:
            available.append(after.seq)
    return available


def evaluate(source, case_root, params):
    """Check source/derived identities, truth, replay and image accountability."""
    labels = json.loads((source/"evaluation/parameters.json").read_text())
    result = case_root/"replay"
    replay = json.loads((result/"report.json").read_text())
    if (labels["case"] != "S06" or labels["sensors"] != params["base_sensors"]
            or replay["sensor_digest"] != params["sensors"] or replay["mode"] != "lidar"
            or labels["count"] != replay["frames"] or replay["frames"] != params["count"]):
        raise ValueError("source S06, sensor hash or replay mismatch")
    available = _verify_inputs(source/"sensors", case_root/"sensors", params)
    evaluation = case_root/"evaluation"
    evaluation.mkdir()
    truth = evaluation/"truth.npz"
    shutil.copyfile(source/"evaluation/truth.npz", truth)
    archive = result/"estimate.npz"
    metrics = score(truth, archive)
    with np.load(archive, allow_pickle=False) as arrays:
        seq = arrays["seq"].astype(int)
        camera_seq = arrays.get("camera_seq", seq).astype(int)
        if (metrics["frames"] != params["count"] or replay["tracked"] != len(seq)
                or sorted(seq.tolist() + [i for i, _ in replay["failed"]]) != list(range(params["count"]))
                or replay.get("camera_nodes", len(seq)) != len(camera_seq)
                or not np.array_equal(camera_seq, np.intersect1d(seq, available))):
            raise ValueError("incorrect body or camera sample accounting")
    document = dict(params, seed=labels["seed"], noise=labels["noise"], base_case="S06",
                    truth_sha256=_digest(truth), estimate_sha256=_digest(archive),
                    available_camera_seq=available, tracked_camera_seq=camera_seq.tolist())
    _write(evaluation/"parameters.json", document)
    _write(case_root/"score.json", metrics)
    return dict(**document, body_nodes=len(seq), camera_nodes=len(camera_seq), points=replay["points"],
                body_ate_m=metrics["body"]["ate_rmse_m"], camera_ate_m=metrics["camera"]["ate_rmse_m"],
                camera_rpe_pairs=metrics["camera"]["rpe_pairs"], loop_candidates=replay["loop_candidates"],
                accepted_loops=json.loads((result/"accepted_loops.json").read_text()))


def _compare(root, reports, name):
    reference, other = reports["rgb_all"], reports[name]
    with (np.load(root/"rgb_all/replay/estimate.npz", allow_pickle=False) as full,
          np.load(root/name/"replay/estimate.npz", allow_pickle=False) as test):
        same = {k: np.array_equal(full[k], test[k]) for k in
                ("seq", "bodies", "uncorrected_bodies", "points")}
        # Do not claim equality on an empty comparison.
        sampled = other["tracked_camera_seq"]
        same["cameras_at_available_seq"] = None
        if sampled and same["seq"]:
            rows = np.searchsorted(full["seq"], np.array(sampled, dtype=full["seq"].dtype))
            same["cameras_at_available_seq"] = np.array_equal(full["cameras"][rows], test["cameras"])
    for field in ("loop_candidates", "accepted_loops"):
        same[field] = reference[field] == other[field]
    return same


def run(source, output, data=Path("payload/data")):
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json",
                  PLATE)
    output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for name in CASES:
        root = output/name
        cases[name] = derive(source/"sensors", root/"sensors", name)
        # The estimator has no scene, truth, original frames or loss schedule.
        estimate(root/"sensors", root/"replay", wrist, "lidar")
    reports = {name: evaluate(source, output/name, cases[name]) for name in CASES}
    if len({r["truth_sha256"] for r in reports.values()}) != 1:
        raise ValueError("analytical reference changed between conditions")
    same = {name: _compare(output, reports, name) for name in CASES[1:]}
    report = dict(scenario="S09", baseline="rgb_all", cases=reports, identical_to_baseline=same,
                  scope="offline synthetic S06, no pacing, concurrent LiDAR loss or live transport",
                  surface_reference="full truth camera path, including blackout intervals")
    _write(output/"summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(run(args.source, args.output, args.data), allow_nan=False))
