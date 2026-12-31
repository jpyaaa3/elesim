"""Paired, unpaced tracking comparison on previously recorded development inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.inspection import inspect_wrist
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.replay import save_result, select
from elesim_pilot.slam.tracker import Tracker
from workbench.research.analysis import slam_score, slam_pipe_score

from . import perturb
from .perturb_rooms import CASES, PLATE


VENTS = ("vent-02", "vent-mild", "vent-harsh", "vent-sparse")
TRIALS = (*VENTS, *(f"S{i:02d}" for i in range(1, 8)),
          *(f"{case}/{name}" for case, names in CASES.items() for name in names))
VARIANTS = ("6000", "3072", "1536", "fixed", "rgbd", "stereo")


def _write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def _constraints(tracker):
    edges = {}
    for edge in tracker.edges:
        if edge.loop:
            key = (edge.i, edge.j)
            if key in edges:
                raise ValueError("ambiguous loop node indices")
            edges[key] = edge.delta
    recovered = {row["seq"] for row in tracker.recoveries}
    return [dict(seq=[tracker.seq[i], tracker.seq[j]], delta=edges[i, j].tolist(),
                 kind="recovery" if tracker.seq[j] in recovered else "revisit")
            for i, j in tracker.accepted_loops]


def _measure_loops(poses, constraints):
    results = []
    for edge in constraints:
        i, j = edge["seq"]
        expected = np.linalg.inv(poses[i]) @ poses[j]
        translation, angle = slam_score._pose_errors(expected[None], np.asarray(edge["delta"])[None])
        results.append(dict(seq=[i, j], kind=edge["kind"], error_m=float(translation[0]),
                            error_deg=float(angle[0])))
    return results


def _times(seconds):
    if not len(seconds):
        return None
    p50, p95, maximum = np.percentile(seconds, [50, 95, 100]) * 1000
    return dict(samples=len(seconds), median_ms=p50, p95_ms=p95, max_ms=maximum)


def _estimate(sensors, output, wrist, variant):
    meta, frames = read_recording(sensors)
    mode = "lidar" if variant.isdecimal() else variant
    tracker = Tracker(wrist, meta, mode, icp_points=int(variant) if mode == "lidar" else 6000)
    elapsed = []
    for frame in frames:
        sample = select(frame, mode)
        start = perf_counter()
        tracker.push(sample)
        elapsed.append(perf_counter() - start)
    if len(elapsed) != meta["count"] or len(elapsed) != len(tracker.seq) + len(tracker.failures):
        raise ValueError("incomplete tracker accounting")
    result = dict(mode=mode, sensor_digest=meta["sha256"], tracked=len(tracker.seq),
                  received=len(elapsed), push=_times(elapsed), tracked_push=_times(tracker.timings),
                  failures=tracker.failures)
    if not tracker.seq:
        return result
    start = perf_counter()
    report = save_result(tracker, sensors, output, meta)
    constraints = _constraints(tracker)
    result.update(points=report["points"], finalize_s=perf_counter() - start)
    _write(output / "constraints.json", constraints)
    _write(output / "accepted_loops.json", [item["seq"] for item in constraints])
    return result


def intervals(source, result):
    """Read estimates only after tracking, with a single gauge and the original cadence."""
    labels = source / "evaluation"
    params = labels / "parameters.json"
    schedule = labels / "schedule.json"
    meta = json.loads((schedule if schedule.is_file() else params).read_text())
    report = json.loads((result / "report.json").read_text())
    if meta.get("sensor_digest", meta.get("sensors")) != report["sensor_digest"]:
        raise ValueError("interval scoring requires matching recording and truth")
    fps = meta.get("sample_hz", meta.get("fps", 15))
    with (np.load(labels / "truth.npz", allow_pickle=False) as truth,
          np.load(result / "estimate.npz", allow_pickle=False) as est):
        seq = est["seq"]
        camera_seq = est["camera_seq"] if "camera_seq" in est else seq
        return dict(
            fps=fps,
            body=slam_score.pose_metrics(seq, truth["bodies"], est["bodies"], fps=fps),
            before_graph=slam_score.pose_metrics(seq, truth["bodies"], est["uncorrected_bodies"], fps=fps),
            camera=slam_score.pose_metrics(camera_seq, truth["cameras"], est["cameras"], fps=fps))


def _evaluate(source, directory, row, *, vent=False, inspection_modes=()):
    result = directory / row["mode"]
    labels = source / "evaluation"
    schedule = (labels / "schedule.json").is_file()
    params = json.loads((labels / ("schedule.json" if schedule else "parameters.json")).read_text())
    if params["sensor_digest" if schedule else "sensors"] != row["sensor_digest"]:
        raise ValueError("unrelated truth")
    row["expected"] = params["expected" if schedule else "count"]
    row["omitted"] = params["skipped"] if schedule else []
    tracked = []
    if row["tracked"]:
        with np.load(result / "estimate.npz", allow_pickle=False) as archive:
            tracked = archive["seq"].tolist()
    rejected = [i for i, reason in row["failures"]]
    if (len(tracked) != row["tracked"] or len(tracked) + len(rejected) != row["received"]
            or sorted(tracked + rejected + row["omitted"]) != list(range(row["expected"]))):
        raise ValueError("incomplete input sequence accounting")
    if not row["tracked"]:
        return
    row["intervals"] = intervals(source, result)
    constraints = json.loads((result / "constraints.json").read_text())
    with np.load(labels / "truth.npz", allow_pickle=False) as truth:
        row["loops"] = _measure_loops(truth["bodies"], constraints)
    if schedule:
        row["score"] = perturb.evaluate(labels, result)
    else:
        row["score"] = slam_score.score(labels / "truth.npz", result / "estimate.npz")
    if vent and row["mode"] == "lidar" and inspection_modes:
        shutil.copytree(labels, directory / "evaluation")
        row["wrist"] = {}
        for mode in inspection_modes:
            out = directory / ("inspection-" + mode)
            try:
                report = inspect_wrist(source / "sensors", result, out, mode=mode, verify_depth=True)
            except ValueError as exc:
                row["wrist"][mode] = dict(error=str(exc))
                continue
            row["wrist"][mode] = dict(report=report, score=slam_pipe_score.score(directory, out))


def run(inputs, output, data, trials, variants, inspection_modes):
    cv2.setNumThreads(1)
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", PLATE)
    output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for case in trials:
        for variant in variants:
            key = f"{case}/{variant}"
            directory = output / key
            directory.mkdir(parents=True, exist_ok=False)
            mode = "lidar" if variant.isdecimal() else variant
            row = _estimate(inputs / case / "sensors", directory / mode, wrist, variant)
            _evaluate(inputs / case, directory, row, vent=case in VENTS, inspection_modes=inspection_modes)
            _write(directory / "metrics.json", row)
            summary[key] = row
            print(key, row["tracked"], row["expected"], round(row["push"]["p95_ms"], 2), flush=True)
    _write(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--trials", choices=TRIALS, nargs="+", default=TRIALS)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS)
    parser.add_argument("--inspection-modes", choices=("rgbd", "stereo"), nargs="*", default=["rgbd"])
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
