"""Analytical S08–S10 development replays at all available frames, without pacing.

Run under workbench with a fresh output directory. Tracking, not localization
correctness, defines availability. Retain every missed tick and the error on
the first resumed pose, including an indistinguishable duplicate room.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.replay import save_result, select
from elesim_pilot.slam.tracker import Tracker
from workbench.research.analysis.slam_score import _pose_errors, _poses, _stationary, _trajectory

from .perturb_admission import admission
from .perturb_rooms import CASES, PLATE, generate


MODES = ("rgbd", "stereo", "lidar")


def _write(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write("\n")


def estimate(sensors, output, wrist, mode):
    """The Pilot replay path with diagnostics captured before the graph is discarded."""
    meta, stream = read_recording(sensors)
    tracker = Tracker(wrist, meta, mode)
    for frame in stream:
        tracker.push(select(frame, mode))
    result = save_result(tracker, sensors, output, meta)
    loops = [[tracker.seq[i], tracker.seq[j]] for i, j in result["accepted_loops"]]
    _write(output / "accepted_loops.json", loops)
    return result


def _availability(total, fps, seq, errors, events):
    present = np.zeros(total, dtype=bool)
    present[seq] = True
    out = np.flatnonzero(np.diff(np.r_[False, ~present, False])).reshape(-1, 2)
    gaps = []
    for start, end in out:
        resumed = end < total
        gaps.append(dict(start=int(start), end_exclusive=int(end), seconds=(end-start)/fps,
                         recovered=bool(resumed),
                         first_error_m=float(errors[end]) if resumed else None))
    windows = {}
    for name, (start, end) in events.items():
        during = np.flatnonzero(present[start:end])
        after = np.flatnonzero(present[end:])
        windows[name] = dict(
            ticks=end-start, tracked=len(during), fraction=len(during)/(end-start),
            first_tracked_delay_s=during[0]/fps if len(during) else None,
            first_tracked_error_m=float(errors[start+during[0]]) if len(during) else None,
            first_after_delay_s=after[0]/fps if len(after) else None)
    return dict(ticks=total, tracked=len(seq), fraction=len(seq)/total, events=windows,
                longest_loss_s=max((gap["seconds"] for gap in gaps), default=0.),
                losses=gaps, resumptions=sum(gap["recovered"] for gap in gaps))


def _loops(schedule, poses, accepted):
    # Distinct copies give an unambiguous false association, irrespective of
    # the residual in the (incorrect) local map. Same-room links still require
    # checking pose errors; room identity alone cannot certify a loop.
    other = schedule["events"].get("other_room")
    false = [[i, j] for i, j in accepted if other and i < other[0] <= j]
    result = dict(graph_edges=accepted, cross_room_false_edges=false)
    if "reverse_approach" in schedule["events"]:
        start, end = schedule["events"]["reverse_approach"]
        pairs = [[end-1-j, j] for j in range(start, end)]
        for i, j in pairs:
            if (not np.allclose(poses[i, :3, 3], poses[j, :3, 3])
                    or not np.allclose(poses[i, :3, 0], -poses[j, :3, 0])):
                raise ValueError("incorrect reverse revisit fixture")
        result.update(exact_reverse_pairs=pairs, missed_reverse_pairs=[
            pair for pair in pairs if pair not in accepted])
    return result


def _patch_errors(points, truth):
    tree = cKDTree(points)
    summary = {}
    for key in ("ramp", "step", "shelf", "wall_marker"):
        reference = truth[key]
        if not len(reference):
            raise ValueError("terrain target outside camera views")
        distance, ids = tree.query(reference)
        axis = 0 if key == "wall_marker" else 2
        signed = points[ids, axis] - reference[:, axis]
        summary[key] = dict(visible_probes=len(reference), within_5cm=float(np.mean(distance <= .05)),
                            p95_m=float(np.percentile(distance, 95)), axis="x" if axis == 0 else "z",
                            median_signed_error_m=float(np.median(signed)))
    return summary


def _indices(seq, total, channel):
    if (seq.ndim != 1 or seq.dtype.kind not in "iu" or np.any(seq < 0) or np.any(seq >= total)
            or np.any(seq[1:] <= seq[:-1])):
        raise ValueError(f"invalid {channel} frame sequence")
    return seq.astype(int)


def evaluate(directory, output):
    """Only this stage reads truth. The time base includes whole missing observations."""
    labels = json.loads((directory / "schedule.json").read_text())
    report = json.loads((output / "report.json").read_text())
    if labels["sensor_digest"] != report["sensor_digest"]:
        raise ValueError("sensor recording differs from evaluation schedule")
    accepted = json.loads((output / "accepted_loops.json").read_text())
    total = labels["expected"]
    if type(total) is not int or not 1 <= total <= 5000:
        raise ValueError("invalid evaluation length")
    with (np.load(directory / "truth.npz", allow_pickle=False) as truth,
          np.load(output / "estimate.npz", allow_pickle=False) as estimate):
        seq = _indices(estimate["seq"], total, "body")
        camera_seq = _indices(estimate.get("camera_seq", seq), total, "camera")
        if (not np.isin(camera_seq, seq).all()
                or report.get("camera_nodes", len(camera_seq)) != len(camera_seq)):
            raise ValueError("camera sequence differs from tracked body frames")
        failed = [i for i, reason in report["failed"]]
        if (any(type(i) is not int for i in failed + labels["skipped"])
                or len(seq) != report["tracked"] or len(seq) + len(failed) != report["frames"]
                or sorted([*seq, *failed, *labels["skipped"]]) != list(range(total))):
            raise ValueError("missing or duplicate frame accounting")
        poses = _poses(truth["bodies"], total)
        raw = _poses(estimate["bodies"], len(seq))
        gauge = poses[seq[0]] @ np.linalg.inv(raw[0]) if len(seq) else np.eye(4)
        aligned = gauge @ raw
        position, angle = _pose_errors(poses[seq], aligned)
        errors = np.full(total, np.nan)
        errors[seq] = position
        # The first camera pose can be much later than the first LiDAR pose.
        # Preserve the common body gauge and holes in the optical timeline.
        camera = _trajectory(_poses(truth["cameras"], total)[camera_seq],
                             _poses(estimate["cameras"], len(camera_seq)),
                             gauge, camera_seq, total, heading_axis=2)
        if "camera_seq" in estimate:
            camera.update(tracked=len(camera_seq), coverage=len(camera_seq)/total,
                          first_seq=int(camera_seq[0]) if len(camera_seq) else None,
                          max_gap_frames=int(np.diff(np.r_[-1, camera_seq, total]).max()-1))
        before = _poses(estimate["uncorrected_bodies"], len(seq))
        result = dict(
            sensor_digest=report["sensor_digest"], failures=report["failed"],
            omitted=labels["skipped"],
            tracked_of_received=len(seq)/report["frames"] if report["frames"] else None,
            availability=_availability(total, labels["fps"], seq, errors, labels["events"]),
            body=_trajectory(poses[seq], raw, gauge, seq, total),
            camera=camera,
            before_graph=_trajectory(poses[seq], before, gauge, seq, total),
            max_position_error_m=float(position.max()) if len(seq) else None,
            max_rotation_error_deg=float(angle.max()) if len(seq) else None,
            false_body_motion=_stationary(poses, aligned), loops=_loops(labels, poses, accepted),
            recoveries=report.get("recoveries", []))
        if labels["name"] == "terrain" and len(seq):
            points = estimate["points"] @ gauge[:3, :3].T + gauge[:3, 3]
            result["visible_grid_to_fused_points"] = _patch_errors(points, truth)
        if labels["laser_returns_in_front"]:
            result["laser_returns_in_front"] = labels["laser_returns_in_front"]
    return result


def run(output, data, cases, modes, seed):
    from elesim_pilot.slam.reconstruct import reconstruct

    if not cases or not modes or set(cases) - CASES.keys() or not set(modes) <= set(MODES):
        raise ValueError("unknown or empty trial selection")
    output.mkdir(parents=True, exist_ok=False)
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", PLATE)
    summary = dict(
        source="analytical room, 15 Hz ticks, all available frames without pacing", seed=seed,
        wrist_digest=wrist.digest, cases=list(cases), modes=list(modes),
        excluded=["hardware and DDS", "physical resets and mode transitions", "UI and Genesis",
                  "independent LiDAR tracking during RGB outage (recording requires left RGB)",
                  "certified relocalization or thresholds"],
        trials={})
    _write(output / "settings.json", {k: v for k, v in summary.items() if k != "trials"})
    for case in cases:
        for name in CASES[case]:
            root = output / case / name
            generate(root, wrist, name, seed)
            sensors = root / "sensors"
            for mode in modes:
                key = f"{case}/{name}/{mode}"
                dest = root / mode
                estimate(sensors, dest, wrist, mode)
                row = evaluate(root / "evaluation", dest)
                if name == "interruptions":
                    row["encoded_admission_only"] = admission(sensors, mode)
                if name == "terrain":
                    try:
                        bundle = reconstruct(sensors, dest, dest / "environment",
                                             world_from_map=np.eye(4), hold_out=4)
                    except ValueError as exc:
                        row["reconstruction_error"] = str(exc)
                    else:
                        row["reconstruction"] = {k: bundle[k] for k in (
                            "revision", "faces", "observed_area_fraction", "heldout")}
                _write(dest / "metrics.json", row)
                summary["trials"][key] = row
                a = row["availability"]
                print(f"{key} {a['tracked']}/{a['ticks']} "
                      f"max translation error {row['max_position_error_m']:.5f} m", flush=True)
    _write(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--mode", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.output, args.data, args.case, args.mode, args.seed)
