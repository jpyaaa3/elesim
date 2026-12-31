"""Compare four recorded Genesis policies in an unused result directory.

python3 -m workbench.research.analysis.slam_genesis_compare TRIAL_ROOT NEW_RESULTS

Replays and LiDAR exports finish before opening trajectory or held-out labels.
Per-mode coverage.json and texture.json contain the full per-frame results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.reconstruct import reconstruct
from elesim_pilot.slam.replay import replay
from workbench.research.experiments.slam.scan_policy import Safety
from . import slam_genesis_coverage, slam_genesis_pair, slam_genesis_texture
from .slam_scan_score import _document
from .slam_score import _poses, pose_metrics


POLICIES = ("fixed", "manual_proxy", "sweep", "active")
MODES = ("lidar", "rgbd", "stereo")
_COUNT, _HZ, _ICP, _VOXEL = 31, 4, 3072, .10


def _write(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def _capture(source, wrist):
    policy = _document(source / "policy.json")
    meta, _ = read_recording(source / "sensors")
    if (policy.get("policy") != source.name or meta["count"] != _COUNT
            or meta["calibration"] != wrist.digest
            or policy.get("sensor_digest") != meta["sha256"]):
        raise ValueError(f"mismatched policy, calibration or recording for {source.name}")
    if source.name == "manual" and not policy.get("manual_recording"):
        raise ValueError("manual replay missing operator source")
    placement = np.asarray(policy["world_from_map"])
    if placement.dtype.kind not in "iuf" or not np.isfinite(placement).all():
        raise ValueError("invalid configured map placement")
    nominal = _poses(placement[None], 1)[0]
    row = dict(sensor_digest=meta["sha256"], world_from_map=nominal.tolist(), modes={})
    for key in ("planning_s", "manual_recording", "manual_proxy", "script_scale", "ticks_over_rate"):
        if key in policy:
            row[key] = policy[key]
    return row, nominal


def _replays(source, target, wrist):
    """Never feed the evaluator's body or wrist pose to the reconstruction."""
    row, nominal = _capture(source, wrist)
    target.mkdir()
    for mode in MODES:
        start = perf_counter()
        try:
            report = replay(source / "sensors", target / mode, wrist, mode=mode, icp_points=_ICP)
        except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
            lost = str(exc) == "no tracked observations"
            row["modes"][mode] = dict(status="untracked" if lost else "failed",
                                      frames=_COUNT, tracked=0 if lost else None,
                                      lost_frames=_COUNT if lost else None, error=str(exc),
                                      replay_s=perf_counter()-start)
            continue
        if (report["mode"] != mode or report["frames"] != _COUNT
                or report["sensor_digest"] != row["sensor_digest"]):
            raise ValueError("unexpected replay identity")
        row["modes"][mode] = dict(
            status="tracked" if report["tracked"] == _COUNT else "partial",
            frames=_COUNT, tracked=report["tracked"], lost_frames=_COUNT-report["tracked"],
            points=report["points"], replay_s=perf_counter()-start)
    if row["modes"]["lidar"]["tracked"]:
        try:
            saved = reconstruct(source / "sensors", target / "lidar", target / "environment",
                                world_from_map=nominal, alignment="configured-base",
                                surface_voxel=_VOXEL, hold_out=0, view_stride=1)
        except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
            row["export_error"] = str(exc)
        else:
            row["environment"] = {k: saved[k] for k in (
                "revision", "faces", "observed_faces", "surface_area_m2", "observed_area_m2",
                "observed_area_fraction", "patches", "timing_s")}
    return row


def _evaluate(source, target, row):
    for mode, summary in row["modes"].items():
        if not summary["tracked"]:
            continue
        result = target / mode
        report = _document(result / "report.json")
        coverage = slam_genesis_coverage.score(source, result)
        with (np.load(source / "evaluation/truth.npz", allow_pickle=False) as truth,
              np.load(result / "estimate.npz", allow_pickle=False) as estimate):
            seq = estimate["seq"]
            failed = [i for i, _ in report["failed"]]
            if sorted(seq.tolist() + failed) != list(range(_COUNT)):
                raise ValueError("unaccounted tracking frames")
            coverage["intervals"] = dict(
                body=pose_metrics(seq, truth["bodies"], estimate["bodies"], fps=_HZ),
                before_graph=pose_metrics(seq, truth["bodies"], estimate["uncorrected_bodies"], fps=_HZ),
                camera=pose_metrics(estimate.get("camera_seq", seq), truth["cameras"],
                                    estimate["cameras"], fps=_HZ))
            if mode == "lidar" and "environment" in row:
                saved = _document(target / "environment/report.json")
                if saved["baked_seq"] != seq.tolist():
                    raise ValueError("LiDAR texture did not use all tracked photos")
        _write(result / "coverage.json", coverage)
        tracking = coverage["tracking"]
        summary.update(point_to_room=tracking["point_to_room"], max_gap_frames=tracking["max_gap_frames"],
                       latency_p95_s=tracking["latency_p95_s"],
                       tracked_opportunity=coverage["tracked_opportunity"])
        for key in ("body", "camera"):
            summary[key] = {k: tracking[key][k] for k in (
                "ate_rmse_m", "ate_rmse_deg", "rpe_rmse_m", "rpe_rmse_deg",
                "endpoint_m", "endpoint_deg")}
        if "raw" not in row:
            for key in ("raw", "duration_s", "arm_travel_m_rad", "camera_path_m",
                        "body_path_m", "depth", "images_sha256", "lidar_sha256"):
                row[key] = coverage[key]


def run(root: Path, output: Path, data=Path("payload/data"), *, manual=False) -> dict:
    root, output = Path(root).resolve(strict=True), Path(output).absolute()
    if output.resolve().is_relative_to(root) or output.is_symlink():
        raise ValueError("comparison output must be separate from trial inputs")
    cv2.setNumThreads(1)
    guard = Safety(Path(data))
    output.mkdir(parents=True, exist_ok=False)
    rows = {}
    policies = ("fixed", "manual", "sweep", "active") if manual else POLICIES
    for name in policies:
        rows[name] = _replays(root / name, output / name, guard.wrist)
        print(name, {k: v["tracked"] for k, v in rows[name]["modes"].items()}, flush=True)
    paired = slam_genesis_pair.validate(root, policies)
    _write(output / "pairing.json", paired)
    summary = dict(schema_version=1, paired_sha256=paired["paired_sha256"], frames=_COUNT, sample_hz=_HZ, icp_points=_ICP,
                   surface_voxel_m=_VOXEL, calibration=guard.wrist.digest, policies=rows,
                   scope="Offline replay. manual_proxy is scripted. Times exclude capture.",
                   manual_source_supplied=manual)
    for name, row in rows.items():
        _evaluate(root / name, output / name, row)
    missing = [k for k, row in rows.items() if "environment" not in row]
    if missing:
        summary["texture_unavailable"] = dict(missing_exports=missing)
    else:
        exports = {name: output / name / "environment" for name in policies}
        texture = slam_genesis_texture.score(root / "reference/views.npz", exports)
        if texture["reference_sha256"] != paired["reference"]["views_sha256"]:
            raise ValueError("reference changed during comparison")
        _write(output / "texture.json", texture)
        summary["texture"] = {k: texture[k] for k in (
            "reference_sha256", "eligible_pixels", "detail_pixels", "meaningful_detail")}
        for name, values in texture["policies"].items():
            if values["revision"] != rows[name]["environment"]["revision"]:
                raise ValueError("held-out score differs from exported revision")
            rows[name]["texture"] = {k: values[k] for k in (
                "geometry_consistent", "observed", "observed_consistent", "common", "common_detail")}
    summary["complete"] = not missing and all(
        m["tracked"] for row in rows.values() for m in row["modes"].values())
    # A produced mesh may exceed Sim's collision budget. Never silently
    # discard patches or count an export as evidence of a successful reload.
    summary["needs_patch_review"] = [name for name, row in rows.items()
                                     if row.get("environment", {}).get("patches", {}).get("retry")]
    _write(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--manual", action="store_true",
                        help="compare operator-supplied replay instead of manual_proxy")
    return 0 if run(**vars(parser.parse_args(argv)))["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
