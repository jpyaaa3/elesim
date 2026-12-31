"""Read-only diagnostics for practice/Sxx and results/Sxx, or a completed final run.

Run after the matrix replay, from the project root. Diagnostics never modify
qualification scores. Each replay phase retains its own map and denominator.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from elesim_pilot.slam.texture import render_texture
from workbench.research.experiments.slam.qualification_matrix import RULES, _receipt
from . import slam_qualification_surfaces as surfaces, slam_qualification_verify as verify
from . import slam_score as metric
from .slam_genesis_texture import _DEPTH_M, _export
from .slam_qualification_texture import _read


_SPEED = (1., 5., 10., 15.)
_SUPPORT = .05


def _distribution(errors):
    result = {}
    for values, unit in zip(errors, ("m", "deg"), strict=True):
        result["rmse_" + unit] = metric._rmse(values)
        result["p95_" + unit] = float(np.percentile(values, 95)) if len(values) else None
        result["max_" + unit] = float(values.max()) if len(values) else None
    return result


def _motion(truth, estimate, gauge):
    # Bin every *truth* interval before looking at accepted ticks. Base yaw,
    # wrist translation and encoder noise must not inflate the wrist slew rate.
    wrist = np.linalg.inv(truth["bodies"]) @ truth["cameras"]
    speed = metric._pose_errors(wrist[:-1], wrist[1:])[1] * 15
    bucket = np.searchsorted(_SPEED, speed, side="right")
    seq = estimate["seq"].astype(int)
    left = np.flatnonzero(np.diff(seq) == 1)
    errors = {}
    for name, key in (("body", "bodies"), ("camera", "cameras")):
        ref = truth[key][seq]
        observed = gauge @ estimate[key]
        delta_ref = np.linalg.inv(ref[left]) @ ref[left+1]
        delta_est = np.linalg.inv(observed[left]) @ observed[left+1]
        errors[name + "_ate"] = metric._pose_errors(ref[left+1], observed[left+1])
        errors[name + "_rpe"] = metric._pose_errors(delta_ref, delta_est)
    rows = []
    for i, lower in enumerate((0., *_SPEED)):
        keep = bucket[seq[left]] == i
        possible, valid = int((bucket == i).sum()), int(keep.sum())
        rows.append(dict(lower_deg_s=lower, upper_deg_s=(*_SPEED, None)[i],
                         possible=possible, valid=valid, missing=possible-valid,
                         **{key: _distribution((t[keep], a[keep])) for key, (t, a) in errors.items()}))
    return rows


def _tread(truth, tree, box):
    """Estimate tilt from distinct supported samples, excluding tread edges."""
    probes, _ = surfaces._horizontal(box, 1)
    interior = np.all((probes[:, :2] > box[0, :2] + _SUPPORT)
                      & (probes[:, :2] < box[1, :2] - _SUPPORT), axis=1)
    probes = probes[interior]
    visible = metric._visible(probes, truth["boxes"], truth["cameras"], truth["K"], truth["image_shape"])
    d, ids = tree.query(probes[visible])
    near = d <= _SUPPORT
    support = tree.data[np.unique(ids[near])]
    z = float(box[1, 2])
    height = float(np.median(support[:, 2])) if len(support) else None
    tilt = None
    if len(support) >= 3:
        centered = support - support.mean(axis=0)
        slope, _, rank, _ = np.linalg.lstsq(centered[:, :2], centered[:, 2], rcond=None)
        if rank == 2:
            tilt = float(np.degrees(np.arctan(np.linalg.norm(slope))))
    return dict(visible_probes=len(d), supported_probes=int(near.sum()), distinct_points=len(support),
                reference_m=z, median_m=height, error_m=height-z if height is not None else None,
                flat_tilt_error_deg=tilt)


def _stairs(truth, points):
    boxes = truth["boxes"]
    if len(boxes) != 9 or boxes[6, 1, 2] >= boxes[7, 1, 2]:
        raise ValueError("expected ordered S10 treads and shelf")
    tree = cKDTree(points)
    low, high = (_tread(truth, tree, box) for box in boxes[6:8])
    rise = high["reference_m"] - low["reference_m"]
    measured = None
    if low["median_m"] is not None and high["median_m"] is not None:
        measured = high["median_m"] - low["median_m"]
    return dict(low=low, high=high, reference_rise_m=rise, measured_rise_m=measured,
                rise_error_m=measured-rise if measured is not None else None,
                ramp_error_deg=None, ramp_reason="Axis-aligned boxes provide no inclined surface.")


def _view_fill(depth, inverse, textured, rays, pose, tree):
    """Test first hits in known free space. Unpainted and unsupported differ."""
    hit = inverse > 0
    z = 1. / inverse[hit].astype(float)
    nearer = z - depth[hit] < -_DEPTH_M
    xyz = rays[hit] * z[:, None]
    world = xyz @ pose[:3, :3].T + pose[:3, 3]
    unsupported = tree.query(world)[0] > _SUPPORT
    untextured = ~textured[hit]
    return dict(pixels=depth.size, rendered=int(hit.sum()), unsupported=int(unsupported.sum()),
                untextured=int(untextured.sum()), false_fill=int(nearer.sum()),
                untextured_false_fill=int((nearer & untextured).sum()),
                unsupported_false_fill=int((nearer & unsupported).sum()))


def _fill(views, folder, revision, points):
    # Evaluate the configured export placement, as in the texture evaluator.
    # This is separate from the initial-pose alignment used for the point cloud.
    actual, (_, _, placement), model = _export(folder)
    if actual != revision or not np.array_equal(placement, np.eye(4)):
        raise ValueError("export changed or unexpected scene placement")
    _, poses, K, _, depths = views
    y, x = np.indices(depths.shape[1:])
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(K).T
    tree = cKDTree(points)
    rows = []
    for pose, depth in zip(poses, depths, strict=True):
        _, textured, inverse = render_texture(*model, K, pose, depth.shape, return_inverse_depth=True)
        rows.append(_view_fill(depth, inverse, textured, rays, pose, tree))
    counts = {key: sum(row[key] for row in rows) for key in rows[0]}
    false = counts["false_fill"]
    fractions = dict(false_fill_fraction=false/counts["pixels"])
    for key in ("unsupported", "untextured"):
        n, bad = counts[key], counts[key + "_false_fill"]
        fractions["false_fraction_of_" + key] = bad/n if n else None
        fractions[key + "_fraction_of_false_fill"] = bad/false if false else None
    return dict(views=rows, **counts, **fractions)


def _practice(capture, results, variants, lidar_voxel_m):
    case = capture.name
    if (capture.parent.name != "practice" or results.parent.name != "results" or results.name != case
            or any(p.is_symlink() for path in (capture, results) for p in (path, *path.parents))):
        raise ValueError("expected matching practice/Sxx and results/Sxx")
    rules = verify._json(RULES)
    if case not in rules["cases"]:
        raise ValueError("unknown case")
    root = results.parent.parent
    matrix = verify._json(root / "matrix.json")
    if ((root / "source-changed").exists() or matrix["layout"] != "practice" or case not in matrix["cases"]
            or matrix.get("lidar_voxel_m", .04) != lidar_voxel_m
            or not variants or len(set(variants)) != len(variants)
            or not set(variants) <= set(matrix["variants"]) <= verify._SENSORS.keys()):
        raise ValueError("wrong practice matrix or variant selection")
    source = dict(matrix=verify._digest(root / "matrix.json"), inputs=verify._digest(root / "inputs.json"))
    for variant in variants:
        path = results / variant
        if path.is_symlink() or verify._json(path / "receipt.json") != _receipt(
                path, dict(source, case=case, variant=variant)):
            raise ValueError(f"changed replay evidence for {variant}")
    report = verify.verify_case(capture, results, variants, lidar_voxel_m=lidar_voxel_m)
    params = capture / "evaluation/parameters.json"
    spec = verify._json(params)
    expected = dict(parameters=verify._digest(params), shared=report["shared_sha256"],
                    sensors=report["sensors"], seed=report["seed"])
    if (report["layout"] != "practice" or report["case"] != case
            or report["seed"] != rules["seeds"]["practice"] + int(case[1:])
            or report["count"] != rules["cases"][case]
            or ("views_sha256" in spec) != (case in rules["bake"])
            or verify._json(root / "inputs.json").get(case) != expected):
        raise ValueError("wrong capture for practice matrix")
    return report, spec, source


def _diagnose(capture, results, report, spec, source):
    labels = capture / "evaluation"
    truth = metric._load(labels / "truth.npz", metric._TRUTH | {"K", "image_shape"})
    for key in ("bodies", "cameras"):
        truth[key] = metric._poses(truth[key], report["count"])
    boxes = truth["boxes"]
    if (boxes.ndim != 3 or boxes.shape[1:] != (2, 3) or not 1 <= len(boxes) <= 64
            or np.any(boxes[:, 0] >= boxes[:, 1]) or not np.array_equal(truth["K"], verify._K)
            or not np.array_equal(truth["image_shape"], (240, 320))):
        raise ValueError("invalid qualification geometry")
    views = _read(labels / "views.npz") if "views_sha256" in spec else None
    if views is not None and (views[0] != spec["views_sha256"] or not np.array_equal(views[2], truth["K"])):
        raise ValueError("wrong reference views")
    for variant, cell in report["variants"].items():
        cell["input_sensor"] = verify._SENSORS[variant]
        for phase in ("graph", "raw"):
            data = cell[phase]
            if data is None:
                continue
            path = results / variant / phase / "estimate.npz"
            if verify._digest(path) != data["input_sha256"]["estimate.npz"]:
                raise ValueError("estimate changed after verification")
            est = metric._load(path, metric._ESTIMATE)
            first = int(est["seq"][0])
            gauge = truth["bodies"][first] @ np.linalg.inv(est["bodies"][0])
            data.update(first_seq=first, wrist_slew=_motion(truth, est, gauge))
            if report["case"] in ("S07", "S10"):
                points = est["points"] @ gauge[:3, :3].T + gauge[:3, 3]
                data.update(surfaces._walls(boxes, points))
                if report["case"] == "S10":
                    data["stairs"] = _stairs(truth, points)
                if data["revision"] is not None:
                    folder = results / variant / (phase + "-scene")
                    data["fill"] = _fill(views, folder, data["revision"], est["points"])
    return dict(schema_version=1, diagnostic_only=True, provenance=source,
                analysis_sha256=verify._digest(Path(__file__)),
                truth_sha256=spec["truth_sha256"], views_sha256=spec.get("views_sha256"),
                wrist_slew="Truth camera rotation relative to body, deg/s [lower, upper). "
                           "ATE at end of consecutive tracked pairs, RPE over 1/15 s. All intervals count.",
                support_m=_SUPPORT, free_space_tolerance_m=_DEPTH_M,
                fill="Held-out pixels nearer than first hit. Unsupported means no nearby replay point. "
                     "Untextured includes back faces without valid RGB from this view. "
                     "No inference behind first hit.", **report)


def score_case(capture: Path, results: Path, variants=tuple(verify._SENSORS), *, lidar_voxel_m=.04):
    return _diagnose(capture, results, *_practice(capture, results, tuple(variants), lidar_voxel_m))


def score_final(root: Path, seal: str):
    """Verify the entire frozen matrix before reading any individual case."""
    from workbench.research.experiments.slam import qualification_final

    if (any(p.is_symlink() for p in (root, *root.parents))
            or not (root / "summary.json").is_file() or (root / "summary.json").is_symlink()):
        raise ValueError("expected a completed final matrix")
    with redirect_stdout(sys.stderr):
        qualification_final.run(root, seal, verify_only=True)
    plan = qualification_final._open(root, seal)
    variants = tuple(plan["rules"]["variants"])
    voxel = plan["decision"]["lidar_voxel_m"]
    source = dict(matrix=seal, inputs=verify._digest(root / "inputs.json"),
                  replays=verify._digest(root / "replays.json"), summary=verify._digest(root / "summary.json"))
    reports = {}
    for name in plan["jobs"]:
        capture, results = root / "captures" / name, root / "results" / name
        report = verify.verify_case(capture, results, variants, lidar_voxel_m=voxel)
        spec = verify._json(capture / "evaluation/parameters.json")
        if name != report["layout"] + "/" + report["case"]:
            raise ValueError("wrong sealed case")
        reports[name] = _diagnose(capture, results, report, spec, source)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="practice/Sxx or completed final root with --final-seal")
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--variants", nargs="+", choices=verify._SENSORS)
    parser.add_argument("--lidar-voxel-m", type=float, choices=(.02, .04))
    parser.add_argument("--final-seal", help="externally retained SHA-256 printed by freeze")
    args = parser.parse_args()
    if args.final_seal is not None:
        if args.results or args.variants or args.lidar_voxel_m is not None:
            parser.error("final diagnostics use the entire frozen matrix")
        report = score_final(args.capture, args.final_seal)
    else:
        if not args.results:
            parser.error("practice diagnostics need practice/Sxx and results/Sxx")
        report = score_case(args.capture, args.results, args.variants or tuple(verify._SENSORS),
                            lidar_voxel_m=args.lidar_voxel_m or .04)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
