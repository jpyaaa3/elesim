"""Measure how much of a duct a wrist layer adds to a fixed LiDAR point map.

This is a comparison against LiDAR alone, not an insertion ablation. The
initial wrist view may already see parts of the duct hidden from the body.
No estimated pose is adjusted using the reference surfaces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from scipy.spatial import cKDTree

from .slam_score import _ESTIMATE, _TRUTH, _distance, _load, _poses


_PATCHES = {"points", "face", "area_m2", "lidar_visible", "wrist_visible",
            "wrist_only", "wrist_by_frame"}
_LOCAL = {"points", "origins", "rgb", "support", "sight", "added", "cameras",
          "map_from_local", "seq", "stamps", "intrinsics"}


def _layer(path, keys):
    """Like the trajectory archive, with explicit support for boolean masks."""
    budget = 64 << 20
    if path.is_symlink() or not path.is_file() or path.stat().st_size > budget:
        raise ValueError("invalid inspection archive")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (len(members) != len(keys) or set(archive.namelist()) != {k+".npy" for k in keys}
                or sum(m.file_size for m in members) > budget):
            raise ValueError("unexpected inspection fields or size")
        for member in members:
            with archive.open(member) as f:
                if np.lib.format.read_magic(f) != (1, 0):
                    raise ValueError("expected NPY v1")
                shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                if (dtype.kind not in "fiub" or len(shape) > 3 or any(d < 0 for d in shape)
                        or math.prod(shape)*dtype.itemsize + f.tell() != member.file_size):
                    raise ValueError("invalid inspection array")
    with np.load(path, allow_pickle=False) as archive:
        result = {k: archive[k] for k in keys}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite inspection data")
    return result


def _document(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 << 20:
        raise ValueError("invalid inspection metadata")
    return json.loads(path.read_bytes())


def _check_parent(root, inspection):
    params = _document(root/"evaluation"/"parameters.json")
    report = _document(inspection/"report.json")
    parent = _document(root/"lidar"/"report.json")
    if (params["case"] != "pipe" or parent["mode"] != "lidar"
            or params["sensors"] != report["sensor_digest"]
            or params["sensors"] != parent["sensor_digest"]):
        raise ValueError("unrelated recording or reference")
    for name in ("report.json", "estimate.npz", "rays.npz"):
        path = root/"lidar"/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 << 20:
            raise ValueError("invalid parent file")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != report["parent_sha256"][name]:
            raise ValueError("parent LiDAR map changed")
    return params, report


def _indices(seq, total):
    if (seq.ndim != 1 or not len(seq) or seq.dtype.kind not in "iu"
            or np.any(seq >= total) or np.any(seq < 0) or np.any(seq[1:] <= seq[:-1])):
        raise ValueError("invalid inspection frame sequence")
    return seq.astype(int)


def _transform(T, points):
    if points.ndim != 2 or points.shape[1] != 3 or len(points) > 500_000:
        raise ValueError("invalid point array")
    return points @ T[:3, :3].T + T[:3, 3]


def _aligned(truth, parent, layer):
    total = len(truth["bodies"])
    seq = _indices(parent["seq"], total)
    keys = _indices(layer["seq"], total)
    if not np.isin(keys, seq).all():
        raise ValueError("inspection frame missing from LiDAR trajectory")
    bodies = _poses(parent["bodies"], len(seq))
    gauge = _poses(truth["bodies"], total)[seq[0]] @ np.linalg.inv(bodies[0])
    anchor = _poses(layer["map_from_local"][None], 1)[0]
    local = _poses(layer["cameras"], len(keys))
    cameras = _poses(parent["cameras"], len(seq))[np.searchsorted(seq, keys)]
    if not np.allclose(anchor @ local, cameras, rtol=0., atol=1e-6):
        raise ValueError("inspection poses disagree with parent")
    added, sight, support = (layer[k] for k in ("added", "sight", "support"))
    if (any(v.shape != (len(layer["points"]),) for v in (added, sight, support))
            or added.dtype.kind != "b" or support.dtype.kind not in "iu"
            or sight.dtype.kind not in "iu" or np.any((sight < 0) | (sight > 3))
            or np.any((support < 1) | (support > len(keys)))
            or np.any(added & ((sight != 1) | (support < 2)))):
        raise ValueError("invalid inspection admission")
    lidar = _transform(gauge, parent["points"])
    wrist = _transform(gauge @ anchor, layer["points"][added])
    return lidar, wrist, keys


def _interior_distance(points, bounds):
    """Continuous distance to five finite faces, with no wall across the inlet."""
    low, high = np.asarray(bounds, dtype=float)
    if low.shape != (3,) or not np.all(high > low) or not np.isfinite([low, high]).all():
        raise ValueError("invalid duct bounds")
    clipped = np.clip(points, low, high)
    nearest = np.minimum((high-clipped).min(axis=1), (clipped-low)[:, 1:].min(axis=1))
    return np.sqrt(np.sum((points-clipped)**2, axis=1) + nearest**2)


def _errors(distances):
    if not len(distances):
        return None
    return dict(rmse_m=float(np.sqrt(np.mean(distances**2))),
                median_m=float(np.median(distances)), p95_m=float(np.percentile(distances, 95)),
                maximum_m=float(distances.max()))


def _coverage(weights, mask, lidar, wrist):
    total = float(weights[mask].sum())
    before = float(weights[mask & lidar].sum())
    combined = float(weights[mask & (lidar | wrist)].sum())
    return dict(area_m2=total, lidar_m2=before, combined_m2=combined,
                gain_m2=combined-before, lidar_fraction=before/total if total else None,
                combined_fraction=combined/total if total else None)


def score(root, inspection):
    root, inspection = Path(root), Path(inspection)
    params, report = _check_parent(root, inspection)
    truth = _load(root/"evaluation"/"truth.npz", _TRUTH, {"K", "image_shape"})
    parent = _load(root/"lidar"/"estimate.npz", _ESTIMATE)
    ref = _layer(root/"evaluation"/"inspection.npz", _PATCHES)
    layer = _layer(inspection/"inspection.npz", _LOCAL)
    lidar, wrist, keys = _aligned(truth, parent, layer)
    if report["added"] != len(wrist) or report["points"] != len(layer["points"]):
        raise ValueError("inspection count mismatch")
    samples, area = ref["points"], ref["area_m2"]
    n = len(samples)
    views, visible = ref["wrist_by_frame"], ref["lidar_visible"]
    if (not n or samples.shape != (n, 3) or area.shape != (n,) or np.any(area <= 0)
            or ref["face"].shape != (n,) or views.shape != (len(truth["bodies"]), n)
            or any(ref[k].shape != (n,) or ref[k].dtype.kind != "b"
                   for k in ("wrist_visible", "wrist_only", "lidar_visible"))
            or views.dtype.kind != "b" or np.any(views.any(axis=0) != ref["wrist_visible"])
            or np.any(ref["wrist_only"] != (ref["wrist_visible"] & ~visible))):
        raise ValueError("invalid duct reference")
    selected = views[keys].any(axis=0)
    regions = dict(interior=np.ones(n, bool), lidar_visible=visible,
                   wrist_only=ref["wrist_only"], cap=ref["face"] == 4)
    prior = cKDTree(lidar).query(samples)[0]
    extra = cKDTree(wrist).query(samples)[0]
    interior = _interior_distance(wrist, params["duct_bounds_m"])
    nearest = cKDTree(samples).query(wrist)[1]
    measurements = {}
    # Both radii are smaller than the wall thickness. Each patch counts
    # once, regardless of how many overlapping frames contribute points.
    for cm in (1, 2):
        radius = cm/100
        matched = interior <= radius
        wrong_sight = matched & visible[nearest]
        outside = matched & ~visible[nearest] & ~selected[nearest]
        false = int(np.count_nonzero(~matched | wrong_sight | outside))
        measurements[f"{cm}cm"] = dict(
            coverage={k: _coverage(area, mask, prior <= radius, extra <= radius)
                      for k, mask in regions.items()},
            false_supplemental=dict(
                count=false, fraction=false/len(wrist) if len(wrist) else None,
                off_interior=int((~matched).sum()), lidar_visible=int(wrong_sight.sum()),
                outside_selected_views=int(outside.sum())))
    return dict(
        schema_version=1, mode=report["mode"], sensor_digest=params["sensors"],
        comparison="LiDAR alone vs LiDAR plus admitted wrist points, no insertion ablation",
        visibility="nearest 1 cm cell on inner surfaces, continuous LiDAR angular envelope",
        alignment="single first body SE(3), no scale or surface fitting",
        candidates=len(layer["points"]), added=len(wrist), lidar_points=len(lidar),
        new_wrist_visible_after_first_frame_m2=float(area[ref["wrist_visible"] & ~views[0]].sum()),
        residual=dict(added_to_interior=_errors(interior),
                      added_to_scene=_errors(_distance(wrist, truth["boxes"])),
                      lidar_to_scene=_errors(_distance(lidar, truth["boxes"]))),
        measurements=measurements)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("inspection", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args(argv)
    if any(args.output_json.resolve().is_relative_to(p.resolve()) for p in (
            args.root/"sensors", args.root/"lidar", args.root/"evaluation", args.inspection)):
        raise ValueError("score output overlaps inputs")
    document = json.dumps(score(args.root, args.inspection), indent=2, allow_nan=False) + "\n"
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("x", encoding="utf-8") as stream:
        stream.write(document)
    print(document, end="")


if __name__ == "__main__":
    main()
