"""Compare four LiDAR point sets on the straight duct and three noise levels.

From the checkout with NumPy and SciPy available:
    BASE=workbench/evidence/generated/slam/dev-20261230-02
    python3 -m workbench.research.analysis.slam_cloud_quality "$BASE" "$BASE/vent-cloud-quality.json"

Only read lidar/estimate.npz, supported/estimate.npz and evaluation/truth.npz.
The two spatial filters use SciPy implementations of common radius outlier
and statistical outlier rules. No Open3D dependency or equivalence claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .slam_score import _ESTIMATE, _TRUTH, _distance, _load, _poses


_CASES = ("vent-02", "vent-noise-01", "vent-noise-02", "vent-noise-03")
_TOLERANCE = .02


def radius(points):
    # query_ball_point includes the point itself.
    count = cKDTree(points).query_ball_point(points, .10, return_length=True)
    return points[count >= 4]


def statistical(points):
    if len(points) < 21:
        raise ValueError("need 20 other neighbours")
    distances = cKDTree(points).query(points, k=21)[0][:, 1:].mean(axis=1)
    return points[distances <= distances.mean() + 2*distances.std(ddof=1)]


def _front(boxes, plates):
    """Area quadrature on exposed front faces, independent of measured rays."""
    centres, weights = [], []
    for low, high in plates:
        dy, dz = (high-low)[1:]
        ny, nz = round(dy/.01), round(dz/.01)
        if low[0] != plates[0, 0, 0] or ny < 1 or nz < 1 or ny*nz > 250_000:
            raise ValueError("invalid front plate layout")
        y, z = np.indices((ny, nz)).reshape(2, -1)
        centres.append(np.column_stack((np.full(len(y), low[0]),
                                        low[1] + (y+.5)*dy/ny, low[2] + (z+.5)*dz/nz)))
        weights.append(np.full(len(y), dy*dz/(ny*nz)))
    points = np.concatenate(centres)
    # Synthetic radar_joint and continuous angular envelope from pipe.py.
    origin = np.array([.28945, 0., -.046825])
    rays = points - origin
    local = rays @ Rotation.from_euler("y", 2.8782).as_matrix()
    pitch = np.arctan2(local[:, 2], np.linalg.norm(local[:, :2], axis=1))
    visible = (pitch >= -.62) & (pitch <= .8)
    inv = 1/np.where(np.abs(rays) < 1e-12, 1e-12, rays)
    for low, high in boxes[1:]:
        if low[0] >= points[0, 0]:
            continue  # Only solids in front of the common plane can occlude it.
        a, b = (low-origin)*inv, (high-origin)*inv
        near, far = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
        visible &= ~((far > 0.) & (near <= far) & (near < 1.))
    if not visible.any():
        raise ValueError("no front surface in the nominal LiDAR field of view")
    return points[visible], np.concatenate(weights)[visible]


def _metrics(points, boxes, surfaces):
    d = _distance(points, boxes)
    result = dict(points=len(points), median_m=float(np.median(d)) if len(d) else None,
                  p95_m=float(np.percentile(d, 95)) if len(d) else None,
                  precision_2cm=float(np.mean(d <= _TOLERANCE)) if len(d) else None)
    tree = cKDTree(points)
    for name, (centres, area) in surfaces.items():
        seen = tree.query(centres)[0] <= _TOLERANCE
        result[name] = dict(reference_m2=float(area.sum()), covered_m2=float(area[seen].sum()),
                            recall_2cm=float(area[seen].sum()/area.sum()))
    return result


def score(root):
    root = Path(root)
    truth = _load(root/"evaluation/truth.npz", _TRUTH, {"K", "image_shape"})
    first, supported = (_load(root/mode/"estimate.npz", _ESTIMATE)
                        for mode in ("lidar", "supported"))
    boxes, seq = truth["boxes"], first["seq"]
    if (boxes.shape != (16, 2, 3) or np.any(boxes[:, 0] >= boxes[:, 1])
            or not np.allclose(truth["bodies"], np.eye(4))
            or seq.ndim != 1 or not len(seq) or seq.dtype.kind not in "iu"
            or np.any(seq < 0) or np.any(seq >= len(truth["bodies"]))
            or np.any(seq[1:] <= seq[:-1])
            or any(not np.array_equal(first[k], supported[k]) for k in ("seq", "bodies"))):
        raise ValueError("expected a stationary duct and identical tracked trajectories")
    # In pipe.py plates 6..9 form the metal rim, 12..15 the surrounding wall.
    surfaces = dict(rim=_front(boxes, boxes[6:10]), wall=_front(boxes, boxes[12:16]))
    gauge = np.linalg.inv(_poses(first["bodies"], len(seq))[0])
    raw, temporal = first["points"], supported["points"]
    if (any(p.ndim != 2 or p.shape[1] != 3 or len(p) > 500_000 for p in (raw, temporal))
            or np.any(cKDTree(raw).query(temporal)[0] > 1e-9)):
        raise ValueError("expected retained raw points in the same map frame")

    def measure(p, seconds):
        aligned = p @ gauge[:3, :3].T + gauge[:3, 3]
        return dict(_metrics(aligned, boxes, surfaces), filter_s=seconds)

    results = dict(raw=measure(raw, 0.), supported=measure(temporal, None))
    for name, method in (("radius", radius), ("statistical", statistical)):
        times = []
        for _ in range(3):
            start = perf_counter()
            filtered = method(raw)
            times.append(perf_counter()-start)
        results[name] = measure(filtered, float(np.median(times)))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args(argv)
    if any(args.output_json.resolve().is_relative_to((args.base/name).resolve()) for name in _CASES):
        raise ValueError("output overlaps evidence")
    report = dict(
        schema_version=1, radius=">=3 other points in 0.10 m",
        statistical="mean distance to 20 other points <= global mean + 2 sample SD",
        supported="precomputed 40 mm cells witnessed by at least three distinct frames",
        alignment="first tracked body SE(3), no scale or surface fit",
        precision="Euclidean distance to nearest scene box surface <= 2 cm",
        recall="front area within 2 cm of points, 1 cm patches in continuous visible LiDAR FOV",
        timing="median of 3 CPU calls including tree construction, supported time unmeasured",
        cases={name: score(args.base/name) for name in _CASES})
    document = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output_json.open("x", encoding="utf-8") as output:
        output.write(document)
    print(document, end="")


if __name__ == "__main__":
    main()
