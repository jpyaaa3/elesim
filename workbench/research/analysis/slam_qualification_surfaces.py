"""Geometry diagnostics for the S07 return and S10 inspection.

Use the same first-body alignment as slam_score for both maps. Visibility is
the union of all truth camera views, including ticks lost by the estimator.
Coverage describes nearby map geometry. Color fidelity, contacts and whether
a given point originated from the camera require separate evidence.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .slam_score import _ESTIMATE, _TRUTH, _load, _poses, _visible


_WALL_BAND = .25
_EDGE = .05


def _errors(signed):
    return dict(median_signed_error_m=float(np.median(signed)) if len(signed) else None,
                p95_abs_error_m=float(np.percentile(abs(signed), 95)) if len(signed) else None)


def _spread(signed):
    width = np.diff(np.percentile(signed, [5, 95]))[0] if len(signed) >= 2 else None
    return dict(points=len(signed), thickness_m=float(width) if width is not None else None,
                **_errors(signed))


def _walls(boxes, points):
    """Only the four vertical walls, excluding floor, ceiling and furniture seams."""
    low, high = boxes[0]
    rows, residuals = {}, []
    for axis, name in enumerate("xy"):
        other = [1-axis, 2]
        uv = points[:, other]
        for side, label in enumerate(("min", "max")):
            plane = boxes[0, side, axis]
            signed = (2*side-1) * (points[:, axis] - plane)
            keep = ((abs(signed) <= _WALL_BAND)
                    & np.all(uv > low[other]+_WALL_BAND, axis=1)
                    & np.all(uv < high[other]-_WALL_BAND, axis=1))
            # Remove the projected footprint of furniture entering the band.
            # The aperture is fixed by truth, independent of the map being scored.
            for a, b in boxes[1:]:
                if a[axis] <= plane+_WALL_BAND and b[axis] >= plane-_WALL_BAND:
                    keep &= ~np.all((uv >= a[other]-_EDGE) & (uv <= b[other]+_EDGE), axis=1)
            residuals.append(signed[keep])
            rows[f"{name}_{label}"] = _spread(residuals[-1])
    rows["all"] = _spread(np.concatenate(residuals))
    return dict(walls=rows, wall_band_m=_WALL_BAND, furniture_margin_m=_EDGE,
                wall_metric="p95 minus p05 of signed outward residuals in fixed wall bands")


def _horizontal(box, side):
    size = box[1, :2] - box[0, :2]
    shape = np.ceil(size / .02)
    if shape.prod() > 250_000:
        raise ValueError("qualification sample budget exceeded")
    cells = np.indices(shape.astype(int)).reshape(2, -1).T
    xy = box[0, :2] + (cells+.5)*size/shape
    return np.column_stack((xy, np.full(len(cells), box[side, 2]))), float(size.prod()/len(cells))


def _marker(wall_x):
    # One footprint of the L, sampled at the centres of painted texels on
    # the +X wall. Exclude the blank interior and any repetitions of the tile.
    z, y = np.mgrid[21:72, 3:48]
    ink = (y < 14) | (z < 32)
    return np.column_stack((np.full(ink.sum(), wall_x), y[ink]/160, z[ink]/160)), 1/160**2


def _objects(truth, boxes, cameras, points):
    if len(boxes) != 9 or boxes[6, 1, 2] >= boxes[7, 1, 2]:
        raise ValueError("expected ordered S10 treads and shelf")
    tree = cKDTree(points)
    objects = {}
    for name, axis, (samples, weight) in (
            ("step_low", 2, _horizontal(boxes[6], 1)),
            ("step_high", 2, _horizontal(boxes[7], 1)),
            ("shelf", 2, _horizontal(boxes[8], 0)),
            ("wall_marker", 0, _marker(boxes[0, 1, 0]))):
        visible = _visible(samples, boxes, cameras, truth["K"], truth["image_shape"])
        probes = samples[visible]
        distance, ids = tree.query(probes)
        near = distance <= .05
        # A remote background point must not provide a step height when
        # the tread is absent. Keep unconditioned distances and recall too.
        signed = points[ids[near], axis] - probes[near, axis]
        n = len(probes)
        objects[name] = dict(
            axis="xyz"[axis], reference_m=float(samples[0, axis]),
            visible_probes=n, visible_m2=n*weight, supported_probes=len(signed),
            covered_m2_5cm=len(signed)*weight,
            coverage_2cm=float(np.mean(distance <= .02)) if n else None,
            coverage_5cm=float(np.mean(near)) if n else None,
            p95_m=float(np.percentile(distance, 95)) if n and len(points) else None,
            **_errors(signed))
    return dict(objects=objects, object_metric="nearest 3D map distance for every visible probe, "
                "signed axis errors only within 5 cm, shelf underside and marker footprint")


def score(truth_file: Path, estimate_file: Path, case: str) -> dict:
    """Evaluate a single graph or raw map, with no refit of walls or objects."""
    if case not in ("S07", "S10"):
        raise ValueError("expected S07 or S10")
    truth = _load(truth_file, _TRUTH, {"K", "image_shape"})
    estimate = _load(estimate_file, _ESTIMATE, {"camera_seq"})
    boxes = truth["boxes"].astype(float)
    if (boxes.ndim != 3 or boxes.shape[1:] != (2, 3) or not 1 <= len(boxes) <= 64
            or np.any(boxes[:, 0] >= boxes[:, 1])
            or (case == "S10" and not {"K", "image_shape"} <= truth.keys())):
        raise ValueError("invalid qualification geometry")
    total = len(truth["bodies"])
    seq = estimate["seq"]
    if (not 1 <= total <= 5000 or seq.ndim != 1 or seq.dtype.kind not in "iu"
            or np.any(seq < 0) or np.any(seq >= total) or np.any(seq[1:] <= seq[:-1])):
        raise ValueError("expected increasing frame indices")
    bodies = _poses(truth["bodies"], total)
    cameras = _poses(truth["cameras"], total)
    tracked = _poses(estimate["bodies"], len(seq))
    points = estimate["points"]
    if points.ndim != 2 or points.shape[1:] != (3,) or (not len(seq) and len(points)):
        raise ValueError("invalid qualification map")
    if len(seq):
        gauge = bodies[seq[0]] @ np.linalg.inv(tracked[0])
        points = points @ gauge[:3, :3].T + gauge[:3, 3]
    result = _walls(boxes, points) if case == "S07" else _objects(truth, boxes, cameras, points)
    return dict(case=case, first_seq=int(seq[0]) if len(seq) else None, points=len(points), **result)
