"""One-way error to the complete painted room and vent, in published world axes.

Map points each get one vote. The LiDAR visual mesh gets three interior
samples per face, weighted by one third of its area. An independent triangle
intersection test counts transverse crossings, excluding coplanar contact.
The wrist supplement, collision shells and any fitted alignment are excluded.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from elesim_protocol.environment_artifact import EnvironmentArtifact
from . import slam_vent_visibility as visibility


_DISTANCE = .05
_EPS = 1e-9  # metres, for the two plane-side tests and finite overlap length


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _normals(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    cross = np.cross(b-a, c-a)
    lengths = np.linalg.norm(cross, axis=1)
    if not len(lengths) or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("expected finite nondegenerate triangle meshes")
    return cross / lengths[:, None], lengths * .5


def _nearest(points, reference):
    """Exact distance to the closed triangles, including edges and corners."""
    normals, _ = _normals(reference)
    best = np.full(len(points), np.inf)
    nearest = np.full(len(points), -1, np.int64)
    # The reference room is small. Loop over its faces, never allocate a
    # points × faces tensor, and skip boxes beyond the current upper bound.
    for index, (triangle, normal) in enumerate(zip(reference, normals, strict=True)):
        lower = points - points.clip(triangle.min(axis=0), triangle.max(axis=0))
        ids = np.flatnonzero(_dot(lower, lower) < best)
        if not len(ids):
            continue
        target = points[ids]
        inside = np.ones(len(ids), bool)
        edge_distance = np.full(len(ids), np.inf)
        for start, end in zip(triangle, np.roll(triangle, -1, axis=0)):
            edge = end - start
            offset = target - start
            inside &= _dot(offset, np.cross(normal, edge)) >= 0.
            t = (_dot(offset, edge) / (edge @ edge)).clip(0., 1.)
            residual = offset - t[:, None] * edge
            np.minimum(edge_distance, _dot(residual, residual), out=edge_distance)
        plane = _dot(target - triangle[0], normal)
        distance2 = np.where(inside, plane**2, edge_distance)
        use = distance2 < best[ids]
        best[ids[use]], nearest[ids[use]] = distance2[use], index
    if np.any(nearest < 0):
        raise ValueError("missing reference for surface samples")
    return np.sqrt(best), nearest


def _section(vertices, signed, direction):
    """Project each triangle's plane cut onto the common intersection line."""
    pos = _dot(vertices, direction[:, None, :])
    other = np.roll(signed, -1, axis=1)
    use = signed * other <= 0.
    t = np.divide(signed, signed - other, out=np.zeros_like(signed), where=use)
    cut = pos + t * (np.roll(pos, -1, axis=1) - pos)
    return np.where(use, cut, np.inf).min(axis=1), np.where(use, cut, -np.inf).max(axis=1)


def _crossings(triangles, reference):
    """Largest two-sided vertex extent beyond a crossed reference plane.

    Require both open triangles to intersect on a segment of positive length.
    A near miss beside a finite wall, touching an edge, and coplanar overlap
    are excluded. A reconstructed face can count at most once.
    """
    normals, _ = _normals(triangles)
    target_normals, _ = _normals(reference)
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    extent = np.zeros(len(triangles))
    witness = np.full(len(triangles), -1, np.int64)
    for index, (target, normal) in enumerate(zip(reference, target_normals, strict=True)):
        ids = np.flatnonzero(((hi >= target.min(axis=0)) & (lo <= target.max(axis=0))).all(axis=1))
        if not len(ids):
            continue
        face = triangles[ids]
        a = _dot(face - target[0], normal)
        b = _dot(target - face[:, :1], normals[ids, None, :])
        depth = np.minimum(a.max(axis=1), -a.min(axis=1))
        use = ((depth > np.maximum(_EPS, extent[ids])) &
               (b.max(axis=1) > _EPS) & (b.min(axis=1) < -_EPS))
        if not use.any():
            continue
        ids, face = ids[use], face[use]
        axis = np.cross(normals[ids], normal)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        start, end = _section(face, a[use], axis)
        low, high = _section(target, b[use], axis)
        hit = np.minimum(end, high) - np.maximum(start, low) > _EPS
        extent[ids[hit]], witness[ids[hit]] = depth[use][hit], index
    return extent, witness


def _errors(distance, weights=None):
    levels = [.50, .95, .99]
    if weights is None:
        quantiles = np.quantile(distance, levels)
    else:
        order = distance.argsort()
        cumulative = weights[order].cumsum()
        quantiles = distance[order[np.searchsorted(cumulative, np.array(levels)*cumulative[-1])]]
    p50, p95, p99 = map(float, quantiles)
    return dict(samples=len(distance), p50_m=p50, p95_m=p95, p99_m=p99,
                max_m=float(distance.max()), rmse_m=float(np.sqrt(np.average(distance**2, weights=weights))),
                at_least_5cm_fraction=float(np.average(distance >= _DISTANCE, weights=weights)))


def _score(points, triangles, reference):
    _, area = _normals(triangles)
    # Three symmetric (2/3, 1/6, 1/6) barycentric quadrature locations.
    samples = .5 * (triangles + triangles.mean(axis=1, keepdims=True))
    point_distance, point_target = _nearest(points, reference)
    mesh_distance, mesh_target = _nearest(samples.reshape(-1, 3), reference)
    extent, witness = _crossings(triangles, reference)
    weights = np.repeat(area / 3., 3)
    result = dict(map_points=_errors(point_distance),
                  base_mesh=dict(faces=len(area), area_m2=float(area.sum()),
                                 **_errors(mesh_distance, weights)))
    result["map_points"]["at_least_5cm_points"] = int((point_distance >= _DISTANCE).sum())
    result["base_mesh"]["at_least_5cm_area_m2"] = float(weights[mesh_distance >= _DISTANCE].sum())

    def crossing(mask):
        return dict(faces=int(mask.sum()), face_fraction=float(mask.mean()),
                    whole_face_area_m2=float(area[mask].sum()),
                    whole_face_area_fraction=float(area[mask].sum()/area.sum()))

    result["crossing"] = dict(any=crossing(witness >= 0), at_least_5mm=crossing(extent >= .005),
                              at_least_5cm=crossing(extent >= _DISTANCE),
                              max_two_sided_extent_m=float(extent.max()))
    point_rows = ((i, *xyz, point_target[i], point_distance[i]) for i, xyz in enumerate(points))
    face_rows = ((i, value, *targets, *errors, witness[i], extent[i])
                 for i, (value, targets, errors) in enumerate(zip(
                     area, mesh_target.reshape(-1, 3), mesh_distance.reshape(-1, 3), strict=True)))
    return result, point_rows, face_rows


def measure(pair, reference):
    scene = EnvironmentArtifact.load(reference)
    if (scene.scene_id != "synthetic_painted_vent" or scene.inspection_file is not None
            or scene.calibration_id != "synthetic-painted-vent-v1"):
        raise ValueError("expected the painted vent reference environment")
    original = visibility._triangles(scene.visual_file)
    # Share the pair integrity checks, including map hashes, operator placement,
    # collision identity, estimated origins and both base visuals. No alignment
    # is estimated from the scores, including when the fixed pose has drifted.
    summary, cloud, base, _, _, _, _, _ = visibility._load(pair, noisy=True)
    result, point_rows, face_rows = _score(cloud, base, original)
    result.update(reference_revision=scene.revision, reference_faces=len(original),
                  reference_visual_sha256=sha256(scene.visual_file.read_bytes()).hexdigest(),
                  revisions={key: summary[key]["revision"] for key in ("blind", "full")},
                  sensor_digest=summary["original"], world_from_map=summary["world_from_map"],
                  threshold_m=_DISTANCE, crossing_epsilon_m=_EPS,
                  scope="One-way Euclidean distance to all reference visual triangles in world metres. "
                        "One vote per integrated point, three symmetric samples per reconstructed "
                        "LiDAR face weighted by area. No wrist or collision mesh. Crossings require "
                        "overlapping interior plane cuts. Extent is the smaller vertex excursion on "
                        "the two sides of a crossed plane. Crossing area counts whole affected faces.")
    return result, point_rows, face_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="painted-room/scene.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if any(args.output.resolve().is_relative_to(path.resolve())
           for path in (args.pair, args.reference.parent)):
        raise ValueError("output must be outside the input trees")
    if args.output.exists():
        raise FileExistsError(args.output)
    result, points, faces = measure(args.pair, args.reference)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"points.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "x_m", "y_m", "z_m", "nearest_face", "distance_m"))
        writer.writerows(points)
    with (args.output/"faces.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "area_m2", "nearest_0", "nearest_1", "nearest_2",
                         "distance_0_m", "distance_1_m", "distance_2_m",
                         "crossed_face_or_minus_1", "two_sided_extent_m"))
        writer.writerows(faces)
    (args.output/"report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
