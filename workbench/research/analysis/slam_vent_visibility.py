"""Independent line-of-sight score for the straight vent and the fixed Go2.

Only the finished vent_live_pair maps and environments are read. The analytical
reference covers the four inner walls and the end cap, excluding the flange.
Occlusion means the segment from the fixed emitter misses the clear aperture.
Sparse sampling, robot self-occlusion and lighting are separate effects.
With --noisy the fixture is still fixed. Estimated motion is measured against
that fixture without realigning the trajectory, the mesh or the point cloud.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from elesim_protocol.environment_artifact import EnvironmentArtifact, _visual


# World metres from the straight vent fixture. The emitter is radar_joint in
# the mounted physics URDF. These constants are never passed to registration.
_LOW = np.array([.84, -.17, .29])
_RAISED = np.array([.84, -.17, .36])
_HIGH = np.array([2.14, .17, .66])
_EMITTER = np.array([.28945, 0., .32 - .046825])
_STEP = .005
_DISTANCE = .05


def _sides(low):
    return (("floor", 2, low[2]), ("ceiling", 2, _HIGH[2]),
            ("negative_y", 1, low[1]), ("positive_y", 1, _HIGH[1]), ("cap", 0, _HIGH[0]))


def _hidden(points, low=_LOW):
    # Between aperture and target the rectangular tunnel is convex. Only
    # the front rim can block these rays. A tangent grazes the boundary.
    fraction = (low[0] - _EMITTER[0]) / (points[:, 0] - _EMITTER[0])
    rim = _EMITTER[1:] + fraction[:, None] * (points[:, 1:] - _EMITTER[1:])
    return ((rim < low[1:]) | (rim > _HIGH[1:])).any(axis=1)


def _reference(low=_LOW):
    count = np.rint((_HIGH-low) / _STEP).astype(int)
    if not np.allclose(count * _STEP, _HIGH-low):
        raise ValueError("fixture dimensions must be a whole number of cells")
    points, labels = [], []
    for name, axis, value in _sides(low):
        shape = count.copy()
        shape[axis] = 1
        p = low + (np.indices(shape).reshape(3, -1).T + .5) * _STEP
        p[:, axis] = value
        points.append(p)
        labels.extend([name]*len(p))
    return np.vstack(points), np.asarray(labels)


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _close(points, triangles):
    """Exact closed point-to-triangle tolerance test on corresponding rows."""
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    norm2 = _dot(normal, normal)
    within = (norm2 > 0) & (_dot(points-a, normal)**2 <= _DISTANCE**2 * norm2)
    edge_hit = np.zeros(len(points), bool)
    for start, end in ((a, b), (b, c), (c, a)):
        offset, edge = points-start, end-start
        within &= _dot(np.cross(edge, offset), normal) >= 0.
        length2 = _dot(edge, edge)
        t = np.divide(_dot(offset, edge), length2, out=np.zeros_like(length2), where=length2 > 0)
        delta = offset - t.clip(0., 1.)[:, None] * edge
        edge_hit |= _dot(delta, delta) <= _DISTANCE**2
    return within | edge_hit


def _covered(points, triangles):
    if not len(triangles):
        return np.zeros(len(points), bool)
    # A nearby centroid is a sufficient witness. For remaining cells test
    # all triangles whose bounding spheres reach them, including long faces.
    centers = triangles.mean(axis=1)
    found = cKDTree(centers).query(points)[0] <= _DISTANCE
    remaining = np.flatnonzero(~found)
    if not len(remaining):
        return found
    tree = cKDTree(points[remaining])
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1) + _DISTANCE
    counts = tree.query_ball_point(centers, radii, return_length=True)
    ids = np.flatnonzero(counts)
    # Bound pair storage even for a large face spanning the complete duct.
    total = counts[ids].cumsum()
    start = 0
    while start < len(ids):
        stop = int(np.searchsorted(total, total[start] + 100_000, side="right"))
        batch = ids[start:stop]
        rows = tree.query_ball_point(centers[batch], radii[batch])
        i = remaining[np.concatenate(rows)]
        j = np.repeat(batch, counts[batch])
        use = ~found[i]
        remaining_ids = i[use]
        supported = _close(points[remaining_ids], triangles[j[use]])
        found[remaining_ids[supported]] = True
        start = stop
    return found


def _nearest_wall(points, low=_LOW):
    """Projection onto the five finite rectangles, without a phantom front lid."""
    closest = np.empty_like(points)
    best = np.full(len(points), np.inf)
    for _, axis, value in _sides(low):
        projected = points.clip(low, _HIGH)
        projected[:, axis] = value
        error = np.linalg.norm(projected - points, axis=1)
        use = error < best
        closest[use], best[use] = projected[use], error[use]
    return closest, best


def _precision(triangles, observed, low=_LOW):
    """Area-weighted three-point quadrature on the visual supplement only."""
    if not len(triangles):
        return dict(faces=0, area_m2=0., p95_m=None, hidden_hit_fraction=None,
                    hidden_hit_area_m2=0., observed_hidden_hit_area_m2=0.)
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1) * .5
    if not area.sum() > 0:
        raise ValueError("empty inspection surface")
    # Symmetric barycentric positions (2/3, 1/6, 1/6) and permutations.
    samples = .5 * (triangles + triangles.mean(axis=1, keepdims=True))
    closest, distances = _nearest_wall(samples.reshape(-1, 3), low)
    weights = np.repeat(area / 3., 3)
    order = np.argsort(distances)
    p95 = order[np.searchsorted(weights[order].cumsum(), .95 * area.sum())]
    hit = _hidden(closest, low) & (distances <= _DISTANCE)
    return dict(faces=len(area), area_m2=float(weights.sum()), p95_m=float(distances[p95]),
                hidden_hit_fraction=float(np.average(hit, weights=weights)),
                hidden_hit_area_m2=float(weights[hit].sum()),
                observed_hidden_hit_area_m2=float(weights[hit & np.repeat(observed, 3)].sum()))


def _longest(present):
    edges = np.flatnonzero(np.diff(np.r_[False, present, False]))
    return float(np.max(edges[1::2] - edges[::2], initial=0) * _STEP)


def _coverage(points, labels, masks, low=_LOW):
    hidden = _hidden(points, low)
    regions = dict(interior=np.ones(len(points), bool), exposed=~hidden, hidden=hidden)
    for name, _, _ in _sides(low):
        regions["hidden_" + name] = hidden & (labels == name)
    # A visible entrance lip or a side wall can be within the distance
    # tolerance of a hidden floor cell. Report an inset footprint separately.
    inset = np.minimum(points[:, :2]-low[:2], _HIGH[:2]-points[:, :2])
    regions["hidden_floor_inset"] = regions["hidden_floor"] & (inset > _DISTANCE).all(axis=1)
    result = {}
    for key, region in regions.items():
        n = int(region.sum())
        row = dict(samples=n, area_m2=n * _STEP**2)
        for method, mask in masks.items():
            count = int((mask & region).sum())
            row[method] = dict(samples=count, area_m2=count * _STEP**2, fraction=count/n if n else None)
        result[key] = row

    # Longest continuous run of axial bands with any supported shadow cell.
    # The terminal cap has no longitudinal extent and is excluded here.
    use = hidden & (labels != "cap")
    bins = np.floor((points[use, 0]-low[0])/_STEP).astype(int)
    totals = np.bincount(bins)
    counts = {name: np.bincount(bins[mask[use]], minlength=len(totals))
              for name, mask in masks.items()}
    profile = [dict(start_m=i*_STEP, end_m=(i+1)*_STEP, hidden_samples=int(n),
                    **{name: int(count[i]) for name, count in counts.items()})
               for i, n in enumerate(totals)]
    for name, count in counts.items():
        result["hidden"][name].update(longest_any_m=_longest(count > 0),
                                       longest_half_m=_longest((totals > 0) & (2*count >= totals)))
    return result, profile


def _read(path):
    return json.loads(path.read_bytes())


def _triangles(path):
    vertices, faces = _visual(path.read_bytes())
    return vertices[faces]


def _drift(seq, stamps, world_bodies, origins, reference):
    """Score one emitter position per tracked scan, independent of ray density."""
    n = len(world_bodies)
    if (seq.shape != (n,) or seq.dtype.kind not in "iu" or not n or seq[0] < 0
            or np.any(seq[1:] <= seq[:-1]) or stamps.shape != (n,)
            or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0)):
        raise ValueError("invalid tracked frame IDs or capture timestamps")
    # The map stores one origin per retained point. Some scans contribute no
    # new surface cells at all. Use the fixed radar_joint lever arm at every
    # body pose, even for missing images and empty contributions.
    lever = _EMITTER - reference[:3, 3]
    estimated = world_bodies[:, :3, :3] @ lever + world_bodies[:, :3, 3]
    delta = estimated - _EMITTER
    offset = np.linalg.norm(delta, axis=1)
    translation = np.linalg.norm(world_bodies[:, :3, 3] - reference[:3, 3], axis=1)
    rotation = np.rad2deg(Rotation.from_matrix(world_bodies[:, :3, :3]).magnitude())
    # Both straight-duct fixtures use instantaneous Sim scans. Suppressing
    # the fixed-base threshold must not admit unrelated ray origins.
    if cKDTree(estimated).query(origins)[0].max() > 1e-6:
        raise ValueError("map ray origin inconsistent with estimated radar_joint")

    def stats(values):
        i = int(np.argmax(values))
        return dict(rmse=float(np.sqrt(np.mean(values**2))), p95=float(np.percentile(values, 95)),
                    max=float(values[i]), peak_seq=int(seq[i]), peak_timestamp_s=float(stamps[i]),
                    final=float(values[-1]))

    report = dict(tracked=n, emitter_offset_m=stats(offset), body_translation_m=stats(translation),
                  body_rotation_deg=stats(rotation), emitter_over_grid=int((offset > _STEP).sum()),
                  body_over_grid=int((translation > _STEP).sum()), frame_file="drift.csv",
                  coordinates="World metres, estimated minus the nominal fixed emitter. "
                              "No trajectory fitting or drift correction.")
    rows = [dict(frame_index=i, seq=int(seq[i]), timestamp_s=float(stamps[i]),
                 elapsed_s=float(stamps[i]-stamps[0]), emitter_offset_m=float(offset[i]),
                 body_translation_m=float(translation[i]), body_rotation_deg=float(rotation[i]),
                 **{f"{name}_{axis}_m": float(v) for name, values in (
                     ("reference", _EMITTER), ("estimated", estimated[i]), ("delta", delta[i]))
                    for axis, v in zip("xyz", values)}) for i in range(n)]
    return report, rows


def _load(pair, *, noisy):
    summary = _read(pair/"comparison.json")
    transform = np.eye(4)
    transform[2, 3] = .32
    if (not np.array_equal(summary["world_from_map"], transform)
            or summary["alignment"] != "operator-xyz-yaw-unverified" or summary["icp_points"] != 3072):
        raise ValueError("expected the fixed-base straight vent placement")
    scenes = {}
    for key in ("full", "blind"):
        root = pair/key/"environment"
        scene = EnvironmentArtifact.load(root/"bundle/scene.json")
        report = _read(root/"report.json")
        if (scene.sensor != "lidar" or scene.revision != summary[key]["revision"]
                or scene.revision != report["revision"]
                or not np.array_equal(_read(root/"bundle/scene.json")["world_from_map"], transform)
                or sha256(scene.collision_file.read_bytes()).hexdigest() != summary[key]["collision_sha256"]
                or report["sensor_digest"] != summary[key]["sensor_digest"]):
            raise ValueError("environment differs from paired replay")
        scenes[key] = scene
    full, blind = scenes["full"], scenes["blind"]
    if (blind.inspection_file is not None or full.calibration_id != blind.calibration_id
            or full.collision_file.read_bytes() != blind.collision_file.read_bytes()):
        raise ValueError("expected identical LiDAR geometry and no blind inspection")
    root = pair/"full/map"
    report = _read(pair/"full/environment/report.json")
    for name in ("estimate.npz", "rays.npz", "report.json"):
        if sha256((root/name).read_bytes()).hexdigest() != report["input_sha256"][name]:
            raise ValueError("map differs from exported environment")
    if not (_read(root/"report.json")["sensor_digest"] == summary["original"]
            == report["sensor_digest"]):
        raise ValueError("unexpected full sensor digest")
    with np.load(root/"estimate.npz", allow_pickle=False) as archive:
        bodies = archive["bodies"]
        points = archive["points"] + transform[:3, 3]
        if noisy:
            seq = archive["seq"]
    with np.load(root/"rays.npz", allow_pickle=False) as rays:
        origins = rays["origins"] + transform[:3, 3]
        stamps = rays["timestamps"]
    for scene in scenes.values():
        trajectory = _read(scene.trajectory_file)
        if (not np.array_equal(trajectory["timestamps"], stamps)
                or not np.array_equal(trajectory["world_from_body"], transform @ bodies)):
            raise ValueError("paired trajectory differs from the full map")
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or origins.shape != points.shape
            or not np.isfinite(points).all() or not np.isfinite(origins).all()):
        raise ValueError("invalid surface points or map ray origins")
    drift = float(np.linalg.norm(origins - _EMITTER, axis=1).max())
    strict = drift <= _STEP and np.max(np.linalg.norm(bodies[:, :3, 3], axis=1)) <= _STEP
    diagnostics, rows = None, []
    if noisy:
        diagnostics, rows = _drift(seq, stamps, transform @ bodies, origins, transform)
        diagnostics["strict_gate_passed"] = bool(strict)
    elif not strict:
        raise ValueError("expected fixed Go2 and nominal radar_joint within one sample cell")
    base = _triangles(blind.visual_file)
    if not np.array_equal(base, _triangles(full.visual_file)):
        raise ValueError("base visual triangles changed")
    extra, observed = np.empty((0, 3, 3)), np.empty(0, bool)
    if full.inspection_file is not None:
        extra = _triangles(full.inspection_file)
        observed = np.frombuffer((full.inspection_file.parent/"observed.u8").read_bytes(), np.uint8).astype(bool)
    if len(extra) != summary["inspection"]["faces"]:
        raise ValueError("unexpected inspection face count")
    return summary, points, base, extra, observed, drift, diagnostics, rows


def _measure(pair, *, raised, noisy):
    summary, cloud, base, extra, observed, drift, diagnostics, rows = _load(pair, noisy=noisy)
    low = _RAISED if raised else _LOW
    points, labels = _reference(low)
    blind = _covered(points, base)
    wrist = _covered(points, extra)
    masks = dict(map_points=cKDTree(cloud).query(points)[0] <= _DISTANCE, blind=blind,
                 full=blind | wrist, inspection=wrist, added=wrist & ~blind,
                 textured_inspection=_covered(points, extra[observed]))
    coverage, profile = _coverage(points, labels, masks, low)
    aperture = dict(front=low[0], cap=_HIGH[0], low_y=low[1], high_y=_HIGH[1],
                    low_z=low[2], high_z=_HIGH[2], width=_HIGH[1]-low[1],
                    height=round(_HIGH[2]-low[2], 6))
    result = dict(fixture="straight_duct_raised" if raised else "straight_duct_v1",
                  raised=raised, aperture_m=aperture, sensor_digest=summary["original"],
                  revisions={k: summary[k]["revision"] for k in ("full", "blind")},
                  emitter_world_m=_EMITTER.tolist(), max_estimated_origin_offset_m=drift,
                  grid_m=_STEP, tolerance_m=_DISTANCE, coverage=coverage,
                  inspection=_precision(extra, observed, low),
                  scope="Fixed emitter and aperture occlusion only. Lighting, self-occlusion and "
                        "angular sampling gaps do not define the reference shadow. "
                        "Mesh proximity includes triangle edges. Area precision uses three samples "
                        "per inspection face. Axial runs exclude the cap.")
    if noisy:
        result.update(noisy=True, drift=diagnostics)
    return result, profile, rows


def measure(pair, *, raised=False, noisy=False):
    """Return the score and axial coverage profile, keeping the default fixed-base gate."""
    report, profile, _ = _measure(pair, raised=raised, noisy=noisy)
    return report, profile


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raised", action="store_true",
                        help="assume the .36 m lower lip of the .34 x .30 m aperture (default .29 m)")
    parser.add_argument("--noisy", action="store_true",
                        help="score estimated drift on the fixed fixture instead of rejecting it over 5 mm")
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(args.pair.resolve()):
        raise ValueError("output must be outside the replay pair")
    if args.output.exists():
        raise FileExistsError(args.output)
    report, profile, drift = _measure(args.pair, raised=args.raised, noisy=args.noisy)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("profile.csv", profile), ("drift.csv", drift)):
        if rows:
            with (args.output/name).open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    (args.output/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
