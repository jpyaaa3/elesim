"""Conservative LiDAR visibility for an independent wrist inspection layer."""
from __future__ import annotations

from enum import IntEnum

import numpy as np
from scipy.spatial import cKDTree


class Sight(IntEnum):
    UNKNOWN = 0
    HIDDEN = 1
    FREE = 2
    COVERED = 3


def _ray_candidates(triangles, origins, rays, ranges, voxel):
    """Traverse a shared triangle AABB hierarchy with bounded ray/node batches.

    A moving sensor can have one distinct origin per hit. A tree over faces
    avoids repeating a full face pass for every origin. The final segment
    test still uses the exact origin, including for a single isolated ray.
    """
    order = cKDTree(triangles.mean(axis=1), leafsize=4).indices
    padding = max(1e-10, voxel * 1e-7)
    lower = triangles.min(axis=1)[order] - padding
    upper = triangles.max(axis=1)[order] + padding
    levels = [(lower, upper)]
    while len(lower) > 1:
        first = np.arange(0, len(lower), 2)
        lower = np.minimum.reduceat(lower, first, axis=0)
        upper = np.maximum.reduceat(upper, first, axis=0)
        levels.append((lower, upper))

    # Expanded bounds keep parallel rays on the edges inside the slab.
    inverse = np.divide(1., rays, out=np.full_like(rays, 1e30), where=rays != 0)
    batch = 16384
    for start in range(0, len(rays), batch):
        ids = np.arange(start, min(start + batch, len(rays)))
        pending = [(len(levels)-1, np.zeros_like(ids), ids)]
        while pending:
            depth, nodes, r = pending.pop()
            lower, upper = levels[depth]
            near = np.full(len(r), .01)
            far = ranges[r] - voxel
            for axis in range(3):
                eye, inv = origins[r, axis], inverse[r, axis]
                a = (lower[nodes, axis] - eye) * inv
                b = (upper[nodes, axis] - eye) * inv
                np.maximum(near, np.minimum(a, b), out=near)
                np.minimum(far, np.maximum(a, b), out=far)
            overlap = near <= far
            if not overlap.any():
                continue
            nodes, r = nodes[overlap], r[overlap]
            if not depth:
                yield order[nodes], r
                continue
            for pos in range(0, len(r), batch):
                child = np.repeat(nodes[pos:pos+batch] * 2, 2)
                child[1::2] += 1
                valid = child < len(levels[depth-1][0])
                pending.append((depth-1, child[valid], np.repeat(r[pos:pos+batch], 2)[valid]))


def _foreground_support(tree, crossing, endpoints, normals, voxel):
    """Require a dense patch of distinct returns, excluding the piercing ray."""
    if tree.n < 5:
        return np.zeros(len(crossing), dtype=bool)
    distance, nearest = tree.query(crossing, k=5)
    samples = tree.data[nearest]
    offset = np.einsum('ijk,ik->ij', samples - crossing[:, None], normals)
    unrelated = (abs(offset) > voxel/2) | np.all(samples == endpoints[:, None], axis=2)
    distance[unrelated] = np.inf
    distance.sort(axis=1)
    first, fourth = distance[:, 0], distance[:, 3]
    # Four measured neighbours within half a 2-by-1 cell diagonal support
    # an ordinary raster patch. A crossing in a sampling void (e.g. the
    # centre of a ring of equidistant hits) must still veto the triangle.
    spacing = np.minimum(voxel, fourth)
    return (fourth <= np.sqrt(1.25)*voxel*(1.+1e-8)) & (first <= spacing/np.sqrt(2.))


def unobstructed_faces(vertices, faces, origins, hits, voxel):
    """Veto unsupported triangles crossing measured first-return segments.

    A nearer, densely sampled surface can contradict a more distant ray
    (different scans, multiple returns or quantization). Keep the direct
    measurements only inside their local sampling footprint. Never excuse
    an unsupported bridge simply because only one ray crossed it.
    """
    hits = np.asarray(hits, dtype=float)
    origins = np.broadcast_to(np.asarray(origins, dtype=float), hits.shape)
    keep = np.ones(len(faces), bool)
    if not len(faces) or not len(hits):
        return keep
    triangles = vertices[faces]
    rays = hits - origins
    ranges = np.linalg.norm(rays, axis=1)
    rays /= np.maximum(ranges[:, None], 1e-9)

    # The circumradius of a right triangle on a voxel-spaced plane is half
    # the cell diagonal. A wider gap is not dense foreground support.
    a, b, c = triangles.transpose(1, 0, 2)
    sides = np.linalg.norm(triangles[:, [1, 2, 0]] - triangles, axis=2)
    twice_area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    footprint = voxel / np.sqrt(2.) * (1. + 1e-8)
    dense = sides.prod(axis=1) <= 2 * twice_area * footprint
    measured = None
    for f, r in _ray_candidates(triangles, origins, rays, ranges, voxel):
        active = keep[f]
        if not active.any():
            continue
        f, r = f[active], r[active]
        e, g, v = b[f]-a[f], c[f]-a[f], origins[r]-a[f]
        p, q = np.cross(rays[r], g), np.cross(v, e)
        det = np.einsum('ij,ij->i', e, p)
        divisor = np.where(abs(det) > 1e-12, det, 1.)
        u = np.einsum('ij,ij->i', v, p) / divisor
        w = np.einsum('ij,ij->i', rays[r], q) / divisor
        t = np.einsum('ij,ij->i', g, q) / divisor
        across = ((abs(det) > 1e-12) & (u >= -1e-8) & (w >= -1e-8)
                  & (u+w <= 1+1e-8) & (t > .01) & (t < ranges[r] - voxel))
        check = np.flatnonzero(across & dense[f])
        if check.size:
            # Voxel averages can move measured hits into a hole.
            if measured is None:
                measured = cKDTree(np.unique(hits, axis=0))
            idx = r[check]
            crossing = origins[idx] + rays[idx] * t[check, None]
            normals = np.cross(e[check], g[check]) / twice_area[f[check], None]
            supported = _foreground_support(measured, crossing, hits[idx], normals, voxel)
            across[check[supported]] = False
        keep[f[across]] = False
    return keep


def _moving_neighbours(tree, origins, spread, points, unit, radius, cone):
    """Compare each ray with the line from its own origin to a wrist point.

    A direction query about the mean origin is only a broad phase. Changing
    origin by d changes a normalized query by at most 2*d/r. If the excluded
    directions could still affect the closest eight, abstain from shadow
    inference. Bound the work even for coincident points and grazing rays.
    """
    k = min(tree.n, 8)
    depth = min(tree.n, 96)
    angles, idx = tree.query(unit, k=list(range(1, depth+1)))
    rel = points[:, None, :] - origins[idx]
    ranges = np.linalg.norm(rel, axis=2)
    diff = tree.data[idx] - rel / np.maximum(ranges[:, :, None], 1e-9)
    chord = np.linalg.norm(diff, axis=2)
    best = np.argsort(chord, axis=1)[:, :k]
    rows = np.arange(len(points))[:, None]
    angle = chord[rows, best]
    complete = (depth == tree.n) | (
        angles[:, -1] - 2*spread/np.maximum(radius, 1e-9) > np.minimum(cone, angle[:, -1]))
    ids = idx[rows, best]
    # Compare bearings on a common tangent plane through the candidate.
    # Subtracting two normalized directions can move an exactly collinear
    # silhouette to the opposite side of the point under translation.
    ray = tree.data[ids]
    vector = rel[rows, best]
    along = np.einsum("ijk,ik->ij", vector, unit)
    incidence = np.einsum("ijk,ik->ij", ray, unit)
    crossing = ray * (along / np.maximum(incidence, 1e-9))[:, :, None] - vector
    complete &= (incidence > 0).all(axis=1)
    return angle, ids, ranges[rows, best], crossing, complete


def classify(points, origin, hits, *, margin=.04, cone=.065):
    """Classify candidate surface points against one first-return scan.

    Distances are metric. The angular radius is an upper bound on the chord
    between unit rays. Never infer a shadow from an empty angular bin, a
    silhouette on just one side, or an isolated foreground return.
    """
    points = np.asarray(points, float)
    hits = np.asarray(hits, float)
    origin = np.asarray(origin, float)
    if (origin.shape not in ((3,), hits.shape) or any(x.ndim != 2 or x.shape[1] != 3 or len(x) > 500_000
            for x in (points, hits)) or not all(np.isfinite(x).all() for x in (points, origin, hits))
            or not 0 < margin < 1. or not 0 < cone <= .1):
        raise ValueError("invalid LiDAR beam comparison")
    result = np.zeros(len(points), np.uint8)
    vectors = hits - origin
    distance = np.linalg.norm(vectors, axis=1)
    valid = distance > margin
    if not valid.any() or not len(points):
        return result
    distance = distance[valid]
    directions = vectors[valid] / distance[:, None]
    tree = cKDTree(directions)
    moving = origin.ndim == 2
    spread = 0.
    if moving:
        origins = origin[valid]
        origin = origins.mean(axis=0)
        spread = np.linalg.norm(origins - origin, axis=1).max()
        moving = spread > 1e-10
    batch = 512 if moving else 4096
    for start in range(0, len(points), batch):
        xyz = points[start:start+batch]
        chunk = xyz - origin
        radius = np.linalg.norm(chunk, axis=1)
        unit = chunk / np.maximum(radius[:, None], 1e-9)
        k = min(8, len(directions))
        if moving:
            angle, idx, along, rays, complete = _moving_neighbours(
                tree, origins, spread, xyz, unit, radius, cone)
        else:
            angle, idx = tree.query(unit, k=list(range(1, k+1)))
            along, rays, complete = radius[:, None], directions[idx], True
        near = angle <= cone
        delta = distance[idx] - along
        # Only the actual ray paths establish free space. A nearby measured
        # surface takes priority even if it also borders a depth discontinuity.
        free = ((delta > margin) & (angle * along < margin*.5) & near).any(1)
        known = ((abs(delta) <= margin) & near).any(1)
        before = near & (delta < -margin)
        # Directions of foreground returns must surround the query in its
        # tangent plane. A maximum azimuth gap >= pi indicates an open side.
        axis = np.eye(3)[np.argmin(abs(unit), axis=1)]
        u = np.cross(unit, axis)
        v = np.cross(unit, u)
        theta = np.arctan2(np.einsum('ijk,ik->ij', rays, v), np.einsum('ijk,ik->ij', rays, u))
        phase = np.sort(np.where(before, theta, np.inf), axis=1)
        count = before.sum(1)
        phase = np.where(np.isfinite(phase), phase, 0.)
        gaps = np.diff(phase, axis=1)
        gap = np.max(np.where(np.arange(k-1) < count[:, None]-1, gaps, 0.), axis=1, initial=0.)
        wrap = 2*np.pi + phase[:, 0] - phase[np.arange(len(phase)), count-1]
        hidden = (complete & (count >= 3) & (gap < np.pi-1e-4) & (wrap < np.pi-1e-4)
                  & ~(near & (delta >= -margin)).any(1))
        code = result[start:start+len(chunk)]
        code[hidden] = Sight.HIDDEN
        code[free] = Sight.FREE
        code[known] = Sight.COVERED
        code[radius <= margin + spread] = Sight.UNKNOWN
    return result
