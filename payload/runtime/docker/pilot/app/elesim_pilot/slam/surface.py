"""Reconstruct open, locally supported surfaces from registered range samples."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

from .visibility import unobstructed_faces


_MAX_VERTICES = 100_000
_MAX_FACES = 100_000


def _voxel_samples(points, origins, voxel_m):
    # Average hits, not voxel centres. Snapping a thin inclined surface to a
    # lattice would create false steps. Keep the corresponding viewing side.
    cells = np.floor(points / voxel_m + 1e-9).astype(np.int64)
    _, index, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    if len(count) > _MAX_VERTICES:
        raise ValueError("surface exceeds vertex budget; increase voxel_m or tile the map")
    index = index.reshape(-1)

    def mean(values):
        return np.column_stack([np.bincount(index, x) / count for x in values.T])

    return mean(points), mean(origins) if origins.ndim == 2 else origins


def _patches(vertices, voxel_m):
    """Group locally planar neighbours before projecting onto a tangent plane."""
    distance, indices = cKDTree(vertices).query(vertices, k=min(len(vertices), 12))
    close = distance <= 3.1 * voxel_m
    delta = vertices[indices] - vertices[:, None, :]
    delta -= (delta * close[..., None]).sum(1, keepdims=True) / close.sum(1)[:, None, None]
    delta *= close[..., None]
    values, axes = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
    normals = axes[:, :, 0]
    # Use a consistent tie-break for diagonal surfaces. Independent layers
    # (e.g. a shelf over the floor) may share the same projected coordinates.
    axis = np.round(np.abs(normals), 6).argmax(axis=1)
    supported = values[:, 1] > (voxel_m * .05) ** 2
    a, k = np.nonzero(close[:, 1:])
    b = indices[a, k + 1]
    keep = supported[a] & supported[b] & (axis[a] == axis[b])
    a, b = a[keep], b[keep]
    edge = vertices[b] - vertices[a]
    length = np.linalg.norm(edge, axis=1)
    # A nearby surface on the other side of a thin wall must not be joined
    # merely because its normal is parallel.
    keep = np.abs(np.einsum("ij,ij->i", normals[a], normals[b])) > .8
    for end in (a, b):
        keep &= np.abs(np.einsum("ij,ij->i", normals[end], edge)) < .45 * length
    graph = coo_matrix((np.ones(keep.sum(), bool), (a[keep], b[keep])), shape=(len(axis),) * 2)
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    for patch in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        if len(patch) >= 3:
            yield patch, axis[patch[0]]


def build_surface(points_world, *, voxel_m=0.04, sensor_origins=None):
    """Return vertices in metres and zero-based, sensor-facing triangles.

    Pass the real map-frame measurement origin per hit (or a single origin).
    If unspecified, the map origin is the assumed observer. No free space or
    solid volume is inferred from missing samples.
    """
    points = np.asarray(points_world, dtype=np.float64)
    witnesses = np.asarray(np.zeros(3) if sensor_origins is None else sensor_origins, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3
            or witnesses.shape not in ((3,), points.shape) or not np.isfinite(points).all()
            or not np.isfinite(witnesses).all() or not np.isfinite(voxel_m) or voxel_m <= 0):
        raise ValueError("expected finite Nx3 range samples, matching origins and positive voxel_m")
    if max(np.abs(points).max(), np.abs(witnesses).max()) / voxel_m >= 2**52:
        raise ValueError("coordinates exceed voxel precision")
    # Averaged origins only orient the faces. Visibility must retain the
    # original beam endpoints even when several hits collapse to one voxel.
    vertices, origins = _voxel_samples(points, witnesses, voxel_m)
    if len(vertices) < 3:
        raise ValueError("not enough distinct surface samples")
    triangles = []
    for ids, axis in _patches(vertices, voxel_m):
        plane = np.delete(vertices[ids], axis, axis=1)
        try:
            local = Delaunay(plane).simplices
        except QhullError:
            continue  # A single beam can leave a collinear set.
        faces = ids[local]
        p = vertices[faces]
        edges = p[:, [1, 2, 0]] - p
        lengths = np.linalg.norm(edges, axis=2)
        normal = np.cross(edges[:, 0], -edges[:, 2])
        # Delaunay fills the convex hull. Reject unsupported spans, slivers,
        # and folds where a patch ceases to be a graph over its chosen plane.
        longest = lengths.max(axis=1)
        keep = (longest <= 3.1 * voxel_m) & (np.abs(normal[:, axis]) > .06 * longest**2)
        if keep.any():
            triangles.append(faces[keep])
    if not triangles:
        raise ValueError("no locally supported surface triangles")
    faces = np.concatenate(triangles)
    if len(faces) > _MAX_FACES:
        raise ValueError("surface exceeds face budget; increase voxel_m or tile the map")
    if sensor_origins is not None:
        faces = faces[unobstructed_faces(vertices, faces, witnesses, points, voxel_m)]
        if not len(faces):
            raise ValueError("surface triangles cross measured rays")
    p = vertices[faces]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    observer = origins[faces].mean(axis=1) if origins.ndim == 2 else origins
    reverse = np.einsum("ij,ij->i", normal, observer - p.mean(axis=1)) < 0
    faces[reverse] = faces[reverse, ::-1]
    used, faces = np.unique(faces, return_inverse=True)
    return vertices[used], faces.reshape(-1, 3)
