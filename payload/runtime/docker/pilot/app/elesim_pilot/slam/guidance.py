"""Image-guided surface hypotheses for inspection, kept outside measured maps.

A patch is a set of locally compatible triangles, not a persistent object ID.
The output contains no depth at measured pixels. It is not a source of rays,
registration constraints, free space, robot clearance or collision geometry.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError

from ..vision.floor_calibration import camera_transform
from .geometry import transform


@dataclass(frozen=True)
class Proposals:
    inferred_m: np.ndarray
    patches: np.ndarray
    boundaries: np.ndarray


def project_ranges(points, camera_from_sensor, K, shape, *, near=.12, far=4.):
    """Project synchronized metric returns, keeping the closest optical Z per pixel.

    A point can be hidden by an unsampled foreground surface. This projection
    resolves competing hits in one pixel only. It is never a visibility proof.
    """
    points, K = np.asarray(points, float), np.asarray(K, float)
    if (len(shape) != 2 or any(type(n) is not int or not 1 <= n <= 4096 for n in shape)
            or not 0 < near < far <= 100. or K.shape != (3, 3) or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not np.array_equal(K[2], (0, 0, 1))
            or points.ndim != 2 or points.shape[1] != 3 or len(points) > 500_000
            or not np.isfinite(points).all()):
        raise ValueError('expected finite metric returns and calibrated projection')
    h, w = shape
    x, y, z = (transform(camera_transform(camera_from_sensor), points) @ K.T).T
    # An unreliable near return still occludes a distant hit on the same ray.
    front = z > 0
    u = np.floor(x[front] / z[front] + .5)
    v = np.floor(y[front] / z[front] + .5)
    use = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    sparse = np.full(shape, np.inf, dtype=np.float32)
    np.minimum.at(sparse, (v[use].astype(int), u[use].astype(int)), z[front][use])
    sparse[(sparse < near) | (sparse > far)] = 0.
    return sparse


def _boundaries(bgr):
    # Include chromatic edges of similar luminance. Low-pass before measuring
    # contrast so sensor noise and fine stippling do not cut most triangles.
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 1.2), cv2.COLOR_BGR2LAB)
    span = cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return (span[:, :, 0] >= 32) | (span[:, :, 1:].max(axis=2) >= 19)


def _patches(neighbors, keep):
    # Sharing a vertex (or touching after rasterization) is insufficient
    # evidence of a connected surface. Only link along shared triangle edges.
    rows, sides = np.nonzero(keep[:, None] & (neighbors >= 0) & keep[neighbors])
    columns = neighbors[rows, sides]
    graph = csr_matrix((np.ones(len(rows), bool), (rows, columns)),
                       shape=(len(keep), len(keep)))
    components = connected_components(graph, directed=False)[1]
    labels = np.zeros(len(keep), np.int32)
    labels[keep] = np.unique(components[keep], return_inverse=True)[1] + 1
    return labels


def propose(bgr, sparse_m, *, span_px=32., guided=True):
    """Interpolate inverse depth only inside short, locally supported triangles.

    The caller supplies one registered sparse Z image. Zero means unmeasured.
    Reject large depth steps even without any visible color edge. Conversely
    reject a color boundary within a triangle even if all three vertices agree,
    e.g. a slot between beams. Leave the outside of the convex hull unknown.
    """
    z = np.asarray(sparse_m)
    if (z.ndim != 2 or min(z.shape) < 3 or max(z.shape) > 2048 or z.dtype.kind != 'f'
            or not np.isfinite(z).all() or z.min() < 0 or z.max() > 100.
            or not isinstance(bgr, np.ndarray) or bgr.shape != (*z.shape, 3)
            or bgr.dtype != np.uint8 or not 1 <= span_px <= 128 or type(guided) is not bool):
        raise ValueError('expected registered BGR and sparse optical metres')
    y, x = np.nonzero(z)
    if len(x) > 25000:
        raise ValueError('too many depth samples for a sparse inspection tile')
    inferred = np.zeros(z.shape, np.float32)
    edges = _boundaries(bgr) if guided else np.zeros_like(z, bool)
    output = Proposals(inferred, np.zeros(z.shape, np.int32), edges)
    if len(x) < 3:
        return output
    seeds = np.column_stack((x, y))
    try:
        mesh = Delaunay(seeds)
    except QhullError:
        return output
    faces = mesh.simplices
    p = seeds[faces]
    distances = np.linalg.norm(p[:, [1, 2, 0]] - p, axis=2)
    ranges = z[y, x][faces].astype(float)
    keep = ((distances.max(axis=1) <= span_px)
            & (np.ptp(ranges, axis=1) <= .02 + .12 * ranges.min(axis=1))
            & np.isfinite(mesh.transform).all(axis=(1, 2)))
    if guided:
        # Inspect the interior, not just endpoint colors. A thin object may be
        # completely missed by the projected cloud even in the common FOV.
        ey, ex = np.nonzero(edges)
        indices = mesh.find_simplex(np.column_stack((ex, ey)))
        keep[indices[indices >= 0]] = False
        keep[edges[y, x][faces].any(axis=1)] = False
    labels = _patches(mesh.neighbors, keep)
    for start in range(0, z.shape[0], 32):
        yy, xx = np.indices((min(32, z.shape[0]-start), z.shape[1]))
        yy += start
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        ids = mesh.find_simplex(xy)
        valid = (ids >= 0) & keep[ids] & ~edges[yy, xx].ravel()
        idx = ids[valid]
        u, v = xy[valid].T
        affine = mesh.transform[idx]
        uv = np.einsum('nij,nj->ni', affine[:, :2], xy[valid]-affine[:, 2])
        weights = np.column_stack((uv, 1.-uv.sum(axis=1)))
        depth = 1. / np.sum(weights / ranges[idx], axis=1)
        output.patches[v, u] = labels[idx]
        missing = z[v, u] == 0
        inferred[v[missing], u[missing]] = depth[missing]
    return output
