"""Optional local height denoising on an already observed LiDAR surface."""
import numpy as np
from scipy.spatial import cKDTree

from .visibility import unobstructed_faces


_ANGLE = np.arange(12) * np.pi / 12
_NORMALS = np.column_stack((np.cos(_ANGLE), np.sin(_ANGLE)))


def _ledge(xy, z):
    """Look for repeated vertical jumps between adjacent strips in the XY plane.

    Count paired sections along an edge, so a single dense outlier cannot
    protect an entire patch. Compare against both sides of a narrow ridge.
    """
    along = xy @ _NORMALS.T
    across = xy @ (_NORMALS[:, ::-1] * [-1., 1.]).T
    col = np.floor(across / .03 + 1.5).astype(int)
    row = np.floor(along / .03 + 4.5).astype(int)
    hits, angles = np.nonzero((col >= 0) & (col < 3) & (row >= 0) & (row < 9))
    bins = (angles * 3 + col[hits, angles]) * 9 + row[hits, angles]
    size = len(_NORMALS) * 27
    count = np.bincount(bins, minlength=size)
    sums = np.bincount(bins, weights=z[hits], minlength=size)
    heights = np.divide(sums, count, out=np.full(size, np.nan), where=count > 0)
    jumps = np.diff(heights.reshape(-1, 3, 9), axis=1)
    valid = np.isfinite(jumps).sum(axis=2)
    consistent = np.maximum((jumps > .006).sum(axis=2), (jumps < -.006).sum(axis=2))
    return np.any((valid >= 5) & (consistent * 4 >= 3 * valid))


def _fit(offsets):
    # Use a measured neighbourhood surrounding this vertex. Never extrapolate
    # from a line of hits, or fit across two distinct height bands.
    if len(offsets) < 16 or np.max(np.diff(np.sort(offsets[:, 2]))) > .008:
        return 0.
    xy, z = offsets[:, :2], offsets[:, 2]
    if np.min(np.linalg.eigvalsh(np.cov(xy.T))) < .025**2:
        return 0.
    angles = np.sort(np.arctan2(xy[:, 1], xy[:, 0])[np.linalg.norm(xy, axis=1) > .01])
    if len(angles) < 4 or np.max(np.diff(angles, append=angles[0]+2*np.pi)) >= np.pi:
        return 0.
    design = np.column_stack((xy, np.ones(len(xy))))
    weights = np.ones(len(z))
    for _ in range(4):
        coeff = np.linalg.lstsq(design * weights[:, None], z * weights, rcond=None)[0]
        residual = z - design @ coeff
        weights = np.sqrt(.008 / np.maximum(.008, abs(residual)))
    if (np.linalg.norm(coeff[:2]) > .15 or abs(coeff[2]) > .03
            or np.median(abs(residual)) > .012):
        return 0.
    if _ledge(xy, z):
        return 0.
    return float(coeff[2])


def _upright(vertices, faces, rotation):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    world = normal @ rotation.T
    return world[:, 2] > np.max(abs(world[:, :2]), axis=1)


def smooth_ground(vertices, faces, points, origins, voxel, rotation):
    """Preserve XY, incidence, viewing side and collision shell partition.

    Map Z is assumed up. Only upward interiors below all scanner origins
    qualify. A failed sightline or orientation check rolls back all vertices
    of that face. Bound validation passes and fall back to the original mesh.
    """
    result = vertices.copy()
    eligible = vertices[:, 2] < np.min(origins[:, 2]) - .10
    eligible[faces[~_upright(vertices, faces, rotation)]] = False
    tree = cKDTree(points)
    candidates = np.flatnonzero(eligible)
    for start in range(0, len(candidates), 1024):
        block = candidates[start:start+1024]
        _, nearby = tree.query(vertices[block], k=128, distance_upper_bound=.20)
        for i, ids in zip(block, nearby):
            offsets = points[ids[ids < len(points)]] - vertices[i]
            result[i, 2] += _fit(offsets[abs(offsets[:, 2]) <= .07])
    proposed = int(np.count_nonzero(result[:, 2] != vertices[:, 2]))
    for _ in range(4):
        changed = np.any(result[faces, 2] != vertices[faces, 2], axis=1)
        if not changed.any():
            break
        check = faces[changed]
        ok = _upright(result, check, rotation) & unobstructed_faces(result, check, origins, points, voxel)
        if ok.all():
            break
        result[check[~ok]] = vertices[check[~ok]]
    else:
        result = vertices.copy()
    delta = abs(result[:, 2] - vertices[:, 2])
    return (result, faces), dict(version=1, proposed=proposed, adjusted=int(np.count_nonzero(delta)),
                                 maximum_m=float(delta.max()))
