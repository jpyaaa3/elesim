"""Exclude moving robot returns and wrist silhouettes in their capture frames."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from itertools import product

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from .geometry import inverse, transform
from .robot_geometry import GEOMETRY_VERSION, RobotGeometry
from .timing import JointHistory, _time


# Keep the same maximum measurement gap as JointHistory. Do not associate a
# return with the nearest *received* photo when its exposure was not bracketed.
_GAP = .05
_BIN = .005
_CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=float)


def _inside(points, boxes, capsules):
    hit = np.zeros(len(points), dtype=bool)
    x, y, z = points.T
    for lo, hi in boxes:
        hit |= ((lo[0] <= x) & (x <= hi[0]) & (lo[1] <= y) & (y <= hi[1])
                & (lo[2] <= z) & (z <= hi[2]))
    for part in capsules:
        a, b, radius = part[:3], part[3:6], part[6]
        d = b - a
        lo, hi = np.minimum(a, b)-radius, np.maximum(a, b)+radius
        i = np.flatnonzero((lo[0] <= x) & (x <= hi[0]) & (lo[1] <= y) & (y <= hi[1])
                           & (lo[2] <= z) & (z <= hi[2]) & ~hit)
        if not len(i):
            continue
        delta = points[i] - a
        length2 = d @ d
        if length2 > 0.:
            delta -= np.clip(delta @ d / length2, 0., 1.)[:, None] * d
        hit[i] = np.einsum("ij,ij->i", delta, delta) <= radius**2
    return hit


def _blocks(offsets, stamp, samples):
    """Group only within a measured bracket. Never round a missing sample into one."""
    history = JointHistory(max_gap_s=_GAP, capacity=64)
    identity = dict(source="exposure", boot="current")
    times = []
    for t, q in samples:
        history.add(t, q, **identity)
        times.append(float(t))
    if not times:
        yield slice(None), None
        return
    if offsets is None:
        try:
            q = history.at(stamp, **identity)
        except ValueError:
            q = None
        yield slice(None), q
        return
    times = np.asarray(times)
    # float32 seconds would quantize Unix capture stamps to whole minutes.
    offsets = np.asarray(offsets, dtype=np.float64)
    target = stamp + offsets
    right = times.searchsorted(target)
    lo = times[np.maximum(right-1, 0)]
    hi = times[np.minimum(right, len(times)-1)]
    exact = target == hi
    bracket = (right > 0) & (right < len(times)) & history.can_interpolate(lo, hi)
    missing = ~(exact | bracket)
    if np.any(missing):
        yield np.flatnonzero(missing), None
    # At most 81 bins per .4 s sweep, further split at measurement boundaries.
    # Exact timestamps must also work next to an invalid gap.
    groups = (np.floor(offsets / _BIN).astype(np.int32) * 256 + right * 2 + exact)
    order = np.argsort(groups, kind="stable")
    order = order[~missing[order]]
    if not len(order):
        return
    for index in np.split(order, np.flatnonzero(np.diff(groups[order]))+1):
        subset = target[index]
        middle = subset.min() + (subset.max()-subset.min())*.5
        yield index, history.at(middle, **identity)


@lru_cache(maxsize=1)
def _sphere():
    # Outer polyhedron for a unit sphere. Scaling by the smallest face
    # distance keeps the true silhouette inside the projected polygon.
    surface = np.array([p for p in product(range(-2, 3), repeat=3) if max(map(abs, p)) == 2], float)
    surface /= np.linalg.norm(surface, axis=1, keepdims=True)
    return surface / (-ConvexHull(surface).equations[:, 3]).min()


@lru_cache(maxsize=2)
def _edges(count):
    if count == 8:
        return np.column_stack(np.triu_indices(8, k=1))
    # A swept polyhedron has the two caps' edges and joins between
    # corresponding vertices. Interior edges cannot enlarge the hull.
    n = len(_sphere())
    faces = ConvexHull(_sphere()).simplices
    edges = faces[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return np.vstack((edges, n+edges, np.column_stack((np.arange(n), n+np.arange(n)))))


def _silhouette(mask, K, corners):
    # Camera hardware can straddle the focal plane. Clip the convex hull,
    # including edges that cross it, before perspective division.
    near = .001
    front = corners[:, 2] >= near
    if not front.any():
        return
    if not front.all():
        edges = _edges(len(corners))
        edges = edges[front[edges[:, 0]] != front[edges[:, 1]]]
        a, b = corners[edges[:, 0]], corners[edges[:, 1]]
        t = ((near-a[:, 2]) / (b[:, 2]-a[:, 2]))[:, None]
        corners = np.vstack((corners[front], a + t*(b-a)))
    pixels = corners[:, :2]/corners[:, 2:] * (K[0, 0], K[1, 1]) + K[:2, 2]
    polygon = cv2.convexHull(np.rint(pixels).clip(-1.e7, 1.e7).astype(np.int32))
    cv2.fillConvexPoly(mask, polygon, 0)


def _camera_mask(volumes, optical, shape, K):
    boxes, capsules, claws = volumes
    mask = np.ones(shape, dtype=np.uint8)
    camera = inverse(optical)
    for corners in claws:
        _silhouette(mask, K, transform(camera, corners))
    for low, high in boxes:
        corners = transform(camera, low + _CORNERS*(high-low))
        _silhouette(mask, K, corners)
    for part in capsules:
        ends = transform(camera, part[:6].reshape(2, 3))
        if np.max(ends[:, 2]) + part[6]*1.1 < .001:
            continue
        corners = ends[:, None, :] + part[6]*_sphere()
        _silhouette(mask, K, corners.reshape(-1, 3))
    return mask.view(np.bool_)


class RobotFilter:
    """One calibrated Go2 with a movable ZED Mini. No world pose or scene inputs."""

    def __init__(self, wrist):
        self.wrist = wrist
        self.geometry = RobotGeometry(wrist)
        self.model = GEOMETRY_VERSION + "-mask2"
        self._unknown = self.geometry.volumes(None)
        boxes = self._unknown[0]
        lo, hi = self.geometry.sweep_bounds
        self._envelope = (np.minimum(lo, boxes[:, 0].min(axis=0)), np.maximum(hi, boxes[:, 1].max(axis=0)))
        self.unknown_returns = 0

    def lidar_mask(self, points, body_from_lidar, stamp, *, offsets=None, samples=()):
        if (points.ndim != 2 or points.shape[1] != 3 or len(samples) > 64
                or not np.isfinite(points).all() or not np.isfinite(body_from_lidar).all()
                or np.shape(body_from_lidar) != (4, 4)):
            raise ValueError("invalid self-filter input")
        if offsets is not None and (offsets.shape != (len(points),) or not np.isfinite(offsets).all()
                                     or np.max(np.abs(offsets), initial=0.) > .20000002):
            raise ValueError("invalid self-filter point time")
        body = transform(np.asarray(body_from_lidar), points)
        fixed = self.geometry.fixed_boxes
        # Most room returns cannot touch the platform in any pose.
        # Keep the source indices for timing and filter only nearby points.
        near = _inside(body, (self._envelope,), ())
        valid = np.ones(len(body), dtype=bool)
        if near.any():
            valid[near] = ~_inside(body[near], fixed, ())
        nearby = near & valid
        moving = nearby & _inside(body, (self.geometry.sweep_bounds,), ())
        for ids, q in _blocks(offsets, _time(stamp), samples):
            # A bad encoder value must not disable body tracking or force an
            # arm pose outside calibration. Fall back to the unsensed sweep.
            known = q is not None and self.geometry.within_limits(q)
            if not known:
                self.unknown_returns += len(valid[ids])
            mask = moving if known else nearby
            candidates = np.flatnonzero(mask) if isinstance(ids, slice) else ids[mask[ids]]
            if len(candidates):
                boxes, parts = self.geometry.volumes(q) if known else self._unknown
                valid[candidates] = ~_inside(body[candidates], boxes[len(fixed):], parts)
        return valid

    def apply(self, frame, *, T_BL, baseline_m, samples=()):
        if frame.mask_model is not None:
            raise ValueError("observation already self-filtered")
        left = right = returns = joints = None
        if frame.bgr is not None:
            optical = self.wrist(frame.q)
            volumes = self.geometry.camera_parts(frame.q)
            left = _camera_mask(volumes, optical, frame.bgr.shape[:2], frame.K)
            if frame.right_bgr is not None:
                if not baseline_m or not 0. < baseline_m < 1.:
                    raise ValueError("missing rectified stereo baseline")
                optical = optical.copy()
                optical[:3, 3] += optical[:3, 0] * baseline_m
                k = frame.K if frame.right_K is None else frame.right_K
                right = _camera_mask(volumes, optical, frame.right_bgr.shape[:2], k)
        if frame.lidar is not None:
            stamp = frame.lidar_stamp if frame.lidar_stamp is not None else frame.stamp
            if not len(samples) and frame.q is not None:
                qt = frame.image_stamp if frame.image_stamp is not None else frame.stamp
                samples = ((qt, frame.q),)
            returns = self.lidar_mask(frame.lidar, T_BL, stamp,
                                      offsets=frame.point_time_s, samples=samples)
            if len(samples):
                joints = np.array([(t, *q) for t, q in samples], dtype=float)
        return replace(frame, mask_model=self.model, valid_mask=left, right_valid_mask=right,
                       lidar_valid=returns, joint_samples=joints)
