"""CPU registration between two rectified cameras or two deskewed LiDAR scans.

Both the prior and the measurement take coordinates at j (new) into i (old).
Only the optimizer uses the prior. A rejected measurement never returns it.
"""
from __future__ import annotations

from threading import Lock

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..vision.floor_calibration import camera_transform
from .image_mask import gray_image, patch_support, supported
from .subpixel import refine_disparity


class InsufficientImageOverlap(ValueError):
    """Too few reversible matches for a direct metric fit."""


def _prior(guess):
    return np.eye(4) if guess is None else camera_transform(guess)


def _gray_pair(first, second, K, first_mask=None, second_mask=None):
    first, second = np.asarray(first), np.asarray(second)
    if (first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8
            or second.shape != first.shape or second.dtype != np.uint8
            or min(first.shape[:2]) < 32 or first.size > 3 * 4096 * 2160):
        raise ValueError("expected equal-size BGR uint8 images")
    k = np.asarray(K, dtype=float)
    if k.shape == (4,):
        fx, fy, cx, cy = k
        k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or not np.allclose([k[1, 0], k[0, 1]], 0)):
        raise ValueError("invalid rectified intrinsics")
    return gray_image(first, first_mask), gray_image(second, second_mask), k


def _stereo_scale(k, baseline_m):
    if (not isinstance(baseline_m, (int, float, np.integer, np.floating))
            or isinstance(baseline_m, bool) or not np.isfinite(baseline_m)
            or baseline_m <= 0):
        raise ValueError("invalid stereo baseline in metres")
    scale = float(baseline_m) * float(k[0, 0])
    if not 0 < scale <= np.finfo(np.float32).max:
        raise ValueError("invalid stereo scale")
    return scale


def stereo_depth(left_bgr, right_bgr, K, baseline_m, *, pad_search=False,
                 valid_mask=None, right_valid_mask=None) -> np.ndarray:
    """Left optical Z in metres. Zero denotes unseen or inconsistent pixels.

    The inputs must have the same rectified intrinsics and positive left-minus-
    right disparity. Undo any display rotation before calling this function.
    """
    left, right, k = _gray_pair(left_bgr, right_bgr, K, valid_mask, right_valid_mask)
    scale = _stereo_scale(k, baseline_m)
    # Search up to 25 cm from the camera, within SGBM's 16-disparity blocks
    # and a bounded fraction of the image. Check both directions explicitly.
    blocks = min(8, max(1, left.shape[1] // 48), max(1, int(np.ceil(scale / 4))))
    try:
        matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=16 * blocks, blockSize=5,
            P1=8 * 25, P2=32 * 25, uniquenessRatio=10, disp12MaxDiff=1,
            speckleWindowSize=40, speckleRange=2,
        )
        if pad_search:
            # SGBM discards its first disparity-range columns. The reversed
            # search discards the opposite side. Restore the search margin,
            # crop it, and check support on the original images only.
            margin = 16 * blocks
            def padded(image):
                return cv2.copyMakeBorder(image, 0, 0, margin, 0, cv2.BORDER_CONSTANT)

            disparity = matcher.compute(padded(left), padded(right))[:, margin:].astype(np.float32) / 16
            reverse = matcher.compute(padded(right[:, ::-1]), padded(left[:, ::-1]))
            reverse = reverse[:, margin:][:, ::-1].astype(np.float32) / 16
        else:
            disparity = matcher.compute(left, right).astype(np.float32) / 16
            reverse = matcher.compute(right[:, ::-1], left[:, ::-1])[:, ::-1].astype(np.float32) / 16
    except cv2.error as exc:
        raise ValueError("stereo matching failed") from exc
    y, x = np.ogrid[:left.shape[0], :left.shape[1]]
    u = np.rint(x - disparity).astype(np.int32)
    inside = (u >= 0) & (u < left.shape[1])
    u = u.clip(0, left.shape[1] - 1)
    # Reject untextured windows where disparity regularization alone could
    # extend a measured surface across an unsupported region.
    local_range = cv2.morphologyEx(left, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    valid = (inside & (local_range >= 8) & (disparity >= 1.) & (reverse[y, u] >= 1.)
             & (np.abs(disparity - reverse[y, u]) <= 1.))
    # A 5x5 match and its gradient and disparity neighbours must be clear
    # at the measured correspondence in each eye, not at equal columns.
    if valid_mask is not None:
        valid &= patch_support(valid_mask, left.shape, 4)
    if right_valid_mask is not None:
        valid &= patch_support(right_valid_mask, right.shape, 4)[y, u]
    if pad_search:
        support = cv2.morphologyEx(right, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        valid &= (support[y, u] >= 8) & (u + reverse[y, u] <= left.shape[1]-1)
    if not valid.any():
        raise ValueError("no consistent stereo depth")
    depth = np.zeros(left.shape, np.float32)
    depth[valid] = scale / disparity[valid]
    return depth


def _track(old, new, depth, k, prior, stereo, old_mask=None, new_mask=None, right_mask=None):
    """Seed pyramidal LK from the predicted motion, then check the reverse track."""
    mask = (np.isfinite(depth) & (depth > 0)).astype(np.uint8)
    if old_mask is not None:
        mask &= patch_support(old_mask, old.shape, 7 if stereo is not None else 6)
    corners = cv2.goodFeaturesToTrack(old, 900, .01, 6, mask=mask, blockSize=5)
    if corners is None:
        raise ValueError("no textured features with depth")
    pixels = corners.reshape(-1, 2)
    u, v = pixels.astype(int).T
    values = depth[v, u]
    if stereo is not None:
        # A fraction of a pixel of disparity bias on a distant wall can
        # turn translation into a spurious rotation in PnP. Refine only
        # these measured corners, leaving the depth image untouched.
        right, scale = stereo
        options = {} if right_mask is None else dict(right_support=patch_support(right_mask, right.shape, 7))
        keep, values = refine_disparity(old, right, pixels, values, scale, require_patch=True, **options)
        pixels = pixels[keep]
    xyz = np.column_stack(((pixels - k[:2, 2]) / k.diagonal()[:2], np.ones(len(pixels))))
    xyz *= values[:, None]
    predicted = (xyz - prior[:3, 3]) @ prior[:3, :3]
    keep = predicted[:, 2] > 0
    pixels, xyz, predicted = pixels[keep], xyz[keep], predicted[keep]
    if len(pixels) < 12:
        raise ValueError("too few visible features")
    seed = predicted[:, :2] / predicted[:, 2:] * k.diagonal()[:2] + k[:2, 2]
    # LK models each patch as a translation. Limit patch distortion
    # during turns while keeping the pyramid for large displacements.
    options = dict(winSize=(9, 9), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    tracked, valid, error = cv2.calcOpticalFlowPyrLK(
        old, new, pixels, seed.astype(np.float32), **options)
    back, checked, _ = cv2.calcOpticalFlowPyrLK(new, old, tracked, pixels.copy(), **options)
    keep = ((valid.ravel() != 0) & (checked.ravel() != 0)
            & (np.linalg.norm(back - pixels, axis=1) < 1.2)
            & (error.ravel() < 32) & (tracked >= 0).all(axis=1)
            & (tracked < new.shape[::-1]).all(axis=1))
    if new_mask is not None:
        keep &= supported(patch_support(new_mask, new.shape, 6), tracked)
    # Stereo rejections count against the original overlap requirement.
    support = len(corners) if stereo is not None else len(pixels)
    if keep.sum() < max(12, .15 * support):
        raise InsufficientImageOverlap("insufficient bidirectional image overlap")
    return xyz[keep], tracked[keep].astype(float)


def rgbd_motion(old_bgr, old_depth_m, new_bgr, K, *, guess=None,
                old_right_bgr=None, baseline_m=None, old_valid_mask=None,
                new_valid_mask=None, old_right_valid_mask=None) -> np.ndarray:
    """Fit T_CiCj. For stereo depth, supply the old rectified pair and baseline."""
    old, new, k = _gray_pair(old_bgr, new_bgr, K, old_valid_mask, new_valid_mask)
    depth = np.asarray(old_depth_m)
    if depth.shape != old.shape or depth.dtype.kind != "f":
        raise ValueError("expected aligned floating-point depth in metres")
    stereo = None
    if old_right_bgr is not None or baseline_m is not None or old_right_valid_mask is not None:
        right = np.asarray(old_right_bgr)
        if right.shape != (*old.shape, 3) or right.dtype != np.uint8:
            raise ValueError("expected a matching rectified right BGR image")
        stereo = gray_image(right, old_right_valid_mask), _stereo_scale(k, baseline_m)
    try:
        xyz, uv = _track(old, new, depth, k, _prior(guess), stereo,
                         old_valid_mask, new_valid_mask, old_right_valid_mask)
    except (cv2.error, np.linalg.LinAlgError) as exc:
        raise ValueError("RGB-D registration failed") from exc
    return pnp_motion(xyz, uv, k, new.shape)


def pnp_motion(xyz, uv, k, shape):
    """Fit the new camera in the frame of measured landmarks."""
    uv = np.asarray(uv, dtype=float)
    try:
        # A generous pixel radius can admit an entire band of biased depths:
        # a false rotation then explains the true translation of a planar wall.
        # OpenCV 4.11 can find an apparently well-supported compromise at 1 px
        # when a band of the depths is wrong. Prefer a subpixel consensus if
        # enough tracks support it, retaining the wider search for noisier data.
        for tolerance in (.5, 1.):
            ok, r, t, ids = cv2.solvePnPRansac(
                xyz, uv, k, None, iterationsCount=150, reprojectionError=tolerance,
                confidence=.999, flags=cv2.SOLVEPNP_AP3P)
            if ok and ids is not None and len(ids) >= max(12, .4 * len(uv)):
                break
        if not ok or ids is None or len(ids) < max(12, .4 * len(uv)):
            raise ValueError("insufficient PnP consensus")
        xyz, uv = xyz[ids.ravel()], uv[ids.ravel()]
        # Features confined to one edge or a tiny moving patch cannot anchor
        # the pose of a moving wrist across the field of view.
        spread = np.linalg.svd((uv - uv.mean(axis=0)) / shape[::-1], compute_uv=False)
        if spread[-1] < .05 * np.sqrt(len(uv)):
            raise ValueError("insufficient PnP spatial support")
        r, t = cv2.solvePnPRefineLM(xyz, uv, k, None, r, t)
        rotation = cv2.Rodrigues(r)[0]
    except (cv2.error, np.linalg.LinAlgError) as exc:
        raise ValueError("RGB-D registration failed") from exc
    fitted = xyz @ rotation.T + t.ravel()
    if not np.isfinite(fitted).all() or (fitted[:, 2] <= 0).any():
        raise ValueError("invalid PnP projection")
    projection = fitted[:, :2] / fitted[:, 2:] * k.diagonal()[:2] + k[:2, 2]
    if np.median(np.linalg.norm(projection - uv, axis=1)) > 1.25:
        raise ValueError("excessive PnP residual")
    # PnP estimates old landmarks in the new camera. Invert exactly once.
    motion = np.eye(4)
    motion[:3, :3] = rotation.T
    motion[:3, 3] = -rotation.T @ t.ravel()
    return motion


ICP_MAX_POINTS = 6000


def validate_icp_points(value):
    if type(value) is not int or not 60 <= value <= ICP_MAX_POINTS:
        raise ValueError(f"ICP point limit must be an integer in 60..{ICP_MAX_POINTS}")
    return value


def _cloud(points, *, max_points=ICP_MAX_POINTS):
    validate_icp_points(max_points)
    xyz = np.asarray(points)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not 60 <= len(xyz) <= 500_000:
        raise ValueError("invalid LiDAR cloud")
    # Keep wire float32 data at its original width until after sampling, but
    # still validate every return, including points outside the selected set.
    if xyz.dtype != np.float32:
        xyz = np.asarray(xyz, dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("invalid LiDAR cloud")
    # Avoid aliasing organized rings with a regular stride. The local random
    # generator makes repeated replay independent of process-global RNG state.
    if len(xyz) > max_points:
        xyz = xyz[np.random.default_rng(0).choice(len(xyz), max_points, replace=False)]
    return np.asarray(xyz, dtype=float)


class _IcpTree(cKDTree):
    __slots__ = ("reuse_radius2",)


def _reference(xyz):
    tree = _IcpTree(xyz)
    distances, neighbors = tree.query(xyz, k=12)
    # The first neighbor is the point itself. The open ball with half the
    # next distance as its radius contains no ties, by the triangle inequality.
    # Duplicate points, vanishing separations and the miss sentinel get no ball.
    separation = distances[:, 1]
    radius = np.where(np.isfinite(separation) & (separation > 1e-12),
                      .5 * np.minimum(separation, 1.), 0.)
    tree.reuse_radius2 = np.append(radius * radius, 0.)
    tree.reuse_radius2.setflags(write=False)
    patches = xyz[neighbors]
    del distances, neighbors, separation
    patches -= patches.mean(axis=1, keepdims=True)
    values, axes = np.linalg.eigh(patches.transpose(0, 2, 1) @ patches)
    planar = (values[:, 1] > 1e-8) & (values[:, 0] < .12 * values[:, 1])
    if planar.sum() < 40:
        raise ValueError("too few planar LiDAR neighborhoods")
    # Retain one normal per neighborhood without holding the full eigensystem.
    normals = axes[:, :, 0].copy()
    normals.setflags(write=False)
    planar.setflags(write=False)
    return tree, normals, planar


class IcpCloud:
    """A bounded snapshot. Only targets need the tree and local plane fits."""

    __slots__ = ("_xyz", "_reference", "_lock")

    def __init__(self, points, *, max_points=ICP_MAX_POINTS):
        xyz = _cloud(points, max_points=max_points)
        # An immutable backing buffer also protects the coordinates shared
        # with cKDTree when the caller reuses its original scan storage.
        self._xyz = np.frombuffer(xyz.tobytes(), dtype=float).reshape(xyz.shape)
        self._reference = None
        self._lock = Lock()

    @property
    def xyz(self):
        return self._xyz

    @property
    def reference(self):
        with self._lock:
            if self._reference is None:
                self._reference = _reference(self._xyz)
            return self._reference


def _full_search(tree, xyz, moved, limit, previous=None):
    distances, ids = tree.query(moved, distance_upper_bound=limit)
    ids[~(distances < limit)] = len(xyz)
    return ids


def _nearest(tree, xyz, moved, limit, previous):
    radius2 = getattr(tree, "reuse_radius2", None)
    if previous is None or radius2 is None:
        return _full_search(tree, xyz, moved, limit)
    # Indices belong to this fit only. Clip for the gather, but use the
    # sentinel's zero radius so a previous miss always triggers a fresh query.
    offset = np.take(xyz, previous, axis=0, mode="clip")
    offset -= moved
    squared = np.einsum("ij,ij->i", offset, offset)
    # Leave roundoff near either boundary to the original k=1 query. Recheck
    # the current distance limit even when the nearest point cannot change.
    bound = np.minimum(radius2[previous], limit * limit) * (1. - 1e-12)
    pending = np.flatnonzero(~(squared < bound))
    if len(pending) == len(moved):
        return _full_search(tree, xyz, moved, limit)
    if len(pending):
        previous[pending] = _full_search(tree, xyz, moved[pending], limit)
    return previous


def _icp(target, source, pose):
    tree, normals, planar = target.reference
    # cKDTree uses index tree.n for misses. A sentinel permits a single
    # ordered selection without ever indexing a missed point or normal.
    supported = np.append(planar, False)
    ids = None
    for iteration in range(24):
        moved = source @ pose[:3, :3].T
        moved += pose[:3, 3]
        limit = .50 if iteration < 4 else .30
        ids = _nearest(tree, target.xyz, moved, limit, ids)
        keep = np.flatnonzero(supported[ids])
        indices = ids[keep]
        if len(indices) < max(40, .25 * len(source)) or np.count_nonzero(np.bincount(indices)) < 32:
            raise ValueError("insufficient LiDAR overlap")
        # These indexed gathers are private copies, even when two fits
        # share a reference. Retain the original float64 reduction order.
        centered, n = moved[keep], normals[indices]
        offsets = target.xyz[indices]
        np.subtract(centered, offsets, out=offsets)
        offsets *= n
        residual = offsets.sum(axis=1)
        center = centered.mean(axis=0)
        centered -= center
        radius = max(np.linalg.norm(centered.std(axis=0)), .01)
        # Normalize rotational leverage before measuring observability. Thin
        # corridors/single planes must not return the guess in missing axes.
        a = np.column_stack((np.cross(centered, n) / radius, n))
        absolute = np.abs(residual)
        median = np.median(absolute)
        width = max(.015, 2 * median)
        weights = 1 / np.sqrt(1 + (residual / width) ** 2)
        a *= weights[:, None]
        step, _, _, singular = np.linalg.lstsq(a, -residual * weights, rcond=None)
        if singular[-1] < .06 * singular[0]:
            raise ValueError("degenerate LiDAR geometry")
        rotation = Rotation.from_rotvec(step[:3] / radius).as_matrix()
        pose[:3, :3] = rotation @ pose[:3, :3]
        pose[:3, 3] = rotation @ (pose[:3, 3] - center) + center + step[3:]
        if iteration >= 4 and np.linalg.norm(step) < .0005:
            if median > .03 or np.mean(absolute < .06) < .70:
                raise ValueError("excessive LiDAR residual")
            return pose
    raise ValueError("LiDAR registration did not converge")


def icp_motion(old_points, new_points, *, guess=None) -> np.ndarray:
    """Return T_LiLj for deskewed metric arrays or reusable IcpCloud snapshots."""
    try:
        target = old_points if isinstance(old_points, IcpCloud) else IcpCloud(old_points)
        source = new_points.xyz if isinstance(new_points, IcpCloud) else _cloud(new_points)
        return _icp(target, source, _prior(guess))
    except np.linalg.LinAlgError as exc:
        raise ValueError("LiDAR registration failed") from exc
