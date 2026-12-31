"""Direct registration for the two measured anchors of a visual recovery.

Re-detect corners for each fit. These may revisit pixels of the continuous
tracks, but the estimator never consumes tracked correspondences as matches.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import body_motion, inverse
from .image_mask import gray_image, patch_support, supported
from .odometry import InsufficientImageOverlap, _gray_pair, pnp_motion
from .subpixel import refine_disparity, single_scale_flow


def derotated_motion(a, b, prior, *, baseline):
    """Register two measured views after ordinary LK lost overlap.

    The rotation is removed for patch search only. The metric fit uses
    original optical coordinates and must pass all normal PnP checks.
    """
    try:
        return _register(a, b, prior, baseline)
    except (cv2.error, np.linalg.LinAlgError) as exc:
        raise ValueError("derotated registration failed") from exc


def _register(a, b, prior, baseline):
    if not np.array_equal(a.frame.K, b.frame.K):
        raise ValueError("changed intrinsics")
    old, new, k = _gray_pair(a.frame.bgr, b.frame.bgr, a.frame.K,
                             a.frame.valid_mask, b.frame.valid_mask)
    if a.depth is None or a.depth.shape != old.shape or a.depth.dtype.kind != "f":
        raise ValueError("expected aligned floating-point depth in metres")
    valid = np.isfinite(a.depth) & (a.depth > 0)
    if a.frame.valid_mask is not None:
        valid &= patch_support(a.frame.valid_mask, old.shape, 12)
    corners = cv2.goodFeaturesToTrack(old, 900, .01, 6, mask=valid.astype(np.uint8), blockSize=5)
    if corners is None:
        raise ValueError("no textured features with depth")
    pixels = corners.reshape(-1, 2)
    count = len(pixels)
    x, y = pixels.astype(int).T
    depth = a.depth[y, x]
    if baseline is not None:
        if a.frame.right_bgr is None:
            raise ValueError("missing stereo observation")
        right = gray_image(a.frame.right_bgr, a.frame.right_valid_mask)
        support = patch_support(a.frame.right_valid_mask, right.shape, 7)
        keep, depth = refine_disparity(old, right, pixels, depth, k[0, 0]*baseline,
                                       right_support=support)
        pixels = pixels[keep]
    rays = np.column_stack(((pixels-k[:2, 2])/k.diagonal()[:2], np.ones(len(pixels))))
    xyz = rays * depth[:, None]
    guess = inverse(a.mount) @ prior @ b.mount
    rotated = xyz - guess[:3, 3]
    front = (rotated[:, 2] > 0) & ((rotated @ guess[:3, :3])[:, 2] > 0)
    if front.sum() < 12:
        raise ValueError("too few visible features")
    pixels, xyz, rotated = pixels[front], xyz[front], rotated[front]
    H = k @ guess[:3, :3] @ np.linalg.inv(k)
    warped = cv2.warpPerspective(new, H, new.shape[::-1])
    seed = rotated[:, :2]/rotated[:, 2:] * k.diagonal()[:2] + k[:2, 2]
    xy, keep, error, back = single_scale_flow(old, warped, pixels, seed, 21)
    if b.frame.valid_mask is not None:
        # Require all interpolation taps of the warped LK window to be usable.
        mask = cv2.warpPerspective(b.frame.valid_mask.astype(np.float32), H, new.shape[::-1])
        support = patch_support(mask == 1., warped.shape, 12)
        keep &= supported(support, seed) & supported(support, xy)
    native = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(H).T
    uv = native[:, :2] / np.maximum(native[:, 2:], 1e-9)
    keep &= ((back < 1.2) & (error < 32) & (native[:, 2] > 0)
             & (uv >= 0).all(1) & (uv < new.shape[::-1]).all(1))
    # Even corners rejected by disparity refinement count against overlap.
    if keep.sum() < max(12, .15*count):
        raise InsufficientImageOverlap("insufficient bidirectional image overlap")
    delta = pnp_motion(xyz[keep], uv[keep], k, new.shape)
    return body_motion(delta, a.mount, b.mount)
