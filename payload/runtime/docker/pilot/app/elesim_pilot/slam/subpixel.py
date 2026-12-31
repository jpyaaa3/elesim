"""Subpixel correspondences for rectified stereo and camera recovery."""
from __future__ import annotations

import cv2
import numpy as np

from .image_mask import gray_image, patch_support, supported


def single_scale_flow(old, new, pixels, seed, size):
    # The calibrated warp has already removed the bulk motion. Coarser
    # pyramids mix black image borders and parallax from different surfaces.
    opts = dict(winSize=(size, size), maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    xy, valid, error = cv2.calcOpticalFlowPyrLK(old, new, pixels, seed.astype(np.float32), **opts)
    back, checked, _ = cv2.calcOpticalFlowPyrLK(new, old, xy, pixels.copy(), **opts)
    keep = ((valid.ravel() != 0) & (checked.ravel() != 0)
            & (xy >= 0).all(1) & (xy < new.shape[::-1]).all(1))
    return xy, keep, error.ravel(), np.linalg.norm(back-pixels, axis=1)


def refine_disparity(left, right, uv, depth, scale, *, require_patch=False, right_support=None):
    # Only refine pixels that SGBM already accepted in both directions.
    guess = scale/depth
    seed = uv.copy()
    seed[:, 0] -= guess
    xy, keep, error, back = single_scale_flow(left, right, uv, seed, 11)
    disparity = uv[:, 0] - xy[:, 0]
    keep &= ((error < 26) & (back < .5) & (disparity >= 1.)
             & (abs(disparity-guess) < .75) & (abs(xy[:, 1]-uv[:, 1]) < .5))
    if right_support is not None:
        keep &= supported(right_support, seed) & supported(right_support, xy)
    if require_patch:
        # The disparity search may have artificial borders. Both LK patches
        # and their initial guess must lie inside the real image pair.
        for points in (uv, seed, xy):
            keep &= ((points >= 5).all(1) & (points <= np.array(left.shape[::-1])-6).all(1))
    return keep, scale/disparity[keep]


def refine_map_depth(left_bgr, right_bgr, depth, scale, stride, *,
                     valid_mask=None, right_valid_mask=None):
    """Refine only rays requested at reintegration. Never fill a stereo hole."""
    if type(stride) is not int or stride < 1:
        raise ValueError("expected a positive stereo map stride")
    left = gray_image(left_bgr, valid_mask)
    right = gray_image(right_bgr, right_valid_mask)
    support = patch_support(right_valid_mask, right.shape, 7)
    out = np.zeros_like(depth)
    use = depth[::stride, ::stride] > 0.
    if valid_mask is not None:
        use &= patch_support(valid_mask, left.shape, 7)[::stride, ::stride]
    y, x = np.nonzero(use)
    x *= stride
    y *= stride
    # Bound LK working storage on high-resolution captures.
    for start in range(0, len(x), 16384):
        u, v = x[start:start+16384], y[start:start+16384]
        pixels = np.column_stack((u, v)).astype(np.float32)
        try:
            keep, values = refine_disparity(left, right, pixels, depth[v, u], scale,
                                            require_patch=True, right_support=support)
        except cv2.error as exc:
            raise ValueError("stereo map refinement failed") from exc
        out[v[keep], u[keep]] = values
    return out
