"""Visibility of rectified wrist pixels. True means usable scene evidence."""
from __future__ import annotations

import cv2
import numpy as np


def _check(mask, shape):
    if (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
            or mask.ndim != 2 or mask.shape != shape):
        raise ValueError("expected a boolean pixel mask matching the image")


def mask_depth(depth_m, valid_mask):
    """Drop entire rays. Masked returns supply neither a surface nor free space."""
    if depth_m is None or valid_mask is None:
        return depth_m
    _check(valid_mask, depth_m.shape)
    return np.where(valid_mask, depth_m, 0.)


def gray_image(bgr, valid_mask):
    # LK pyramids and SGBM path costs can reach outside a single patch.
    # Remove the colour there as well as vetoing matches near the silhouette.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if valid_mask is not None:
        _check(valid_mask, gray.shape)
        gray[~valid_mask] = 127
    return gray


def patch_support(valid_mask, shape, radius):
    """Admit patch centres only when their neighbourhood avoids the robot."""
    if valid_mask is None:
        return None
    _check(valid_mask, shape)
    kernel = np.ones((2*radius + 1, 2*radius + 1), np.uint8)
    return cv2.erode(valid_mask.view(np.uint8), kernel).view(np.bool_)


def supported(support, xy):
    """Look up subpixel centres without indexing failed or out-of-frame tracks."""
    inside = ((xy >= 0) & (xy < support.shape[::-1])).all(axis=1)
    x, y = xy[inside].astype(np.intp).T
    inside[inside] = support[y, x]
    return inside
