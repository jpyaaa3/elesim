"""Track only the last verified landmarks during a range outage.

Half the original visual landmarks can seed a second registration attempt.
The rest remain a veto. Tracks never publish a pose, supply a depth sample,
or contribute an extra graph edge.
"""
from __future__ import annotations

from copy import copy

import cv2
import numpy as np

from .geometry import inverse, transform
from .image_mask import gray_image, patch_support, supported
from .odometry import pnp_motion


def _image_id(frame):
    if (frame.bgr is None or frame.K is None or frame.q is None
            or (frame.image_seq is None) != (frame.image_stamp is None)):
        raise ValueError("missing calibrated image")
    if frame.image_stamp is not None:
        if abs(frame.image_stamp - frame.stamp) > .010:
            raise ValueError("unpaired image")
        return frame.image_seq, frame.image_stamp
    return frame.seq, frame.stamp


def _spread(uv, shape):
    if len(uv) < 24:
        return False
    singular = np.linalg.svd((uv - uv.mean(0)) / shape[::-1], compute_uv=False)
    return singular[-1] >= .08 * np.sqrt(len(uv))


def _seeds(sample, laser, gray):
    k = sample.frame.K
    support = patch_support(sample.frame.valid_mask, gray.shape, 12)
    if sample.depth is not None:
        mask = ((sample.depth >= .12) & (sample.depth <= 10.)).astype(np.uint8)
        if support is not None:
            mask &= support
        corners = cv2.goodFeaturesToTrack(gray, 480, .01, 6, mask=mask, blockSize=5)
        if corners is None:
            raise ValueError("no measured corners")
        uv = corners.reshape(-1, 2)
        x, y = uv.astype(int).T
        depth = sample.depth[y, x]
        xyz = np.column_stack(((uv - k[:2, 2]) / k.diagonal()[:2] * depth[:, None], depth))
        return uv, transform(sample.mount, xyz)

    # Project actual returns only. Keep the nearest hit per small image cell
    # to limit storage and reduce competition between near and far surfaces.
    body = transform(laser, sample.cloud)
    optical = transform(inverse(sample.mount), body)
    valid = (optical[:, 2] >= .12) & (optical[:, 2] <= 10.)
    indices = np.flatnonzero(valid)
    uv = optical[valid, :2] / optical[valid, 2:] * k.diagonal()[:2] + k[:2, 2]
    use = np.flatnonzero(((uv >= 4) & (uv < np.array(gray.shape[::-1]) - 4)).all(axis=1))
    if support is not None:
        use = use[supported(support, uv[use])]
    near = use[np.argsort(optical[indices[use], 2], kind="stable")]
    _, unique = np.unique((uv[near] // 6).astype(int), axis=0, return_index=True)
    keep = near[unique]
    if len(keep) > 480:
        keep = keep[np.linspace(0, len(keep)-1, 480, dtype=int)]
    return uv[keep].astype(np.float32), body[indices[keep]]


class ImageTracks:
    """A bounded, irreversible chain. Dropped landmarks are never reseeded."""

    def __init__(self, sample, laser):
        self.seq, self.stamp = _image_id(sample.frame)
        self.K = sample.frame.K
        self.gray = gray_image(sample.frame.bgr, sample.frame.valid_mask)
        self.pixels, self.body = _seeds(sample, laser, self.gray)
        self.initial = len(self.pixels)
        self.ids = np.arange(self.initial)
        self.steps = 0
        if not _spread(self.pixels, self.gray.shape):
            raise ValueError("insufficient measured image coverage")

    def advance(self, frame):
        seq, stamp = _image_id(frame)
        if (not 0 < stamp - self.stamp <= .35 or seq <= self.seq
                or not np.array_equal(frame.K, self.K)
                or frame.bgr.shape[:2] != self.gray.shape):
            raise ValueError("interrupted visual support")
        gray = gray_image(frame.bgr, frame.valid_mask)
        opts = dict(winSize=(21, 21), maxLevel=3)
        nxt, valid, error = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.pixels, None, **opts)
        back, checked, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, nxt, None, **opts)
        use = ((valid.ravel() != 0) & (checked.ravel() != 0) & (error.ravel() < 26)
               & (np.linalg.norm(self.pixels - back, axis=1) < 1.)
               & (np.linalg.norm(nxt - self.pixels, axis=1) < .15 * min(gray.shape))
               & (nxt >= 0).all(axis=1) & (nxt < gray.shape[::-1]).all(axis=1))
        if frame.valid_mask is not None:
            use &= supported(patch_support(frame.valid_mask, gray.shape, 12), nxt)
        if use.sum() < .25 * self.initial or not _spread(nxt[use], gray.shape):
            raise ValueError("lost visual support")
        self.pixels, self.body = nxt[use], self.body[use]
        self.ids = self.ids[use]
        self.seq, self.stamp, self.gray = seq, stamp, gray
        self.steps += 1

    def split(self):
        """Keep the same proposal and veto identities even as tracks drop out."""
        groups = []
        for parity in (0, 1):
            use = self.ids % 2 == parity
            group = copy(self)
            group.initial = len(range(parity, self.initial, 2))
            group.ids, group.body, group.pixels = self.ids[use], self.body[use], self.pixels[use]
            if len(group.pixels) < .25 * group.initial or not _spread(group.pixels, self.gray.shape):
                raise ValueError("insufficient independent track support")
            groups.append(group)
        return groups

    def body_prior(self, mount):
        """Propose old body from new body using only this group's landmarks."""
        camera = pnp_motion(self.body, self.pixels, self.K, self.gray.shape)
        return camera @ inverse(mount)

    def verify(self, delta, mount):
        """Project landmarks from the old body through the new measured FK."""
        xyz = transform(inverse(delta @ mount), self.body)
        front = xyz[:, 2] > .12
        uv = xyz[front, :2] / xyz[front, 2:] * self.K.diagonal()[:2] + self.K[:2, 2]
        residual = np.linalg.norm(uv - self.pixels[front], axis=1)
        good = residual < 2.5
        if good.sum() < .7 * len(self.pixels) or not _spread(uv[good], self.gray.shape):
            raise ValueError("image tracks reject proposed pose")
        return dict(images=self.steps, landmarks=int(good.sum()),
                    median_error_px=float(np.median(residual)))
