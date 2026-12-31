"""Pairwise object evidence only. No changes to geometry or surface topology."""
from __future__ import annotations

from numbers import Real
from typing import NamedTuple

import numpy as np


_MAX_VIEWS = 128
_MAX_POINTS = 1_000_000
_MAX_PAIRS = 500_000


class MaskConsensus(NamedTuple):
    joint: np.ndarray
    same: np.ndarray
    fraction: np.ndarray
    accepted: np.ndarray


def mask_consensus(pairs, views, *, min_views=3, min_fraction=.8, min_baseline_m=.02):
    """Vote for each proposed pair independently, preserving input order.

    pairs is an M x 2 integer array of distinct zero-based indices per row.
    Each view supplies (camera centre in map metres, N integer mask IDs).
    The caller has already checked visibility and mask quality. Zero abstains,
    positive IDs have meaning within this view alone. For each pair the first
    joint observation wins over later centres within min_baseline_m of it.
    A pair with no joint votes has fraction zero and is never accepted.
    """
    if (type(min_views) is not int or not 1 <= min_views <= _MAX_VIEWS
            or any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x)
                   for x in (min_fraction, min_baseline_m))
            or not 0 < min_fraction <= 1 or min_baseline_m <= 0):
        raise ValueError("invalid consensus thresholds")
    pairs = np.asarray(pairs)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) > _MAX_PAIRS
            or pairs.dtype.kind not in "iu" or np.any(pairs < 0) or np.any(pairs >= _MAX_POINTS)
            or np.any(pairs[:, 0] == pairs[:, 1])):
        raise ValueError("invalid fragment pairs")
    a, b = pairs.T
    joint = np.zeros(len(pairs), np.uint16)
    same = np.zeros_like(joint)
    centres = np.empty((_MAX_VIEWS, 3))
    # Two words per pair retain only which views voted. A nearby abstention
    # on one pair must not suppress its first useful observation.
    history = np.zeros((_MAX_VIEWS // 64, len(pairs)), np.uint64)
    size = None
    largest = int(pairs.max()) if len(pairs) else -1
    for i, (centre, ids) in enumerate(views):
        if i >= _MAX_VIEWS:
            raise ValueError("too many mask views")
        centre, ids = np.asarray(centre), np.asarray(ids)
        if (centre.shape != (3,) or centre.dtype.kind not in "fiu"
                or not np.isfinite(centre).all()):
            raise ValueError("invalid camera centre")
        if (ids.ndim != 1 or not largest < len(ids) <= _MAX_POINTS
                or (size is not None and len(ids) != size)
                or ids.dtype.kind not in "iu" or np.any(ids < 0)):
            raise ValueError("invalid or inconsistent mask IDs")
        size = len(ids)
        centres[i] = centre
        left, right = ids[a], ids[b]
        vote = (left != 0) & (right != 0)
        nearby = np.linalg.norm(centres[:i] - centres[i], axis=1) < min_baseline_m
        for word, flags in enumerate(history):
            bits = np.flatnonzero(nearby[word*64:(word+1)*64])
            if len(bits):
                mask = sum(1 << int(bit) for bit in bits)
                vote &= (flags & np.uint64(mask)) == 0
        history[i//64, vote] |= np.uint64(1 << (i % 64))
        joint += vote
        same += vote & (left == right)
    fraction = np.divide(same, joint, out=np.zeros(len(pairs)), where=joint > 0)
    return MaskConsensus(joint, same, fraction,
                         (joint >= min_views) & (fraction >= min_fraction))
