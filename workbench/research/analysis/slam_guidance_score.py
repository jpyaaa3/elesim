"""Independent pixel metrics for metric optical Z completion.

Zero means no observation. A missing reference never labels a ray as free.
All errors concern depth, not Euclidean distance along the camera ray.
"""
from __future__ import annotations

from numbers import Real

import numpy as np


_TOLERANCE = .02


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _rounding(z):
    # A nominal 0.50 - 0.48 m comparison in float32 exceeds 2 cm by 11 nm.
    # Bound each floating input's representation error by half a local ULP.
    return np.spacing(z).astype(float)*.5 if z.dtype.kind == "f" else np.zeros(z.shape)


def _metrics(truth, values, region, near, far):
    """Count every positive claim, including estimates outside the allowed range."""
    pixels = int(region.sum())
    mask = region & (values > 0)
    z, estimates = truth[mask], values[mask]
    usable = (estimates >= near) & (estimates <= far)
    error = np.abs(estimates.astype(float) - z.astype(float))
    relative = error / z
    correct = int(np.count_nonzero(usable & (error <= _TOLERANCE + _rounding(z) + _rounding(estimates))))
    return dict(
        pixels=pixels, predictions=len(z), usable=int(usable.sum()), correct_2cm=correct,
        coverage=_fraction(int(usable.sum()), pixels),
        precision_2cm=_fraction(correct, len(z)), recall_2cm=_fraction(correct, pixels),
        median_m=float(np.median(error)) if len(z) else None,
        p95_m=float(np.percentile(error, 95)) if len(z) else None,
        abs_rel=float(relative.mean()) if len(z) else None,
        p95_relative=float(np.percentile(relative, 95)) if len(z) else None)


def _edges(truth, predicted, holes):
    """One-pixel boundary band, with no unknown-depth silhouette inferred.

    A known four-neighbour jump > 4 cm separates two 2 cm tolerance
    intervals. A new value between the surfaces or copied from the opposite
    interval counts as a false bridge. A foreground spike away from the
    neighbour still hurts edge precision, but is not a bridge.
    """
    boundary = np.zeros_like(holes)
    between = np.zeros_like(holes)
    opposite = np.zeros_like(holes)
    z = truth.astype(float, copy=False)
    delta = predicted.astype(float, copy=False) - z
    truth_rounding, predicted_rounding = _rounding(truth), _rounding(predicted)
    for axis in (0, 1):
        for first, second in ((slice(1, None), slice(None, -1)),
                              (slice(None, -1), slice(1, None))):
            here = (first, slice(None)) if axis == 0 else (slice(None), first)
            there = (second, slice(None)) if axis == 0 else (slice(None), second)
            jump = z[there] - z[here]
            gap = np.abs(jump)
            step = 2*_TOLERANCE + truth_rounding[here] + truth_rounding[there]
            edge = holes[here] & (z[there] > 0) & (gap > step)
            boundary[here] |= edge
            toward = delta[here] * np.sign(jump)
            tolerance = _TOLERANCE + predicted_rounding[here]
            bad = edge & (predicted[here] > 0) & (toward > tolerance + truth_rounding[here])
            between[here] |= bad & (toward < gap - tolerance - truth_rounding[there])
            opposite[here] |= bad & (np.abs(toward-gap) <= tolerance + truth_rounding[there])
    # At corners, count each pixel once even if several neighbours disagree.
    return boundary, between & ~opposite, opposite


def score(truth, sparse, predicted, *, near=.12, far=1.6):
    """Score equally shaped 2D arrays in metres. Relative errors are fractions.

    Coverage counts in-range estimates per evaluable pixel. Fill fraction
    counts them among holes with in-range reference depth only. Precision
    divides correct estimates by all positive predictions on that region.
    Undefined ratios and errors are None. Out-of-range and unknown truth
    remain separate audit counts, never negative training examples.
    """
    if (any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v)
            for v in (near, far)) or not 0 < near < far):
        raise ValueError("expected a positive finite near/far interval")
    truth, sparse, predicted = map(np.asarray, (truth, sparse, predicted))
    if (truth.ndim != 2 or not truth.size
            or any(a.shape != truth.shape or a.dtype.kind not in "fiu"
                   or not np.isfinite(a).all() or np.any(a < 0)
                   for a in (truth, sparse, predicted))):
        raise ValueError("expected equally sized finite nonnegative 2D depths")
    valid = (truth >= near) & (truth <= far)
    measured = valid & (sparse >= near) & (sparse <= far)
    holes = valid & (sparse == 0)
    inputs = _metrics(truth, sparse, valid, near, far)
    original = _metrics(truth, predicted, measured, near, far)
    original["removed"] = int(np.count_nonzero(measured & (predicted == 0)))
    original["changed"] = int(np.count_nonzero(measured & (predicted > 0) & (sparse != predicted)))
    filled = _metrics(truth, predicted, holes, near, far)
    boundary, between, opposite = _edges(truth, predicted, holes)
    edges = _metrics(truth, predicted, boundary, near, far)
    false = int(between.sum() + opposite.sum())
    edges.update(false_bridge_pixels=false, false_bridge_fraction=_fraction(false, edges["predictions"]),
                 intermediate_pixels=int(between.sum()), opposite_surface_pixels=int(opposite.sum()))
    excluded = {}
    for name, mask in (("near", (truth > 0) & (truth < near)),
                       ("far", truth > far), ("unknown", truth == 0)):
        claims = mask & (predicted > 0)
        excluded[name+"_pixels"] = int(mask.sum())
        excluded[name+"_predictions"] = int(claims.sum())
        excluded[name+"_fills"] = int(np.count_nonzero(claims & (sparse == 0)))
    excluded["out_of_range_inputs_on_valid_truth"] = int((valid & (sparse > 0) & ~measured).sum())
    return dict(
        **_metrics(truth, predicted, valid, near, far),
        input_coverage=inputs["coverage"], fill_fraction=filled["coverage"],
        inputs=inputs, measured=original, filled=filled, edges=edges, excluded=excluded)
