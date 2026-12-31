"""Offline policy improvement on paired motor interventions.

The matched returns include terminal outcomes. A single very large rescue
must not dictate a correction for every stride. Estimate a bounded preference
then subtract the largest observed upward leverage of any individual pair.
Only the resulting linear coefficients are needed at inference.
"""
import numpy as np

from .go2_robust_context import SHAPE

# A tick of contiguous Stand is worth 1/25 in the registered stop reward.
TICK = 1./25.


def direction(rows):
    if len(rows) < 2:
        return np.zeros(SHAPE[1]), 0.
    x = np.stack([a for a, _, _ in rows])
    delta = np.asarray([d for _, d, _ in rows], dtype=float)
    if (x.shape != (len(rows), SHAPE[1]) or not np.all(x[:,0] == 1.)
            or not np.isfinite(x).all() or not np.isfinite(delta).all()):
        raise ValueError('Invalid matched observations')
    y = delta / (TICK + np.abs(delta))

    def solve(a, b):
        return np.linalg.solve(a.T @ a + .5*np.eye(a.shape[1]), a.T @ b)

    weights = solve(x, y)
    jackknife = []
    for j in range(len(rows)):
        mask = np.arange(len(rows)) != j
        jackknife.append(solve(x[mask], y[mask]))
    shift = float((x @ (weights - np.stack(jackknife)).T).max(initial=0.))
    # This bounds predictions only at logged states. New states require
    # fresh physical evaluation, including the original successes.
    weights[0] -= shift
    return weights, shift


def improve(groups):
    if len(groups) != SHAPE[0]:
        raise ValueError('Missing family or decision rows')
    weights = np.zeros(SHAPE)
    margins = np.zeros(len(groups))
    for i, rows in enumerate(groups):
        weights[i], margins[i] = direction(rows)
    return weights, margins
