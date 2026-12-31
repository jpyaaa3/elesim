"""Restrict the one-tick forecast to the calibrated initial arm posture."""
import numpy as np

if __package__:
    from .go2_compound_domains import HOME, TRACKING
else:
    from go2_compound_domains import HOME, TRACKING


def admission(arm0):
    """Decide once, from joint measurements at the last stationary sample."""
    measured = np.asarray(arm0, dtype=float)
    if measured.shape != (14,) or not np.isfinite(measured).all():
        raise ValueError('Missing or nonfinite initial arm measurement')
    # The wrist opens independently. The plate, wedge, and ten bend joints
    # must all start in the same pose used to characterize the estimator.
    error = abs(measured[:12] - np.repeat(HOME, (1, 1, 5, 5)))
    tolerance = np.repeat(TRACKING, (1, 1, 5, 5))
    return np.asarray([float(np.all(error <= tolerance)), error[0], error[1:].max()])
