"""Draft 50 Hz compound tracking reward. Inputs use body axes and SI units."""
import numpy as np


def tracking_reward(linear_ratio, yaw_ratio, *, cross_mps=0., tilt_deg=0.,
                    stance_drift_m=0., residual_delta_fraction=0.):
    """Use signed tracking ratios only during commanded translation and rotation."""
    v = np.minimum(2., np.abs(1. - np.asarray(linear_ratio)))
    w = np.minimum(2., np.abs(1. - np.asarray(yaw_ratio)))
    score = 1. - .4*v - .4*w - .2*np.maximum(v, w)
    for value, scale, weight in ((cross_mps, .1, .10), (tilt_deg, 10., .20),
                                 (stance_drift_m, .01, .15), (residual_delta_fraction, 1., .05)):
        score = score - weight * np.minimum(2., np.abs(value) / scale)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite tracking reward")
    return score


def terminal_reward(*, home, fault, remaining_motion_steps):
    """Charge a fault for skipped steps at the lowest possible per-step score."""
    if remaining_motion_steps < 0 or (home and fault) or (remaining_motion_steps and not fault):
        raise ValueError("Inconsistent episode end")
    return 10. if home else -10. - 2.*remaining_motion_steps
