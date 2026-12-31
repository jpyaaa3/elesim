"""Reconstruct the final servo request from the separate post-actor hip log."""
from collections import ChainMap

import numpy as np


def final_servo(z):
    log = z["hip_log"]
    phases = z["robust_phase"]
    original = z["robust_targets"]
    ticks = np.flatnonzero(phases == "walk")
    if (not len(ticks) or log.shape != (len(ticks), 5) or not np.isfinite(log).all()
            or not np.array_equal(ticks, log[:, 0]) or original.shape != (len(phases), 50)
            or np.any(original[ticks, 1] != 0.) or np.any(z["write"][ticks, 1] != 0.)):
        raise ValueError("invalid hip correction timing")
    measured = z["robust_feedback"][ticks, 16:18]
    np.testing.assert_allclose(log[:, 1:3], measured, atol=1.e-6, rtol=0.)
    q = log[:, 1:3] * [1., -1.]
    advance = np.clip(np.diff(q, axis=0, prepend=np.ones((1, 2))), 0., .03)
    advance[np.diff(ticks, prepend=-1) != 1] = 0.
    offset = np.where(q >= .38, np.clip(2.*(q + 3.*advance - .44), 0., .06), 0.) * [-1., 1.]
    np.testing.assert_allclose(log[:, 3:], offset, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(original[ticks, 26:38]+original[ticks, 14:26],
                               original[ticks, 38:50], atol=1.e-12, rtol=0.)
    # The fixed post-actor term also applies with learned corrections off.
    # Preserve the raw recorded policy, its slew, and the motor writes.
    derived = original.copy()
    derived[ticks, 26:28] += offset
    derived[ticks, 38:40] += offset
    return ChainMap({"robust_targets": derived}, z)
