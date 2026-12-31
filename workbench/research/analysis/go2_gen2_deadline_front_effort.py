"""Signed commanded work of the two front calves on a recorded joint path."""
import numpy as np

from .go2_gen2_deadline_clip_clock import motor, require


def limits(z, t):
    """Return actual, optimistic minimum and maximum work in J at 80–160 ms.

    CTS, measured motion, PD gains and the velocity-dependent motor clips stay
    fixed. The bounds relax the 50 Hz hold and 0.01 rad/update slew limit:
    each calf can independently replace its entire residual at every 10 ms
    sample. The endpoints need not be attainable by a policy in closed loop.
    """
    x, torque, _, issued, lower, upper = motor(z)
    require(isinstance(t, (int, np.integer)) and not isinstance(t, bool)
            and 0 <= t <= len(torque)-16, "incomplete front work window")
    start, end = int(t)+8, int(t)+16
    require(torque[start:end].all(), "position control in front work window")
    # motor() returns joint-major arrays. Write k drives the interval k to k+1.
    calves = np.s_[start:end, 8:10]
    q = x[start:end+1, 28:30]
    step = np.diff(q, axis=0)
    base = z["robust_targets"][start:end, 34:36]
    velocity = x[start:end, 40:42]

    def work(offset):
        demand = 20.*((base+offset)-q[:-1]) - .5*velocity
        return np.clip(demand, lower[calves], upper[calves])*step

    low, high = work(-.04), work(.04)
    # For negative travel the maximum torque gives the minimum signed work.
    return (float((issued[calves]*step).sum()),
            float(np.minimum(low, high).sum()), float(np.maximum(low, high).sum()))
