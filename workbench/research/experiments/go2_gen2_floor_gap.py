"""Level-ground D2 diagnostic for the settle phase after four landings."""
import numpy as np


class FloorGap:
    """Bound the remaining reach from the first settling sample of each stop."""

    def __init__(self):
        self.losses = 0
        self.scale = 1.

    def apply(self, s, adjust):
        feet = np.asarray(s.feet, dtype=float)
        loads = np.asarray(s.loads, dtype=float)
        delta = np.asarray(adjust, dtype=float)
        if feet.shape != (1, 4, 3) or loads.shape != (1, 4) or delta.shape != (4, 3):
            raise ValueError("expected four foot positions, loads and 3D corrections")
        if not all(np.isfinite(x).all() for x in (feet, loads, delta)):
            raise ValueError("non-finite settling input")

        # The caller has confirmed each landing separately. A momentary loss
        # of load can recur before two consecutive four-foot samples arrive.
        # Allow 2 mm beyond the observed gap for compliance and sensing delay.
        limit = np.ptp(feet[0, :, 2]) + .002
        longest = np.linalg.norm(delta, axis=1).max()
        if not np.isfinite(limit) or not np.isfinite(longest):
            raise ValueError("invalid settling distance")
        self.losses += int(loads.min() <= 5.)
        self.scale = 1.
        if longest <= limit:
            return adjust
        # Placement order can differ from sensor order. One common factor
        # preserves every direction and the relative motion of all four feet.
        self.scale = float(limit / longest)
        return self.scale * delta
