"""Offline experiment on CTS targets before the learned residual and motor PD."""
import numpy as np


class ReversalSlew:
    # Near the 90th percentile of peak per-joint increments during lateral cruise.
    limit = .20

    def __init__(self):
        self.previous = None
        self.side = 0.
        self.active = False

    def apply(self, request, target):
        """Called once per 20 ms CTS update. Release cancels immediately."""
        side = request[1] if request[0] == 0 else 0.
        if side * self.side < 0:
            self.active = True
        self.side = side
        if not side:
            self.active = False
        if self.active:
            change = target - self.previous
            self.active = bool(np.any(abs(change) > self.limit))
            if self.active:
                target = self.previous + np.clip(change, -self.limit, self.limit)
        self.previous = target.copy()
        return target
