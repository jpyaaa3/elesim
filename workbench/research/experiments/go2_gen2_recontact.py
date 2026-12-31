"""Late braking experiment for repeated rear unloading on flat ground.

The measurement passed to touchdown, tripod and Stand checks is unchanged.
Limit only the command that retracts an already placed foot from its measured
ground anchor. An actual loss still gets the normal downward reach immediately.
"""
from collections import deque

import numpy as np


class RearContact:
    def __init__(self):
        self.recent = deque(maxlen=8)
        self.active = False

    def weights(self, loads, previous, done, swing):
        free = np.clip((15.-loads)/10., 0., 1.)
        nominal = np.maximum(free, previous-.20)
        if swing is not None or len(done) < 3 or 2 not in done or 3 not in done:
            self.recent.clear()
            return nominal
        self.recent.append(loads[2:] <= 5.)
        if len(self.recent) == self.recent.maxlen:
            # Count distinct unloads, including a loss already in progress
            # when the window begins. One long absence counts only once.
            missing = np.asarray(self.recent)
            events = missing[0] + np.count_nonzero(missing[1:] & ~missing[:-1], axis=0)
            self.active |= bool(np.any(events >= 3))
        if self.active:
            # The geometric correction is limited to 50 mm per coordinate.
            # Decay its weight at most 0.04 per tick (2 mm at maximum reach).
            nominal[2:] = np.maximum(nominal[2:], previous[2:]-.04)
        return nominal
