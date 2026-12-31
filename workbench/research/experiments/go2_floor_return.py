"""Reduce a delayed stance correction when already landed feet unload again."""
import numpy as np


class FloorReturn:
    """One per stop. Uses delivered foot centres and contact loads only."""

    def __init__(self):
        self.losses = 0
        self.scale = 1.
        self.bearing = 0
        self.rebound = False

    def apply(self, s, adjust):
        # The first placement still needs the full vertical reach. Once a
        # complete footprint has carried two samples, a short unload is no
        # longer a reason to chase the original world anchor by centimetres.
        if s.loads[0].min() <= 5.:
            self.losses += 1
            self.rebound |= self.bearing >= 2
            self.bearing = 0
        else:
            self.bearing += 1
        self.scale = 1.
        if not self.rebound:
            return adjust
        # On level ground the measured span in foot heights bounds the gap.
        # Allow another 2 mm for the compliant contact and the sensor delay.
        # Keep the original direction and its downward-only correction.
        gap = np.ptp(s.feet[0,:,2])
        longest = np.linalg.norm(adjust,axis=1).max()
        if longest <= gap + .002:
            return adjust
        self.scale = float((gap + .002)/longest)
        return self.scale*adjust
