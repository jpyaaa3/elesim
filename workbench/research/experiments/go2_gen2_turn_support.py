"""Select a forward turn's deceleration from the last CTS support sample."""
import numpy as np


def supported_tripod(sample, fore):
    """Check for spare reach under the original diagonal and a new front contact."""
    loads = sample.loads[0]
    hind = 3 - fore
    if min(loads[:2]) <= 5. or loads[hind] <= max(5., .10 * loads.sum()):
        return False
    yaw = sample.rpy[0, 2]
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    reach = (sample.feet[0, fore, :2] - sample.pos[0, :2]) @ forward
    # Use the same half-stance boundary as the original release classifier.
    return bool(reach >= .5 * .193)


def supported_turn(parent):
    """Only change the ramp when the full transfer window was used."""
    class SupportedTurn(parent):
        def observe_release(self, age, s):
            super().observe_release(age, s)
            if (age == self.swing_window and self.soft_taper and self.turn_pair is not None
                    and supported_tripod(s, self.turn_pair[0])):
                self.soft_taper = False

    return SupportedTurn
