"""Terminal pitch diagnostic, separate from the registered start controller."""
import numpy as np

if __package__:
    from .go2_gen2_stand_trim import StandTrim
else:
    from go2_gen2_stand_trim import StandTrim


class SettledTrim(StandTrim):
    """Diagnostic for pitch lag after landing. Warm-up keeps StandTrim."""

    def apply(self, s):
        delta = super().apply(s)
        if self.age == 0 or not delta.any():
            return delta
        # Scale the balanced wrench uniformly, preserving zero net force.
        # At full gain the requested moment is <=2.5 Nm and the per-foot
        # force correction is <=12.5% of load above the 5 N reserve.
        err = abs(float(s.rpy[0, 1]) - self.pitch)
        ramp = np.clip((np.rad2deg(err) - .70) / .30, 0., 1.)
        gain = 1. + .5625 * ramp
        peak = np.max(abs(delta))
        return delta * min(gain, .005 * self.age / (20. * peak))
