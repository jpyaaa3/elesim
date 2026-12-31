"""Recheck the last support triangle after the first body shift has settled."""
import numpy as np


class RevisedTransfer:
    """Keep the original ramp, add one bounded correction, then ease back."""

    def __init__(self, initial, tick, correction):
        self.initial = initial
        self.begin = tick
        self.correction = correction
        # Same maximum rate as 30 mm in 24 ticks under a cubic blend.
        self.duration = max(12, int(np.ceil(np.linalg.norm(correction)*24/.030)))
        self.return_age = None

    @staticmethod
    def _blend(x):
        u = min(1., max(0., x))
        return u*u*(3.-2.*u)

    def displacement(self, tick):
        stop = self.return_age
        t = tick if stop is None else min(tick, stop)
        p = self.initial.displacement(t) + self.correction*self._blend((t-self.begin)/self.duration)
        return p if stop is None else p*self._blend(1.-(tick-stop)/24.)


def recheck_support(brake, sample, tripod_shift):
    """Adjust stance only. The original controller still authorizes every lift."""
    shift = brake.final_shift
    if (shift is None or isinstance(shift, RevisedTransfer) or shift.return_age is not None
            or not brake.guarded or brake.leg is not None or brake.phase != "transfer"
            or len(brake.done) != 3 or brake.age < shift.begin+24):
        return
    leg = next(i for i in range(4) if i not in brake.done)
    size = np.linalg.norm(shift.offset)
    if leg >= 2 or not 0. < size < .030-1.e-9:
        return
    # The rear feet can alternate load as the front pair brakes. Require
    # a second loaded observation within 30 ms of the first. A projected
    # margin can move the reference but cannot substitute for contact.
    if not np.all(sample.loads[0] > 5.):
        return
    request = tripod_shift(sample.feet[0], sample.pos[0], sample.world_velocity[0],
                           brake.attitude[2], leg, brake.front_ticks)
    direction = shift.offset/size
    extra = min(.030-size, float(request @ direction))
    if not np.isfinite(request).all() or extra <= 0.:
        brake.shift_observation = None
        return
    previous = getattr(brake, "shift_observation", None)
    brake.shift_observation = brake.age, extra
    if previous is not None and 0 < brake.age-previous[0] <= 3:
        brake.final_shift = RevisedTransfer(shift, brake.age, direction*min(extra, previous[1]))
