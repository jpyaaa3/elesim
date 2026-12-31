"""Preserve the first landing's preload during its partner's swing."""
import numpy as np

if __package__:
    from .go2_robust_destination import Destination
else:
    from go2_robust_destination import Destination


def retention(previous, current, age, toe):
    # Extrapolate only the loss of support over the measurement delay.
    # The default withdraws 55% of the static preload. Do not withdraw
    # that share if measured load is already below it.
    reference = current.sum()/4.
    if reference <= 5. or min(previous[toe], current[toe]) <= 5.:
        return 0.
    projected = current[toe] + age*min(0., current[toe]-previous[toe])
    return float(np.clip(1.-max(0., projected-5.)/reference, 0., .55))


class Corner(Destination):
    def __init__(self, ref, stand, enabled):
        super().__init__(ref, stand, True)
        self.retain = enabled
        self.corner = []
        self.share = 0.

    def _place(self, s):
        goal = super()._place(s)
        if len(self.done) != 1 or self.leg != 3-self.done[0] or self.step < 1:
            return goal
        toe = self.done[0]
        load = self.landing_loads
        if self.step == 1:
            if self.corner or not load.fresh or load.prior is None:
                raise ValueError("Missing first diagonal lift evidence")
            if load.prior_stamp+1 == load.stamp:
                self.share = retention(load.prior, load.loads, load.k-load.stamp, toe)
        # The parent's swing polynomial rises in two ticks. A three-tick
        # pulse never exceeds the released preload, even at the endpoints.
        w = np.clip(min(self.step, self.swing_ticks-self.step)/3., 0., 1.)
        delta = w*np.clip(self.share*self.preload[toe], -.03, .03)
        self.corner.append(np.r_[load.k, load.stamp, toe, self.step, self.swing_ticks,
                                self.share, delta])
        if self.retain:
            goal[toe] += delta
        return goal
