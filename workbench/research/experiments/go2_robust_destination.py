"""Probe the landing reference during the last fully airborne foot swing."""
import numpy as np

if __package__:
    from .go2_compound_finish import LoadedFinish
else:
    from go2_compound_finish import LoadedFinish


class Destination(LoadedFinish):
    def __init__(self, ref, stand, enabled):
        super().__init__(ref, stand)
        self.enabled = enabled
        self.decision = []

    def _place(self, s):
        i = self.leg
        if (len(self.done) == 3 and i is not None and self.swing_ticks >= 8
                and self.step == self.swing_ticks//2):
            loads = self.landing_loads
            if loads is None or self.decision:
                raise ValueError("Expected one guarded final transfer")
            # Never relocate the reference of a bearing toe. The base class
            # still waits for actual contact before completing this swing.
            gap = s.feet[0,i,2] - np.median(s.feet[0,self.done,2])
            previous_load = -1. if loads.prior is None else loads.prior[i]
            airborne = (loads.fresh and loads.prior is not None and loads.prior_stamp == loads.stamp-1
                        and previous_load <= 5. and loads.loads[i] <= 5. and gap > .005)
            self.decision.append(np.r_[loads.k, loads.stamp, i, self.step, self.swing_ticks,
                                       previous_load, loads.loads[i], gap, airborne,
                                       self.anchors[i], self.targets[i]])
            if self.enabled and airborne:
                self.anchors[i] = self.targets[i]
        return super()._place(s)
