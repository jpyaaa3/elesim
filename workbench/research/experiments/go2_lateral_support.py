"""Post-freeze full-speed lateral brake. Only consumes the delivered sample."""
import numpy as np

if __package__:
    from .go2_compound_finish import LoadedFinish
else:
    from go2_compound_finish import LoadedFinish


class LateralSupport(LoadedFinish):
    """Keep part of the first forefoot preload through a falling impact."""

    def __init__(self, ref, stand, config):
        super().__init__(ref, stand)
        if config not in ({"mode": "load"}, {"mode": "landing"}):
            raise ValueError("Expected lateral support mode load or landing")
        self.align_landing = config["mode"] == "landing"
        self.previous_load = None
        self.falling = False

    def _advance(self, s):
        super()._advance(s)
        loads = s.loads[0]
        if (len(self.done) == 1 and self.done[0] < 2 and self.leg == 3 - self.done[0]
                and self.step == 0 and self.previous_load is not None):
            # The two samples certifying contact can both be part of one
            # impact. Detect this before removing the diagonal preload.
            toe = self.done[0]
            previous = self.previous_load[toe]
            self.falling = bool(previous > .4 * self.previous_load.sum()
                                and 5. < loads[toe] < .75 * previous)
        self.previous_load = loads.copy()

        if (self.align_landing and self.falling and len(self.done) == 3
                and self.leg is not None and self.leg < 2
                and self.step == self.swing_ticks // 2):
            # Both IK samples are fully on the swing curve here. Blend
            # back to the destination, not the toe's old support point.
            # LoadedFinish still requires two actual contacts to mark done.
            self.anchors[self.leg] = self.targets[self.leg]

    def _place(self, s):
        goal = super()._place(s)
        if self.falling and len(self.done) == 1 and self.leg == 3 - self.done[0]:
            toe = self.done[0]
            # The parent withdraws 55% of this preload during the hind
            # swing. Restore at most 32 percentage points over three ticks
            # without adding time, modifying the swing or exceeding Stand.
            weight = np.clip(min(self.step, self.swing_ticks - self.step) / 3., 0., 1.)
            goal[toe] += weight * np.clip(.32 * self.preload[toe], -.03, .03)
        return goal
