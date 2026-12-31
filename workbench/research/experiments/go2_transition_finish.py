"""Offline forward T brake with two-sample tripod choice and footprint settling."""
from types import SimpleNamespace

import numpy as np

if __package__:
    from .go2_arm_settle import ArmSettle
    from .go2_repair_finish import RepairFinish
else:
    from go2_arm_settle import ArmSettle
    from go2_repair_finish import RepairFinish


def support_sample(s):
    """Retain the preceding delivered geometry, never a live simulator view."""
    return SimpleNamespace(**{field: getattr(s, field).copy()
                              for field in ('loads', 'feet', 'pos', 'world_velocity')})


def prefer_hind(brake, previous, current, fore):
    """Only replace a feasible fore lift if its diagonal mate dominates twice."""
    hind = 3-fore
    for s in (previous, current):
        a, b = brake._support(s, fore), brake._support(s, hind)
        if not 0. <= a < b or not np.isfinite(b):
            return False
        distance = np.linalg.norm(
            brake.targets[[fore, hind], :2]-s.feet[0, [fore, hind], :2], axis=1)
        if not np.isfinite(distance).all() or not distance[1] < distance[0]:
            return False
    return True


class TransitionFinish(RepairFinish):
    """One fixed forward brake, preserving catch timing, checks and ramp."""

    def __init__(self, ref, stand, variant):
        if (not isinstance(variant, dict) or variant.get('transition_finish') is not True
                or variant.get('mode') != 'transfer' or variant.get('front_pair')
                or variant.get('three_axis')):
            raise ValueError('Expected one forward transition law')
        super().__init__(ref, stand, variant)
        self.settle = ArmSettle({'mode': 'shape'})
        self.previous_support = None
        self.changed_order = False
        self.changed_shape = False

    def _transfer(self, s):
        super()._transfer(s)
        # The parent confirms the second landing and checks the proposed
        # support triangle first. Its pending transfer must not be bypassed.
        fore = self.leg
        if (fore in (0, 1) and not self.step
                and self.done == [fore+2, fore ^ 1]
                and self.previous_support is not None
                and prefer_hind(self, self.previous_support, s, fore)):
            self.leg = 3-fore
            self.lift = s.feet[0, self.leg].copy()
            self.swing_ticks = 12
            self.phase = 'place_RL' if self.leg == 2 else 'place_RR'
            self.reordered += 1
            self.changed_order = True
        # Only the second-to-third lift can require the prior sample.
        if len(self.done) == 1 or (len(self.done) == 2 and self.leg is None):
            self.previous_support = support_sample(s)
        else:
            self.previous_support = None

    def command(self, s, tau):
        goal = super().command(s, tau)
        settled = self.settle.apply(self, s, goal)
        if goal is not None and settled is not goal and not np.array_equal(settled, goal):
            self.changed_shape = True
        return settled
