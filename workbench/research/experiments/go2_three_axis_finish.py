"""Measured forward, lateral and yaw brake with one-landing lookahead.

Construct for a forward three-axis release only. The forecast can change
the priority of an admissible lift. It cannot authorize a lift by itself.
"""
import numpy as np

if __package__:
    from .go2_repair_finish import RepairFinish, _tripod_margin
else:
    from go2_repair_finish import RepairFinish, _tripod_margin


class ThreeAxisFinish(RepairFinish):
    """Avoid using the last forefoot support window for a second hind swing.

    reserve   restore a short forefoot before a rear-first plan blocks its mate
    bridge    intervene only if a second rear placement would block both fronts
    mate      keep rear-first, choosing the mate of the reachable forefoot
    """

    def __init__(self, ref, stand, variant='transfer'):
        super().__init__(ref, stand, variant)
        self.strategy = variant.get('three_axis') if isinstance(variant, dict) else None
        if self.strategy not in (None, False, 'reserve', 'bridge', 'mate'):
            raise ValueError('Unknown three-axis landing strategy')
        self.changed = 0

    def _forward(self):
        yaw = self.attitude[2]
        return np.array([np.cos(yaw), np.sin(yaw)])

    def fore_margins(self, s, hind):
        """Geometric part of RepairFinish._support after this hind landing.

        Use the same midpoint, horizontal reaction allowance and 10 mm trunk
        offset. The earliest completion includes both touchdown observations.
        Pressure at that future instant is unknown and never presumed safe.
        """
        feet = s.feet[0].copy()
        feet[hind] = self.targets[hind]
        duration = .01*(self.swing_ticks+1+.5*self.front_ticks)
        center = s.pos[0, :2]+.010*self._forward()+duration*s.world_velocity[0, :2]
        margins = np.empty(2)
        for fore in (0, 1):
            triangle = feet[np.arange(4) != fore]
            height = s.pos[0, 2]-triangle[:, 2].mean()
            margins[fore] = _tripod_margin(triangle[:, :2], center)+.25*height
        return margins

    def _next_leg(self, s):
        # Leave the original hold, swing, landing checks and already restored
        # fronts alone. Both front contacts must be behind their destinations.
        if (not self.strategy or not self.guarded or self.leg is None or
                self.leg < 2 or self.step or len(self.done) > 1 or
                (self.done and self.done[0] < 2)):
            return self.leg
        axis = self._forward()
        lag = (self.targets[:2, :2]-s.feet[0, :2, :2]) @ axis
        if lag.min() <= 0. or s.world_velocity[0, :2] @ axis <= 0.:
            return self.leg
        if not self.done and self.strategy == 'bridge':
            return self.leg
        forecast = self.fore_margins(s, self.leg)
        if self.done:
            if forecast.max() >= 0.:
                return self.leg
        elif forecast[3-self.leg] >= 0.:
            return self.leg

        # Real current tripod load and pressure are mandatory, including
        # when the predicted window is closing. Prefer the larger margin.
        available = [self._support(s, i) for i in (0, 1)]
        fore = max((0, 1), key=lambda i: (available[i], lag[i]))
        if available[fore] < 0.:
            return self.leg
        if not self.done and self.strategy == 'mate':
            partner = 3-fore
            if (self._support(s, partner) >= 0. and
                    self.fore_margins(s, partner)[fore] >= 0.):
                return partner
            return self.leg
        return fore

    def _transfer(self, s):
        before = self.reordered
        super()._transfer(s)
        selected = self._next_leg(s)
        if selected == self.leg:
            return
        # RepairFinish._advance computes the real travel time and roll
        # limit for this selection before making the first motor target.
        self.leg = selected
        self.lift = s.feet[0, selected].copy()
        self.swing_ticks = self.front_ticks if selected < 2 else 12
        self.phase = 'place_'+('FL', 'FR', 'RL', 'RR')[selected]
        self.reordered = before+1
        self.changed += 1
