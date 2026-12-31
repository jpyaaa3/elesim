"""Guard the final forefoot support window during a descending three-axis stop."""
import numpy as np

if __package__:
    from .go2_tripod_capture import TripodCapture
else:
    from go2_tripod_capture import TripodCapture


class TripodReceive(TripodCapture):
    """Retain the capture ramp. Restore a front toe before its support is lost."""

    def __init__(self, ref, stand, config):
        if not isinstance(config, dict) or config.get('three_axis') != 'receive':
            raise ValueError('Expected three_axis=receive')
        super().__init__(ref, stand, dict(config, three_axis='capture'))
        self.previous_support = np.zeros(2, dtype=bool)

    def receiving_margins(self, s, hind):
        # The stance servo already plans to descend toward the loaded Stand
        # height. Do not count its temporary extra height as reaction authority
        # for a lift that would start only after the proposed hind landing.
        drop = max(0., s.pos[0, 2]-self.center[2])
        return self.fore_margins(s, hind)-.25*drop

    def _transfer(self, s):
        if self.capture_pair is None or not self.guarded or self.done or self.leg is not None:
            return super()._transfer(s)
        before, changed = self.reordered, self.changed
        previous = self.previous_support
        support = np.array([self._support(s, i) for i in (0, 1)])
        self.previous_support = support >= 0.
        super()._transfer(s)
        if self.leg is None or self.leg < 2 or self.step:
            return
        axis = self._forward()
        lag = (self.targets[:2, :2]-s.feet[0, :2, :2]) @ axis
        if (lag.min() <= 0. or s.world_velocity[0, :2] @ axis <= 0. or
                self.receiving_margins(s, self.leg).max() >= 0.):
            return
        # A prediction may change priority, never certify support. Require
        # the same real three contacts, pressure and geometry twice for the
        # alternate lift. If no front is supported, keep the original catch.
        fore = int(np.argmax(support))
        if support[fore] < 0.:
            return
        if not previous[fore]:
            self.leg = None
            self.phase = 'transfer'
            self.held_transfers += 1
            self.reordered, self.changed = before, changed
            return
        self.leg = fore
        self.lift = s.feet[0, fore].copy()
        self.swing_ticks = self.front_ticks
        self.phase = 'place_'+('FL', 'FR')[fore]
        self.reordered, self.changed = before+1, changed+1
