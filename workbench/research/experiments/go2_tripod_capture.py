"""Protect the last loaded diagonal within a three-axis, 24-tick CTS stop."""
import numpy as np

if __package__:
    from .go2_three_axis_finish import ThreeAxisFinish
else:
    from go2_three_axis_finish import ThreeAxisFinish


class TripodCapture(ThreeAxisFinish):
    """Change only the decay of the last CTS request, then retain mate placement.

    The clipping point, observations, position handoff and contact tests remain
    with the original controller. A command never increases after release.
    """

    def __init__(self, ref, stand, config):
        if not isinstance(config, dict) or config.get('three_axis') != 'capture':
            raise ValueError('Expected three_axis=capture')
        super().__init__(ref, stand, dict(config, three_axis='mate'))
        self.capture_pair = None
        self.capture_end = None
        self.confirmed = False

    def prepare_release(self, s):
        super().prepare_release(s)
        if (self.departing is not None or not self.swing_window or
                not self.verify_departure or self.variant != 'transfer'):
            return
        yaw = s.rpy[0, 2]
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        speed = s.world_velocity[0, :2] @ axis
        reach = (s.feet[0, :2, :2]-s.pos[0, :2]) @ axis
        lag = self.ref['feet'][:2, 0]-reach
        loads = s.loads[0]
        if speed <= 0. or lag.min() <= 0. or loads[:2].min() <= 5.:
            return
        # Over the unloading interval the trunk consumes more of the same
        # geometric allowance used in _support. Both forefeet are planted.
        height = s.pos[0, 2]-s.feet[0, :, 2].mean()
        if lag.max()+.010+.01*self.swing_window*speed < .25*height:
            return
        fore = int(np.argmax(lag))
        pair = [fore, 3-fore]
        receiver = [fore ^ 1, (3-fore) ^ 1]
        if min(loads[receiver]) <= 5.:
            return
        self.capture_pair = pair
        self.departing = pair

    def observe_release(self, age, s):
        if self.capture_pair is None:
            return super().observe_release(age, s)
        if self.departing is None:
            return
        loads = s.loads[0]
        receiver = loads[np.asarray(self.capture_pair) ^ 1]
        supported = receiver.min() > 5.
        free = (supported and receiver.sum() >= .4*loads.sum() and
                loads[self.capture_pair].max() <= 5.)
        self.confirmed = free and self.pair_unloaded
        self.pair_unloaded = free
        if not supported or self.confirmed:
            self.capture_end = age
        if self.capture_end is not None or age >= self.swing_window:
            self.departing = None

    def ramp_factor(self, elapsed_ticks):
        if self.capture_pair is None:
            return super().ramp_factor(elapsed_ticks)
        # A flat initial slope lets CTS complete its outgoing step. A late
        # transfer needs the softer profile longer. Both curves reach zero
        # at +24. The request already decays on +1, so release_offset stays 0.
        t = min(24., max(0., elapsed_ticks))
        end = self.capture_end
        if end is None or t <= end:
            return (1.-(t/24.)**4)**self.power
        remaining = 24.-end
        x = (t-end)/remaining
        start = (1.-(end/24.)**4)**self.power
        # Two consecutive confirmed samples permit a quicker taper. If
        # receiver load disappears early, fall back to immediate braking.
        u = x*x if self.confirmed else x
        return start*(1.-u)**max(1., self.power*remaining/24.)
