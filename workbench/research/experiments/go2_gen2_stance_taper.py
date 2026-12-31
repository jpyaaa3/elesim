"""Offline CTS taper when the outgoing forefoot still bears the turn."""

import numpy as np


def turn_stance(sample):
    """Find the outgoing forefoot and yaw rate at a forward transfer release.

    The caller checks transfer mode, departure verification and the swing window.
    This result never authorizes a lift or certifies support from a rear toe.
    """
    _, pitch, yaw = sample.rpy[0]
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    speed = sample.world_velocity[0, :2] @ forward
    if not (speed >= .50 and pitch >= np.deg2rad(5.)):
        return None
    reach = (sample.feet[0, :, :2]-sample.pos[0, :2]) @ forward
    loads = sample.loads[0]
    leg = int(np.argmax(loads[:2]))
    opposite = 3-leg
    rate = sample.omega[0, 2]
    # Project the planted toe to the midpoint of the 240 ms taper.
    reserve = reach[leg] - .12*speed
    if (loads[leg] > 5. and np.count_nonzero(loads > 5.) == 1
            and reserve < 0. and (1.-2.*leg)*rate < 0.):
        return leg, float(rate)
    if (min(loads[[leg, opposite]]) > 5. and max(loads[[leg^1, opposite^1]]) <= 5.
            and reserve < .5*.193):
        return leg, float(rate)
    return None


def isolated_turn_stance(sample):
    """Restrict the release trigger to the single loaded forefoot study."""
    if np.count_nonzero(sample.loads[0] > 5.) != 1:
        return None
    return turn_stance(sample)


def unfinished_turn(leg, yaw_rate, front_loads):
    """Use the outer stance only while the opposite forefoot has not taken over."""
    if leg not in (0, 1):
        raise ValueError("expected forefoot index")
    return bool((1-2*leg)*yaw_rate < 0. and front_loads[leg] > max(5., front_loads[1-leg]))


def stance_taper(progress, exponent):
    """Start braking with zero slope while keeping the same 240 ms deadline."""
    if not (0. <= progress <= 1. and exponent >= 1.):
        raise ValueError("invalid brake progress")
    return (1.-progress*progress)**exponent


def turn_transfer(parent):
    """Keep a short loaded stance through the existing CTS release window.

    The parent owns consecutive unload confirmation, CTS alignment, every leg
    lift and the position servo. Only a still-loaded outside foot at the end
    of the window needs the slower start to the remaining velocity ramp.
    """
    class TurnTransfer(parent):
        turn_pair = None
        soft_taper = False

        def prepare_release(self, s, **kwargs):
            super().prepare_release(s, **kwargs)
            self.turn_pair = None
            self.soft_taper = False
            if (self.variant != "transfer" or not self.verify_departure
                    or self.swing_window != 6 or self.departing is not None
                    or self.flight_blend or getattr(self, "brake_lead", 0)):
                return
            self.turn_pair = turn_stance(s)
            if self.turn_pair is not None:
                fore, _ = self.turn_pair
                self.departing = [fore, 3-fore]

        def observe_release(self, age, s):
            if self.turn_pair is not None and self.departing is not None and age == self.swing_window:
                self.soft_taper = unfinished_turn(*self.turn_pair, s.loads[0, :2])
            super().observe_release(age, s)

        def ramp_factor(self, elapsed_ticks):
            if not self.soft_taper:
                return super().ramp_factor(elapsed_ticks)
            duration = 24-self.release_offset
            x = np.clip((elapsed_ticks-self.release_offset)/duration, 0., 1.)
            return stance_taper(x, max(1., self.power*duration/24.))

    return TurnTransfer
