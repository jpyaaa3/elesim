"""Opt-in public replay diagnostic. No training, promotion or runtime use.

In an isolated simulation worker only, wrap the deterministic Gen2 actor
class with diagnostic_actor(Actor) before constructing it. Use the same class
for replay. Ordinary actors and their public records remain unchanged.
"""
from collections import deque
import math
from numbers import Real

import numpy as np


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


class YawWindow:
    """Integrate delivered heading at 100 Hz and evaluate steering at 50 Hz.

    The full 240 ms allowance applies even at startup. The 15% scale is a
    diagnostic design choice, independent of the measured tracking gates.
    """

    def __init__(self):
        self._errors = deque(maxlen=24)
        self._previous = None
        self._next = 0

    @property
    def error(self):
        """Commanded minus measured heading change, in radians."""
        return math.fsum(self._errors)

    def observe(self, tick, command, yaw, steer_gain=0.):
        """Observe one tick. A supplied gain is checked only against this observation."""
        u = np.asarray(command)
        if (type(tick) is not int or tick != self._next or u.shape != (3,)
                or u.dtype.kind not in "iuf" or not np.isfinite(u).all()
                or not _finite(yaw) or not _finite(steer_gain) or abs(steer_gain) > 1.):
            raise ValueError("invalid delivered steering sample")
        yaw = float(yaw)
        if self._previous is None or not np.array_equal(u, self._previous[0]):
            self._errors.clear()
        else:
            delta = math.remainder(yaw-self._previous[1], 2.*math.pi)
            self._errors.append(.01*float(u[2])-delta)
        self._previous = (u.copy(), yaw)
        self._next += 1
        return None if tick % 2 else self.suppress(tick, steer_gain)

    def suppress(self, tick, steer_gain):
        """Use the actual gain for this decision, including a reused option."""
        if (type(tick) is not int or tick < 0 or tick != self._next-1 or tick % 2
                or not _finite(steer_gain) or abs(steer_gain) > 1.):
            raise ValueError("invalid steering decision")
        rate = float(self._previous[0][2])
        # yaw_basis applies a moment to the ground. The reaction on the
        # trunk points opposite to gain * sign(requested yaw rate).
        return bool(abs(self.error) > .15*.24*abs(rate)
                    and self.error*steer_gain*rate > 0.)


def diagnostic_actor(base_actor):
    """Return a separate replay class. Never patch the caller's actor class.

    The five steer_window columns are tick, heading error in radians, option
    index (-1 when inactive), proposed gain and admitted gain. Odd ticks log
    observations only. The caller retains its normal 50 Hz residual hold.
    """
    if (not isinstance(base_actor, type) or getattr(base_actor, "whole_command", True)
            or getattr(base_actor, "timed_refresh", True)):
        raise ValueError("expected a Gen2 event actor")

    class DiagnosticActor(base_actor):
        def __init__(self, spec):
            if (not isinstance(spec, dict) or spec.get("mode") != "gen2"
                    or spec.get("sigma", 0.) != 0. or "noise" in spec):
                raise ValueError("deterministic Gen2 diagnostic only")
            super().__init__(spec)

        def reset(self):
            super().reset()
            self._window = YawWindow()
            self._steering = []
            self._decision = None

        def step(self, k, s, u, phase, reference):
            if len(self.sensors) != k+1:
                raise ValueError("missing delivered actor observation")
            self._window.observe(k, u, s.rpy[0, 2])
            self._decision = None
            proposal = super().step(k, s, u, phase, reference)
            decision = self._decision if self._decision is not None else (-1, 0., 0.)
            self._steering.append((k, self._window.error, *decision))
            return proposal

        def choose(self, k, ch, f):
            index, gain = super().choose(k, ch, f)
            if ch != 1:
                return index, gain
            if (self.phase != "walk" or self.released is not None or self._decision is not None
                    or len(self._steering) != k):
                raise ValueError("unexpected steering proposal")
            admitted = 0. if self._window.suppress(k, gain) else gain
            self._decision = (index, gain, admitted)
            return index, admitted

        def export(self):
            return dict(super().export(), steer_window=np.asarray(self._steering, float).reshape(-1, 5))

    return DiagnosticActor
