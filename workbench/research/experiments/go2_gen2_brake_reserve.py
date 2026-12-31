"""Optional offline CTS brake for a forward turn with little hind support.

Use one BrakeReserve(stand["feet"]) per stop. At each physical tick 0..24,
pass the delivered sample and the original ramp command to command() before
the normal 50 Hz CTS dispatch. Preserve the original release clock, last
walking command, pitch feedback and transition into position control.
"""

import numpy as np


DEADLINE = 24
_CTS_TICKS = 2
_DT = .01


def _need(sample, neutral):
    """Fraction of a forward ramp decrement to filter on this sample."""
    rpy, gyro, velocity, position, loads, feet = (
        np.asarray(getattr(sample, key), dtype=float)
        for key in ("rpy", "omega", "world_velocity", "pos", "loads", "feet"))
    if (any(x.shape != (1, 3) for x in (rpy, gyro, velocity, position))
            or loads.shape != (1, 4) or feet.shape != (1, 4, 3)
            or not all(np.isfinite(x).all() for x in (rpy, gyro, velocity, position, loads, feet))):
        raise ValueError("invalid brake observation")

    roll, pitch, yaw = rpy[0]
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    speed = velocity[0, :2] @ forward
    # Match the level controller's preview, moment limit and minimum bearing
    # force. The correction below modifies the command, never the foot forces.
    rate = np.cos(roll)*gyro[0, 1] - np.sin(roll)*gyro[0, 2]
    request = min(3., 40.*(pitch + .06*rate - np.deg2rad(4.)))
    available = np.maximum(loads[0]-5., 0.).reshape(2, 2)
    front, rear = available.sum(axis=1)
    if speed <= 0. or request <= 0. or front <= 0.:
        return 0.
    reach = (feet[0, :, :2] - position[0, :2]) @ forward
    lead = available[0] @ reach[:2] / front
    travel = speed*_DT*_CTS_TICKS
    if lead <= 0. or lead + travel >= neutral:
        return 0.
    # Sagittal component of the available pitch couple. The level controller
    # cannot transfer any more load once neither rear foot is bearing.
    capacity = 0.
    if rear:
        trail = available[1] @ reach[2:] / rear
        capacity = .15 * min(front, rear) * max(0., lead-trail)
    missing = max(0., 1. - capacity/request)
    return float(missing * min(1., (neutral-lead-travel)/travel))


class BrakeReserve:
    """Causal forward-only filter. No command, phase or sample history is shared."""

    def __init__(self, stand_feet):
        feet = np.asarray(stand_feet, dtype=float)
        if feet.shape != (4, 3) or not np.isfinite(feet).all() or min(feet[:2, 0]) <= 0.:
            raise ValueError("invalid Stand reference")
        self.neutral = float(feet[:2, 0].mean())
        self._age = -1
        self._turn = False
        self._previous = 0.
        self.extra = 0.

    def command(self, age, sample, nominal):
        """Return a fresh command. The caller owns the stop and the CTS cadence."""
        if type(age) is not int or age != self._age+1 or age > DEADLINE:
            raise ValueError("missing or repeated brake tick")
        command = np.asarray(nominal)
        if (command.shape != (3,) or command.dtype.kind != "f" or not np.isfinite(command).all()
                or (age == DEADLINE and command.any())):
            raise ValueError("invalid CTS brake command or deadline")
        vx, vy, yaw = command
        if age == 0:
            self._turn = bool(vx > 0. and vy == 0. and yaw != 0.)
        extra = 0.
        if self._turn and age:
            if vx < 0. or vx > self._previous or vy != 0.:
                raise ValueError("expected a nonincreasing forward turn ramp")
            # Only the first half may defer part of a decrement. A one-CTS-
            # period low pass then pays it back. For nonincreasing input,
            # 0 <= extra[k] <= extra[k-1] + vx[k-1]-vx[k], so the output
            # never accelerates. Both possible final dispatches stay original.
            if age < DEADLINE-_CTS_TICKS:
                fraction = _need(sample, self.neutral) if age <= DEADLINE//2 else 0.
                deferred = fraction * (self._previous - vx)
                extra = _CTS_TICKS/(_CTS_TICKS+1.) * (self.extra + deferred)
        self._age, self._previous, self.extra = age, float(vx), float(extra)
        result = command.copy()
        result[0] += extra
        return result
