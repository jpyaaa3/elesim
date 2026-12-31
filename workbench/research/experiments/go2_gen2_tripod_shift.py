"""Offline measured stance adjustment for the last forefoot of a loaded stop."""
from itertools import combinations

import numpy as np


def footprint_center(error):
    """Minimize the largest horizontal toe error under one common translation.

    For four feet the smallest enclosing disk has either a diameter between
    two toes or a circumcircle through three. Evaluate both sets exactly.
    The return value is the center to subtract from the measured offsets.
    """
    error = np.asarray(error, dtype=float)
    if error.shape != (4, 2) or not np.isfinite(error).all():
        raise ValueError("expected four finite XY errors")
    choices = [(a+b)/2 for a, b in combinations(error, 2)]
    for a, b, c in combinations(error, 3):
        u, v = b-a, c-a
        det = u[0]*v[1]-v[0]*u[1]
        if abs(det) <= 1.e-12*max(u@u, v@v):
            continue
        rhs = ((u@u)*v-(v@v)*u)/(2*det)
        choices.append(a + np.array([rhs[1], -rhs[0]]))
    candidates = np.asarray(choices)
    offset = error[None]-candidates[:, None]
    largest = np.sum(offset**2, axis=2).max(axis=1)
    return candidates[largest.argmin()].copy()


class FootprintCenter:
    """Remove a common offset after landing, without changing the footprint shape."""

    def __init__(self):
        self.bias = np.zeros(2)

    def update(self, error, loads):
        """Use body-frame errors and fade out as the four support points settle."""
        if (error.shape != (4, 2) or loads.shape != (4,)
                or not np.isfinite(error).all() or not np.isfinite(loads).all()):
            raise ValueError("invalid measured support")
        request = np.zeros(2)
        if loads.min() > 5.:
            center = .5*(error.min(axis=0)+error.max(axis=0))
            # A positive toe reference moves the trunk in the opposite direction.
            request = -center*min(1., .004/max(np.linalg.norm(center), 1.e-9))
        delta = request-self.bias
        self.bias += delta*min(.125, .00025/max(1.e-9, np.linalg.norm(delta)))
        return self.bias.copy()


def remaining_span_shift(feet, targets, yaw, fore):
    """Share compression of a planted diagonal between the next two placements."""
    if fore not in (0, 1):
        raise ValueError("expected a planted forefoot")
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    error = (feet[:, :2]-targets[:, :2]) @ axis
    short = error[3-fore]-error[fore]
    # Ignore two toes each within 10 mm. Correct only the unplaced pair.
    return -min(.015, .5*max(0., short-.020))*axis


def arc_clearance(travel, pitch, fraction):
    """Offset part of the height lost during a nose-down forward swing."""
    if not 0. < fraction < 1. or travel <= 0. or pitch <= 0.:
        return 0.
    # Keep zero slope at lift and touch. A stance foot never gets this offset.
    return min(.012, .5*travel*np.sin(pitch))*np.sin(np.pi*fraction)**2


def forefoot_lead(travel, fraction):
    """Advance a long unloaded forefoot swing without moving either endpoint.

    The nominal horizontal blend runs from 15 to 83 percent of the swing.
    Advance its middle by up to four percent of a swing, preserving height.
    """
    span = np.linalg.norm(travel)
    if span <= .150 or fraction <= .15 or fraction >= .83:
        return np.zeros(2)
    u = (fraction-.15)/.68
    ahead = u + min(.04/.68, .008/span, (span-.150)/span)*4*u*(1-u)
    delta = ahead**2*(3.-2.*ahead) - u**2*(3.-2.*u)
    return travel*delta


def tripod_shift(feet, position, velocity, yaw, leg, swing_ticks):
    """Move toward the interior normal of the limiting edge in world XY.

    Use the same midpoint estimate as RepairFinish._support. The offset is
    a stance request only. It never makes a measured lift decision.
    """
    if leg not in (0, 1) or swing_ticks <= 0:
        raise ValueError("expected a final forefoot swing")
    support = feet[np.arange(4) != leg]
    points = support[:, :2]
    edges = np.roll(points, -1, axis=0) - points
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    lengths = np.linalg.norm(normals, axis=1)
    area = normals[0] @ (points[2]-points[0])
    height = position[2]-support[:, 2].mean()
    if lengths.min() < .001 or abs(area) < 1.e-5 or height <= 0.:
        return np.zeros(2)
    normals = normals * (np.sign(area)/lengths[:, None])
    center = position[:2] + .010*np.array([np.cos(yaw), np.sin(yaw)])
    future = center + .005*swing_ticks*velocity[:2]
    margins = np.sum(normals*(future-points), axis=1) + .25*height
    if not np.isfinite(margins).all():
        raise ValueError("nonfinite tripod observation")
    edge = int(np.argmin(margins))
    if margins[edge] >= 0.:
        return np.zeros(2)
    # Aim 8 mm inside the dynamic boundary. Reject movement that would
    # worsen another edge beyond the current minimum.
    request = min(.030, .008-margins[edge])*normals[edge]
    if np.min(margins+normals@request) <= margins[edge]:
        return np.zeros(2)
    return request


class FinalTransfer:
    """Ramp the body reference over 240 ms, then reverse after measured landing."""

    def __init__(self, age, offset):
        self.begin = age
        self.offset = offset
        self.return_age = None

    def displacement(self, tick):
        elapsed = tick-self.begin
        if self.return_age is not None:
            elapsed = min(elapsed, 24, self.return_age-self.begin) - max(0, tick-self.return_age)
        u = min(1., max(0., elapsed/24.))
        return u*u*(3.-2.*u)*self.offset


class DiagonalPlacement:
    """Offline mixin for RepairFinish. The base class owns all lift decisions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.final_shift = None
        self.span_chosen = False

    def _transfer(self, sample):
        super()._transfer(sample)
        # The first pair must have completed the base servo's load check.
        # During the initial transfer there is no active leg or step counter.
        leg = self.leg
        if (self.guarded and leg in (2, 3) and self.step == 0
                and self.done == [leg ^ 1, leg-2] and not self.span_chosen):
            self.span_chosen = True
            fore = leg-2
            delta = remaining_span_shift(sample.feet[0], self.targets, self.attitude[2], fore)
            self.targets[[leg, fore ^ 1], :2] += delta

        if self.final_shift is None:
            waiting = len(self.done) == 3 and leg is None and self.phase == 'transfer'
            delayed = (len(self.done) == 2 and leg in (2, 3)
                       and self.step >= self.swing_ticks+3 and sample.loads[0, leg] > 5.)
            if waiting or delayed:
                missing = [i for i in range(4) if i not in self.done and i != leg]
                if len(missing) == 1 and missing[0] < 2:
                    offset = tripod_shift(sample.feet[0], sample.pos[0], sample.world_velocity[0],
                                          self.attitude[2], missing[0], self.front_ticks)
                    if offset.any():
                        self.final_shift = FinalTransfer(self.age, offset)
        if len(self.done) == 4 and self.final_shift is not None:
            if self.final_shift.return_age is None:
                self.final_shift.return_age = self.age
            if self.final_shift.displacement(self.age).any():
                self.hold = False
                self.phase = 'settle'

    def _stance(self, tick):
        local = super()._stance(tick)
        if self.final_shift is not None:
            from scipy.spatial.transform import Rotation
            u = min(1., max(0., tick/32.))
            angles = self.attitude + u*u*(3.-2.*u)*(self.level-self.attitude)
            shift = np.r_[self.final_shift.displacement(tick), 0.]
            local -= Rotation.from_euler('xyz', angles).inv().apply(shift)
        return local


def pending_diagonal(leg, forward, previous_velocity, velocity, reach, neutral, pitch):
    """Check for a speed threshold crossing over the next 10 ms sample.

    This can only request another observation. Predicted velocity must never
    serve as evidence of contact or authorize the next lift.
    """
    if leg not in (2, 3) or previous_velocity is None or pitch <= np.deg2rad(4.):
        return False
    speed = forward @ velocity
    predicted = speed + forward @ (velocity - previous_velocity)
    return bool(0. < speed <= .10 < predicted and max(reach) < neutral
                and reach[leg-2]+.02 < reach[3-leg])


class AnticipateTransfer(DiagonalPlacement):
    """Opt-in study of the first rear lift on the measured transfer controller."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_velocity = None
        self._deferred = False

    def _transfer(self, sample):
        super()._transfer(sample)
        if self.done or not self.guarded or self._deferred:
            return
        previous = self._last_velocity
        velocity = sample.world_velocity[0, :2]
        self._last_velocity = velocity.copy()
        if (self.leg not in (2, 3) or self.step != 0
                or getattr(self, "diagonal_wait", 0) >= 4):
            return
        yaw = sample.rpy[0, 2]
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        reach = (sample.feet[0, :2, :2]-sample.pos[0, :2]) @ forward
        if pending_diagonal(self.leg, forward, previous, velocity, reach,
                            self.ref["feet"][:2, 0].mean(), sample.rpy[0, 1]):
            self._deferred = True
            self.diagonal_wait = getattr(self, "diagonal_wait", 0)+1
            self.held_transfers += 1
            self.leg = None
            self.phase = "transfer"
