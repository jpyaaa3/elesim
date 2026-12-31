"""Sensor-only local height and straight-line feedback for walking experiments.

The controller accepts measured sample packets and commands. No access to a
terrain model, test schedule, trial identity, actor gains or hidden plant state.
"""
from dataclasses import replace
import math

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_control import yaw_basis
else:
    from go2_robust_control import yaw_basis


def _shift(sample, dz):
    if not dz:
        return sample
    pos, feet = sample.pos.copy(), sample.feet.copy()
    pos[..., 2] -= dz
    feet[..., 2] -= dz
    return replace(sample, pos=pos, feet=feet)


class ContactDatum:
    """A local vertical reference using only the delivered support observations."""

    def __init__(self, ref):
        self.standing = (ref['body'][2] + Rotation.from_euler('xyz', ref['rpy'])
                         .apply(ref['feet'])[:, 2])
        self.datum = 0.

    def observation(self, sample):
        loaded = sample.loads[0] > 5.
        if loaded.any():
            # Keep the original flat datum within the existing 1 cm Stand
            # tolerance. During flight hold the previous measured datum.
            level = float(np.median(sample.feet[0, loaded, 2] - self.standing[loaded]))
            self.datum = 0. if abs(level) <= .01 else level
        return _shift(sample, self.datum)


COLUMNS = ('k', 'vx', 'vy', 'active', 'yaw_rad', 'cross_m', 'rate_rad_s',
           'cross_velocity_m_s', 'target_rad', 'integral_nm', 'moment_nm',
           'shear_n', 'supports', 'peak_rad')


def _limit(x, value):
    return min(value, max(-value, x))


class AxisHeading:
    """Hold the facing at the start of a single-axis walk and reject drift.

    Call on each 50 Hz actor step (even 100 Hz physical tick). Returned values
    are a joint-major basis *before* the existing shared magnitude/slew clamp.
    The two measured support terms are available separately as steer/translate.
    """
    def __init__(self):
        self.previous_tick = -2
        self.trace = []
        self._reset()

    def _reset(self):
        self.direction = None
        self.heading = self.cross = self.rate = self.drift = self.integral = 0.
        self.steer = np.zeros(12)
        self.translate = np.zeros(12)

    def step(self, k, sample, command, phase='walk'):
        # Imported here because Actor can own an AxisHeading instance.
        if __package__:
            from .go2_robust_actor import shear
        else:
            from go2_robust_actor import shear
        u = np.asarray(command, dtype=float)
        if k % 2 or k <= self.previous_tick or u.shape != (3,) or not np.isfinite(u).all():
            raise ValueError('Invalid 50 Hz heading command')
        x, y, turn = map(float, u)
        active = phase == 'walk' and turn == 0. and (bool(x) != bool(y))
        changed = k != self.previous_tick+2
        self.previous_tick = k
        if not active:
            self._reset()
            self.trace.append((k, x, y, *([0.]*(len(COLUMNS)-3))))
            return self.steer.copy()

        yaw = float(sample.rpy[0, 2])
        speed = abs(x)+abs(y)
        direction = (x/speed, y/speed)
        if changed or self.direction != direction:
            self._reset()
            self.direction = direction
            self.start = yaw
            c, s = math.cos(yaw), math.sin(yaw)
            # Left normal in the reference established by the first packet.
            self.normal = np.array([-s*direction[0]-c*direction[1],
                                     c*direction[0]-s*direction[1]])
            self.prior_velocity = None

        angle = yaw-self.start
        angle = math.atan2(math.sin(angle), math.cos(angle))
        velocity = float(sample.world_velocity[0, :2] @ self.normal)
        rate = float(sample.omega[0, 2])
        if not all(map(math.isfinite, (angle, velocity, rate))):
            raise ValueError('Invalid motion sample')
        if self.prior_velocity is not None:
            # Trapezoidal dead reckoning on delivered velocities. This can
            # also be replayed without privileged world coordinates.
            self.cross += .01*(velocity+self.prior_velocity)
        self.prior_velocity = velocity
        self.heading += .36*(angle-self.heading)
        self.rate += .15*(rate-self.rate)
        self.drift += .15*(velocity-self.drift)

        # At most two degrees of heading lead. Positive cross-track error
        # denotes drift to the left even when walking backward or sideways.
        target = -_limit((self.cross+.27*self.drift)/max(.60, 1.5*speed), .035)
        error = self.heading-target
        supports = int(np.count_nonzero(sample.loads[0] > 5.))
        self.steer = np.zeros(12)
        self.translate = np.zeros(12)
        moment = force = 0.
        if supports >= 2:
            # JG03/04 +/-0.45 Nm probes reduced measured body yaw rate by
            # ~0.06 rad/s per Nm applied to the ground. Correct the slow
            # bias with an anti-windup integral and damp the measured rate.
            proportional = (3.6*error+.24*self.rate)/.06
            if abs(proportional+self.integral) < 1. or error*(proportional+self.integral) <= 0.:
                self.integral = _limit(self.integral+.02*(3.6/.06)*error, .85)
            moment = _limit(proportional+self.integral, 1.)
            self.steer = moment*yaw_basis(sample)
            # Correct residual sideways motion with a small reaction force
            # on the same supports, oriented in the delivered body frame.
            force = _limit(32.*self.cross+12.*self.drift, 1.25)
            if force:
                n = self.normal
                c, s = math.cos(yaw), math.sin(yaw)
                body_normal = np.array([c*n[0]+s*n[1], -s*n[0]+c*n[1]])
                self.translate = shear(sample, force*body_normal)
        out = self.steer+self.translate
        peak = float(abs(out).max())
        if peak > .035:
            # Preserve the ratio of the two components. The actuator's
            # independent final limit still applies to the combined policy.
            scale = .035/peak
            self.steer *= scale
            self.translate *= scale
            out *= scale
        self.trace.append((k, x, y, 1., angle, self.cross, self.rate, self.drift,
                           target, self.integral, moment, force, supports, float(abs(out).max())))
        return out

    def export(self):
        return dict(axis_trace=np.asarray(self.trace, dtype=float).reshape(-1, len(COLUMNS)),
                    axis_columns=np.asarray(COLUMNS))
