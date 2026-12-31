"""Contact-driven lateral step extension for one offline Go2 CTS lane.

Call once after each 50 Hz CTS update. Add the returned joint-major vector
to the PD target only. The raw CTS action and its history remain untouched.
"""
import numpy as np

from elesim_sim.robot.go2.home_gait.equations import leg_angles
from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets


class StrideRepair:
    """Place the swinging foot farther out and advance the trunk over it.

    A new instance (or reset) is required at episode start. Feet are in
    FL, FR, RL, RR order. Numeric mm selects the same offset for all lateral
    turns. Auto selects a reflected pair by the sign of vy * yaw rate.
    """

    limit = .04
    slew = .01

    def __init__(self, mm='auto'):
        if mm != 'auto' and not 0. <= float(mm) <= 6.:
            raise ValueError('Lateral offset must be between 0 and 6 mm or auto')
        self.mm = mm if mm == 'auto' else float(mm)
        self.reset()

    def reset(self):
        self._last_xy = None
        self._side = None
        self._off = np.zeros(4, dtype=int)
        self._span = np.zeros(4)
        self._previous = np.zeros((4, 3))
        self._travel = np.zeros(4)
        # D0 moved about 12 cm during one loaded stance. Update this estimate
        # per foot from completed supports, never from an imposed gait clock.
        self._distance = np.full(4, .12)
        self._anchor = np.zeros((4, 3))
        self.swing = np.zeros(4, dtype=bool)
        self.offset = np.zeros(4)

    def _request(self, vx, vy, wz):
        if vx or not vy:
            return 0.
        mm = self.mm
        if mm == 'auto':
            mm = 4. if not wz else (6. if vy*wz > 0 else 0.)
        return mm*.001*np.clip(vy/.35, -1., 1.)

    def _contacts(self, sample, command):
        feet = sample.feet[0]
        loads = sample.loads[0]
        xy = sample.pos[0, :2]
        yaw = sample.rpy[0, 2]
        side = np.array([-np.sin(yaw), np.cos(yaw)])
        if self._last_xy is None:
            self._anchor[:] = feet
        else:
            # The displacement of a foot relative to the trunk also includes
            # yaw. Integrating the trunk projection excludes that component.
            mid = self._side + side
            dy = (xy-self._last_xy) @ mid / max(np.linalg.norm(mid), 1.e-9)
            self._travel[~self.swing] += dy
        self._last_xy = xy.copy()
        self._side = side

        unloaded = loads <= 5.
        self._off = np.where(unloaded, self._off+1, 0)
        # One low-force sample without a rise in foot height can be chatter.
        rising = (feet[:, 2]-self._anchor[:, 2]) > .002
        lift = ~self.swing & unloaded & (rising | (self._off >= 2))
        land = self.swing & ~unloaded
        completed = lift & (self._travel*np.sign(self._span) >= .06)
        distance = np.minimum(abs(self._travel[completed]), .20)
        self._distance[completed] = .5*(self._distance[completed]+distance)
        self._travel[land] = 0.
        self._anchor[land] = feet[land]
        self.swing = (self.swing | lift) & ~land

        # Only an airborne foot adopts a new turn-dependent amplitude. Stop
        # and reversal release old targets immediately through the slew limit.
        self._span[lift] = self._request(*command)
        self._span[(command[0] != 0.) | (self._span*command[1] <= 0.)] = 0.
        progress = np.clip(self._travel*np.sign(self._span)/self._distance, 0., 1.)
        drift = (self._anchor[:, :2]-feet[:, :2]) @ side
        # Reference the measured touchdown in world XY while progressing
        # over the supporting foot. Ignore vertical deflection and roll.
        stance = self._span*(1.-2.*progress) + drift
        bound = abs(self._span)
        self.offset[:] = np.where(self.swing, self._span, np.clip(stance, -bound, bound))

    def step(self, sample, cts, command):
        """Return the 12-axis residual in radians for this 20 ms interval."""
        q = np.asarray(cts, dtype=float).reshape(3, 4).T
        u = np.asarray(command, dtype=float).reshape(3)
        if not np.isfinite(q).all() or not np.isfinite(u).all():
            raise ValueError('Nonfinite stride target or request')
        if self.mm == 0.:
            return np.zeros(12)
        self._contacts(sample, u)
        delta = np.zeros_like(self._previous)
        if np.any(self.offset):
            local = foot_offsets(q)
            local[:, 1] += self.offset
            delta = leg_angles(local) - q
            delta[self.offset == 0.] = 0.
            # Scale each leg as a whole to preserve the IK direction.
            delta *= self.limit/np.maximum(self.limit, abs(delta).max(axis=1, keepdims=True))
        change = delta - self._previous
        change *= self.slew/np.maximum(self.slew, abs(change).max(axis=1, keepdims=True))
        self._previous += change
        return self._previous.T.flatten()
