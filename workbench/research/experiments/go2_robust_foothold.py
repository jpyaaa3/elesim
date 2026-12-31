"""Experimental W catch. Reserve a reachable XY footprint before lowering."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_home_phase import LOWER, SIDE, TOE, UPPER, feet_of, joints_of
    from .go2_robust_vertical import PressureRelief, VerticalRegression
else:
    from go2_home_phase import LOWER, SIDE, TOE, UPPER, feet_of, joints_of
    from go2_robust_vertical import PressureRelief, VerticalRegression


FIELDS = ('age', 'rear', 'first_contact', 'anchor_x', 'anchor_y', 'path_x', 'path_y',
          'feed_x', 'feed_y', 'requested_z', 'hip_x', 'hip_y', 'hip_z', 'radius',
          'ik_x', 'ik_y', 'ik_z', 'blend')


def hip_radius(calf_limit):
    """Hip origin to padded foot center, at the straightest permitted knee."""
    length2 = UPPER**2+LOWER**2+2*UPPER*LOWER*np.cos(calf_limit+TOE)
    return np.sqrt(length2+.0955**2)-1.e-6


def project(hip, point, radius, landed):
    """Move XY only in flight. At contact keep XY and give up vertical reach."""
    diff = point-hip
    if not landed:
        # Keep room for the lateral hip offset when the torso rises.
        depth = np.sqrt(radius**2-.0955**2)
        diff[2] = max(diff[2], -depth)
        span = np.sqrt(max(0., radius**2-diff[2]**2))
        diff[:2] *= min(1., span/max(1.e-9, np.linalg.norm(diff[:2])))
    room2 = radius**2-diff[:2]@diff[:2]
    if room2 <= 0:
        raise ValueError('rear footprint unreachable at any height')
    diff[2] = max(diff[2], -np.sqrt(room2))
    return hip+diff


def horizontal(t, start, velocity, anchor):
    """Same 210 ms as the vertical path. Arrive at zero world velocity."""
    u = np.clip(t/.21, 0., 1.)
    value = start+u*u*(3.-2.*u)*(anchor-start)+.21*u*(1.-u)**2*velocity
    rate = 6*u*(1.-u)*(anchor-start)/.21+(1.-u)*(1.-3.*u)*velocity
    return value, rate


class Foothold:
    def __init__(self):
        self.ticks = []
        self.commands = []
        self.landed = False

    def _start(self, body, rot, hip, feet, prior, control):
        i = control.rear
        self.radius = hip_radius(control.bounds[1, i+8])
        self.start = feet[i, :2].copy()
        self.velocity = (prior[:2]-self.start)/control.lag+body[7:9]
        # Integrate the observed forward speed over the first placement,
        # allowing for deceleration. Do not use any archived support timing.
        axis = rot[:2, 0]/np.linalg.norm(rot[:2, 0])
        lateral = np.array([-axis[1], axis[0]])
        self.anchor = (hip[:2]+.185*(axis@body[7:9])*axis
                       +(.0955*SIDE[i]+.08*(lateral@body[7:9]))*lateral)
        self.last_rot = rot.copy()

    def command(self, age, q, feet, load, body, control, native):
        i = control.rear
        rot = Rotation.from_quat(body[[4, 5, 6, 3]]).as_matrix()
        hip = body[:3]+rot@[-.1934, .0465*SIDE[i], 0.]
        base = control.axes[-1][1]
        prior = body[:3]+rot@feet_of(base)[i]
        if not self.ticks:
            self._start(body, rot, hip, feet, prior, control)
        elapsed = age-control.start
        original = native.copy()
        release = control.ticks[-1][10]
        if not self.landed and load[i] > 1.:
            self.landed = True
            self.anchor = feet[i, :2].copy()
        if self.landed:
            path, speed = self.anchor, np.zeros(2)
        else:
            path, speed = horizontal(elapsed, self.start, self.velocity, self.anchor)
        # The PD setpoint moves in the torso frame, even with a stationary
        # footprint. Use only this pose and the immediately preceding pose.
        frame = body[7:9]+((rot-self.last_rot)@feet_of(q)[i])[:2]/.01
        self.last_rot = rot.copy()
        feed = control.lag*(speed-frame)
        request = np.r_[path+feed, control.ticks[-1][6]]
        target = prior
        if self.ticks and release < 1.:
            target = project(hip, request, self.radius, self.landed)
            local = feet_of(q)
            local[i] = rot.T@(target-body[:3])
            adjusted = joints_of(local)
            if adjusted is None:
                raise ValueError('invalid 3D touchdown geometry')
            lo, hi = control.bounds[:, i::4]
            candidate = adjusted[i::4]
            if np.any(candidate < lo) or np.any(candidate > hi):
                raise ValueError('3D touchdown exceeds joint envelope')
            original[i::4] = np.clip((1.-release)*candidate+release*base[i::4], lo, hi)
        self.commands.append(original)
        self.ticks.append([age, i, self.landed, *self.anchor, *path, *feed, request[2],
                           *hip, self.radius, *target, release])
        return original

    def export(self):
        return dict(r_foothold_fields=np.asarray(FIELDS),
                    r_foothold_tick=np.asarray(self.ticks).reshape(-1, len(FIELDS)),
                    r_foothold_goal=np.asarray(self.commands).reshape(-1, 12))


class FootTrajectory:
    def __init__(self, floor):
        self.start = floor.start
        self.floor = floor
        self.control = Foothold()

    def goals(self, *args):
        goal, active, hold = self.floor.goals(*args)
        age, q, _, _, feet, load, body = args[:7]
        chosen = self.control.command(float(age[0]), q[0], feet[0], load[0],
                                      body[0], self.floor.control, goal[0])
        return chosen[None], active, hold


def configure_guard(control, role):
    control.recheck_support = True
    if role in ('rear', 'damp'):
        control.relief = PressureRelief(front=role == 'damp')


class FootholdRegression(VerticalRegression):
    """The reference arm stays identical to RFixed including its 40 mm aid."""

    def __init__(self, case, gait):
        c = dict(case)
        role = c.pop('r_robust_foothold')
        if role not in ('zero', 'reach', 'guard', 'rear', 'damp') or 'r_robust_vertical' in c:
            raise ValueError('unknown or combined W treatment')
        self.role = role
        c['r_robust_vertical'] = 'zero' if role == 'zero' else 'floor'
        super().__init__(c, gait)
        self.catch = None

    def step(self, k, s):
        super().step(k, s)
        if self.vertical is not None and self.catch is None:
            if self.role in ('guard', 'rear', 'damp'):
                configure_guard(self.vertical.control, self.role)
            self.catch = FootTrajectory(self.vertical)
            self.gait.policy.stand = self.catch

    def export(self):
        out = super().export()
        if self.catch is not None:
            out.update(self.catch.control.export())
        return out
