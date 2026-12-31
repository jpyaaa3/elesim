"""Research-only replacement of the first W rear touchdown, before the Home PD.

The original trajectory still selects the footprint and controls the torso.
Only a measured, unloaded incoming diagonal can start a floor transfer.
"""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_home_phase import feet_of, joints_of
    from .go2_repair_home import JOINT, RepairRegression
else:
    from go2_home_phase import feet_of, joints_of
    from go2_repair_home import JOINT, RepairRegression


ROLES = ('zero', 'floor')
FIELDS = ('age', 'front', 'rear', 'floor', 'z_ref', 'vz_ref', 'z_request',
          'loaded_ticks', 'approved', 'outgoing_blend', 'rear_blend', 'hold')
LEGS = ('load', 'measured_z', 'base_z', 'requested_z', 'reachable_z', 'reach_fraction')
AXES = ('nominal', 'nominal_limited', 'goal')


def _ease(t):
    t = min(1., max(0., t))
    return t*t*(3.-2.*t)


def touchdown(elapsed, height, rising, floor, lag):
    """Continue the existing flight with one apex and a slow downward arrival.

    210 ms spans the first two 105 ms placements. Match the incoming *motor*
    target via the derivative term so the position-owner switch is continuous.
    """
    duration = .21
    u = min(1., max(0., elapsed/duration))
    closing = -.09
    dz = floor-height
    a = 3*dz-duration*(2*rising+closing)
    b = duration*(rising+closing)-2*dz
    z = height+u*(duration*rising+u*(a+u*b))
    vz = rising+u*(2*a+3*u*b)/duration
    return z, vz, max(floor-.009, z+lag*vz)


def _reachable(q, base, axis, bound, i, distance):
    """Move along a world vertical only. Reduce travel at the IK boundary."""
    target = base.copy()
    possible = 0.
    result = q[i::4].copy()
    upper = 1.
    for step in range(10):
        fraction = 1. if not step else .5*(possible+upper)
        target[i] = base[i]+axis*(distance*fraction)
        trial = joints_of(target)
        if (trial is not None and np.all(trial[i::4] >= bound[0, i::4])
                and np.all(trial[i::4] <= bound[1, i::4])):
            result = trial[i::4]
            possible = fraction
            if not step:
                break
        else:
            upper = fraction
    return result, possible


class PressureRelief:
    """Remove part of excess downward demand without commanding lift."""

    def __init__(self, front):
        self.front = front
        self.last = None
        self.history = []

    def adjust(self, rotation, position, load, previous, desired, transfer):
        pitch = np.arcsin(np.clip(-rotation[2, 0], -1., 1.))
        pose = np.array([pitch, position[2]])
        dp, vz = np.zeros(2) if self.last is None else (pose-self.last)/.01
        self.last = pose
        pressure = np.zeros(4)
        if transfer.ready is None:
            # Shift the rear reaction first while the torso pitches forward.
            # Front relief only opposes rebound with substantial support.
            i = transfer.outgoing[1]
            support = np.minimum(load, previous)
            pressure[i] = .30*_ease(dp/.8)*_ease((support[i]-55.)/40.)
            if self.front:
                for j in (0, 1):
                    pressure[j] = .25*_ease((vz+.05)/.15)*_ease((support[j]-110.)/70.)
        lift = np.minimum(.008, pressure*np.maximum(0., transfer.floor-desired))
        self.history.append(np.r_[dp, vz, pressure, lift])
        return desired+lift


class FloorTransfer:
    """One sensor sample per 10 ms servo tick, in joint-major order."""

    def __init__(self, start, bounds, ref):
        self.start = start
        self.bounds = np.asarray(bounds)[:, JOINT]
        self.kp, self.kd = ref['kp'], ref['kd']
        self.ready = None
        self.recheck_support = False
        self.return_ticks = 0
        self.relief = None
        self.count = 0
        self.ticks, self.legs, self.axes = [], [], []

    def _begin(self, load, previous, feet, base_z):
        loaded = (load >= 10.) & (previous >= 10.)
        receiving = (load <= 1.) & (previous <= 1.)
        pairs = [(i, 3-i) for i in (0, 1) if receiving[i] and receiving[3-i]
                 and loaded[1-i] and loaded[2+i]]
        if len(pairs) != 1:
            raise ValueError('uncertified W transfer entry')
        self.front, self.rear = pairs[0]
        self.outgoing = [1-self.front, 2+self.front]
        self.floor = float(feet[self.outgoing, 2].mean())
        self.height = float(feet[self.rear, 2])
        if self.height <= self.floor:
            raise ValueError('unobserved rear clearance')
        self.lag = float(self.kd[self.rear]/self.kp[self.rear])
        self.rising = max(0., (base_z[self.rear]-self.height)/self.lag)

    def adjust(self, age, q, dq, feet, load, previous, position, rotation, nominal, hold):
        elapsed = age-self.start
        if abs(elapsed-.01*len(self.ticks)) > 1.e-7 or not np.isfinite(elapsed):
            raise ValueError('missing or repeated W placement observation')
        if not np.isfinite([load, previous]).all():
            raise ValueError('invalid W foot load')
        # Use the target that would survive the existing speed-dependent limits.
        lower = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
        upper = np.clip(23.5*(1.-dq/30.), 0., 23.5)
        effort = np.clip(self.kp*(nominal-q)-self.kd*dq, lower, upper)
        bounded = q+(effort+self.kd*dq)/self.kp
        base = feet_of(bounded)
        z = position[2]+base @ rotation[2]
        if not self.ticks:
            self._begin(load, previous, feet, z)
        pair = [self.front, self.rear]
        self.count = self.count+1 if np.all(load[pair] >= 10.) else 0
        # The outgoing front leg is scheduled at 2 * 105 ms. A transient
        # earlier overlap cannot authorize this later transfer.
        if self.ready is None and elapsed >= .21-1.e-9 and self.count >= 2:
            self.ready = age
        approved = self.ready is not None
        # No deadline can stand in for the two simultaneous load observations.
        outgoing = _ease((age-self.ready+.01)/.05) if approved else 0.
        release = _ease((age-max(self.ready, self.start+.42))/.12) if approved else 0.
        if self.recheck_support:
            # A prior incoming touchdown cannot certify support for the rear
            # leg's later return. Pause the blend on any loss of replacement load.
            if (approved and elapsed > .42+1.e-9 and self.return_ticks < 12
                    and np.all(load[self.outgoing] >= 10.)
                    and np.all(previous[self.outgoing] >= 10.)):
                self.return_ticks += 1
            release = _ease(self.return_ticks/12.)
        z_ref, vz_ref, request = touchdown(elapsed, self.height, self.rising, self.floor, self.lag)
        desired = z.copy()
        desired[self.rear] += (1.-release)*(request-z[self.rear])
        # Veto upward movement of the old pair while waiting. Retain existing
        # downward servo demands and the original world XY for all four feet.
        for i in self.outgoing:
            desired[i] -= (1.-outgoing)*max(0., z[i]-self.floor)
        if elapsed >= .21-1.e-9:
            desired[self.front] -= (1.-outgoing)*max(0., z[self.front]-self.floor)
        if self.relief is not None:
            desired = self.relief.adjust(rotation, position, load, previous, desired, self)
        if not self.ticks:
            # Leave the force-to-position seam exactly as selected by BrakeLead.
            desired = z.copy()
        goal = nominal.copy()
        reach = np.ones(4)
        for i in np.flatnonzero(abs(desired-z) > 1.e-10):
            goal[i::4], reach[i] = _reachable(bounded, base, rotation[2], self.bounds,
                                             i, desired[i]-z[i])
        done = bool(hold and release == 1.)
        actual_z = position[2]+feet_of(goal) @ rotation[2]
        changed = (goal != nominal).reshape(3, 4).any(0)
        self.ticks.append([age, *pair, self.floor, z_ref, vz_ref, request, self.count,
                           approved, outgoing, release, done])
        self.legs.append(np.column_stack((load, feet[:, 2], z, desired,
                                          np.where(changed, actual_z, z), reach)))
        self.axes.append(np.stack((nominal, bounded, goal)))
        return goal, done

    def export(self):
        extra = {} if self.relief is None else dict(r_pressure=np.asarray(self.relief.history))
        return dict(**extra, r_vertical_fields=np.asarray(FIELDS), r_vertical_legs=np.asarray(LEGS),
                    r_vertical_axes=np.asarray(AXES), r_vertical_tick=np.asarray(self.ticks),
                    r_vertical_leg=np.asarray(self.legs), r_vertical_axis=np.asarray(self.axes))


class FloorTrajectory:
    """Leave the frozen owner's torque limiter and sole position write in place."""

    def __init__(self, native, bounds):
        self.native = native
        self.start = native.start
        self.control = FloorTransfer(self.start, bounds, native.ref)

    def goals(self, age, q, dq, demand, feet, load, body, heading, previous_load):
        goal, active, hold = self.native.goals(age, q, dq, demand, feet, load, body,
                                               heading, previous_load)
        rotation = Rotation.from_quat(body[0, [4, 5, 6, 3]]).as_matrix()
        target, ready = self.control.adjust(float(age[0]), q[0], dq[0], feet[0], load[0],
                                            previous_load[0], body[0, :3], rotation,
                                            goal[0], hold[0])
        return target[None], active, np.array([ready])


def validate(case):
    role = case.get('r_robust_vertical')
    if (role not in ROLES or case['key'] != 'W' or case['r_mode'] != 'forward'
            or case['path'] != 'RFixed' or case['r_receive_mm'] != 40.
            or not case['repair_home'] or not case['r_home']
            or any(k.startswith('r_robust_') and k != 'r_robust_vertical' for k in case)
            or any(case.get(k) for k in ('r_precision', 'r_phase', 'r_airtime', 'r_landing',
                                         'r_last_contact', 'r_shear', 'domain', 'delay'))):
        raise ValueError('expected a standalone W floor-transfer trial')
    return role


class VerticalRegression(RepairRegression):
    def __init__(self, case, gait):
        self.enabled = validate(case) == 'floor'
        # Only the treatment replaces RearReceipt. Never add both descents.
        super().__init__(dict(case, r_receive_mm=None) if self.enabled else case, gait)
        self.vertical = None

    def step(self, k, s):
        super().step(k, s)
        if self.enabled and self.vertical is None:
            policy = self.gait.policy
            if policy.stand is not None:
                self.vertical = FloorTrajectory(policy.stand, policy.bounds)
                policy.stand = self.vertical

    def export(self):
        out = super().export()
        if self.vertical is not None:
            out.update(self.vertical.control.export())
        return out
