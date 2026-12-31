"""Guarded touchdown with vertical force allocation on the outgoing diagonal."""
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_foothold import FootholdRegression, LOWER, TOE, UPPER, SIDE
else:
    from go2_robust_foothold import FootholdRegression, LOWER, TOE, UPPER, SIDE


def support_sample(load, feet, pos, heading):
    c, s = np.cos(heading), np.sin(heading)
    return np.r_[load.sum(), load@(feet[:, :2]-pos[:2])@np.array([[c, -s], [s, c]])]


def reference(samples):
    """Two prior cycles estimate weight and mean center of pressure in heading axes."""
    data = np.asarray(samples)
    if data.shape != (96, 3) or not np.isfinite(data).all() or data[:, 0].mean() <= 0:
        raise ValueError('missing load history before W release')
    mean = data.mean(0)
    return np.r_[mean[0], mean[1:]/mean[0]]


def vertical_jacobian(q, up):
    """World height gradient of each foot center, including the toe offset."""
    hip, thigh, calf = q.astype(float).reshape(3, 4)
    beta = thigh+calf+TOE
    sh, ch = np.sin(hip), np.cos(hip)
    depth = UPPER*np.cos(thigh)+LOWER*np.cos(beta)
    side = .0955*SIDE
    lateral = up[1]*sh-up[2]*ch
    return np.array([up[1]*(depth*ch-side*sh)+up[2]*(side*ch+depth*sh),
                     -up[0]*depth-lateral*(UPPER*np.sin(thigh)+LOWER*np.sin(beta)),
                     -LOWER*(up[0]*np.cos(beta)+lateral*np.sin(beta))])


def allocate(total, moment, x, y, limits, roll_sign):
    """At fixed total force the admissible front force lies on an interval."""
    lo, hi = limits
    if x[0]-x[1] < .10:
        return np.zeros(2)
    # Bound roll more tightly in the direction of current roll motion.
    left, right = (-6., 2.) if roll_sign >= 0 else (-2., 6.)
    slope = y[0]-y[1]
    def interval(f):
        a, b = max(lo[0], f-hi[1]), min(hi[0], f-lo[1])
        if abs(slope) > 1.e-8:
            low, high = sorted(((left-f*y[1])/slope, (right-f*y[1])/slope))
            a, b = max(a, low), min(b, high)
        elif not left <= f*y[1] <= right:
            return 1., 0.
        return a, b

    f = total
    a, b = interval(f)
    if a > b:
        # The feasible set is convex and contains the origin.
        f, end = 0., total
        for _ in range(12):
            mid = .5*(f+end)
            a, b = interval(mid)
            if a <= b:
                f = mid
            else:
                end = mid
        a, b = interval(f)
    front = np.clip((-moment-x[1]*f)/(x[0]-x[1]), a, b)
    return np.array([front, f-front])


def capacity(load, gradient, base, bounds, kp, effort, lower, upper, last, older):
    """Allow only changes within the original servo authority. Zero is always safe."""
    limits = np.array([-np.minimum(22., load-10.), np.full(2, 22.)])
    for i in range(2):
        for j in range(3):
            a = -gradient[j, i]
            if abs(a) < 1.e-9:
                continue
            # A disappearing contact may revoke authority immediately.
            low = max(bounds[0, j, i]-base[j, i], -.01, older[j, i]-.01, min(0., last[j, i]-.005))
            high = min(bounds[1, j, i]-base[j, i], .01, older[j, i]+.01, max(0., last[j, i]+.005))
            t0 = max(kp[j, i]*low, lower[j, i]-effort[j, i])
            t1 = min(kp[j, i]*high, upper[j, i]-effort[j, i])
            if t0 > 0. or t1 < 0.:
                limits[:, i] = 0.
                break
            lo, hi = sorted((t0/a, t1/a))
            limits[0, i] = max(limits[0, i], lo)
            limits[1, i] = min(limits[1, i], hi)
    return limits


FIELDS = ('age', 'front', 'rear', 'active', 'total_N', 'pitch_Nm', 'roll_sign',
          'delta_front_N', 'delta_rear_N', 'result_pitch_Nm', 'result_roll_Nm',
          'front_min', 'rear_min', 'front_max', 'rear_max')


class Projection:
    def __init__(self, trajectory, history, role):
        self.trajectory = trajectory
        self.start = trajectory.start
        self.ref = reference(history)
        self.pitch = role == 'pitch'
        self.previous = None
        self.last = np.zeros((3, 2))
        self.older = self.last.copy()
        self.log, self.commands = [], []

    def goals(self, *args):
        target, active, hold = self.trajectory.goals(*args)
        age, q, dq, _, feet, load, body, heading, previous = args
        floor = self.trajectory.floor.control
        pair = floor.outgoing
        r = Rotation.from_quat(body[0, [4, 5, 6, 3]]).as_matrix()
        angles = np.array([np.arctan2(r[2, 1], r[2, 2]), np.arcsin(-r[2, 0])])
        rate = np.zeros(2) if self.previous is None else (angles-self.previous)*100
        self.previous = angles
        c, s = np.cos(heading[0]), np.sin(heading[0])
        x, y = ((feet[0, :, :2]-body[0, :2])@np.array([[c, -s], [s, c]])-self.ref[1:]).T
        support = np.minimum(load[0], previous[0])[pair]
        on = bool(age[0] > self.start+1.e-8 and floor.ready is None
                  and np.all(support >= 10.) and x[pair[0]]-x[pair[1]] >= .10)
        roll = angles[0]+.10*rate[0]
        total = moment = 0.
        delta = np.zeros(2)
        limits = np.zeros((2, 2))
        result = target.copy()
        old = self.last.copy()
        if on:
            weight = self.ref[0]
            total = np.clip(.5*(weight-load.sum()-weight*body[0, 9]/(9.81*.12)), -40., 0.)
            if self.pitch:
                moment = -np.clip(-x@load[0], 0., 6.)*np.clip(rate[1]/.8, 0., 1.)
            j = vertical_jacobian(q[0], r[2])[:, pair]
            lower = np.clip(23.5*(-1.-dq[0]/30.), -23.5, 0.)
            upper = np.clip(23.5*(1.-dq[0]/30.), 0., 23.5)
            tau = np.clip(floor.kp*(target[0]-q[0])-floor.kd*dq[0], lower, upper)
            base = q[0]+(tau+floor.kd*dq[0])/floor.kp
            b, kp, effort, lo, hi = [a.reshape(3, 4)[:, pair]
                                     for a in (base, floor.kp, tau, lower, upper)]
            limits = capacity(support, j, b, floor.bounds.reshape(2, 3, 4)[:, :, pair],
                              kp, effort, lo, hi, self.last, self.older)
            delta = allocate(total, moment, x[pair], y[pair], limits, roll)
            self.last = -j*delta/kp
            for i, foot in enumerate(pair):
                if delta[i]:
                    result[0, foot::4] = b[:, i]+self.last[:, i]
        else:
            self.last.fill(0.)
        self.older = old
        self.log.append(np.r_[age[0], pair, on, total, moment, roll, delta,
                              -x[pair]@delta, y[pair]@delta, limits.ravel()])
        self.commands.append(result[0].copy())
        return result, active, hold

    def export(self):
        return dict(r_projection_fields=np.array(FIELDS), r_projection_ref=self.ref,
                    r_projection=np.asarray(self.log), r_projection_goal=np.asarray(self.commands))


class ProjectionRegression(FootholdRegression):
    def __init__(self, case, gait):
        self.probe = case['r_robust_foothold']
        if self.probe not in ('guard', 'total', 'pitch'):
            raise ValueError('unexpected load projection arm')
        super().__init__(dict(case, r_robust_foothold='guard'), gait)
        self.samples = deque(maxlen=96)
        self.projection = None

    def step(self, k, s):
        super().step(k, s)
        if self.probe != 'guard' and self.gait.phase != 'brake':
            self.samples.append(support_sample(s.loads[0], s.feet[0], s.pos[0], self.start_heading))
        if self.probe != 'guard' and self.catch is not None and self.projection is None:
            self.projection = Projection(self.catch, self.samples, self.probe)
            self.gait.policy.stand = self.projection

    def export(self):
        out = super().export()
        if self.projection is not None:
            out.update(self.projection.export())
        return out
