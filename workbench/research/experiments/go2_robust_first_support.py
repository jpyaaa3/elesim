"""Reduce tangential effort on a still-loaded hind leg before its first swing."""
import numpy as np

if __package__:
    from .go2_repair_home import RepairRegression
    from .go2_home_phase import UPPER, LOWER, TOE, SIDE
else:
    from go2_repair_home import RepairRegression
    from go2_home_phase import UPPER, LOWER, TOE, SIDE


def jacobian(q, leg):
    h, t, c = q[leg::4]
    h, t, c = float(h), float(t), float(c)
    b = t + c + TOE
    depth = UPPER*np.cos(t) + LOWER*np.cos(b)
    reach = -UPPER*np.sin(t) - LOWER*np.sin(b)
    off = .0955*SIDE[leg]
    cs, sn = np.cos(h), np.sin(h)
    return np.array([[0., -depth, -LOWER*np.cos(b)],
                     [depth*cs-off*sn, sn*reach, -LOWER*sn*np.sin(b)],
                     [depth*sn+off*cs, -cs*reach, LOWER*cs*np.sin(b)]])


def relieve(q, dq, torque, rotation, load, previous):
    """Preserve commanded vertical effort. No torque may cross the motor envelope."""
    out = torque.copy()
    for i in (2, 3):
        if min(load[i], previous[i]) <= 5. or load[3-i] < 10. or load[i] > 85.:
            continue
        arm = rotation @ jacobian(q, i)
        if abs(np.linalg.det(arm)) < 1.e-5:
            continue
        target = torque[i::4]
        velocity = dq[i::4]
        lo = np.clip(23.5*(-1.-velocity/30.), -23.5, 0.)
        hi = np.clip(23.5*(1.-velocity/30.), 0., 23.5)
        if np.any((target < lo) | (target > hi)):
            continue
        force = np.linalg.solve(arm.T, target)
        tangent = np.linalg.norm(force[:2])
        # This is a quasistatic effort proxy, not a measurement of traction.
        # Do not oppose planned lift or increase downward commanded force.
        if force[2] >= -5. or tangent < 1.e-6:
            continue
        cap = .55*min(load[i], -force[2])
        removal = np.clip(tangent-cap, 0., 8.)
        delta = -arm[:2].T @ (force[:2]*removal/tangent)
        room = np.where(delta > 0., hi-target, target-lo)
        fraction = min(1., np.min(np.minimum(room, 1.5)/np.maximum(abs(delta), 1.e-12)))
        out[i::4] += fraction*delta
    return out


class FirstSupportRegression(RepairRegression):
    def __init__(self, case, gait):
        config = dict(case)
        self.enabled = config.pop('r_first_support')
        if type(self.enabled) is not bool or config['key'] != 'W':
            raise ValueError('expected W first-support intervention')
        super().__init__(config, gait)
        self.previous = None
        self.history = []

    def step(self, k, s):
        age = k-self.case['n']
        if age == 7:
            super().step(k, s)
            self.previous = s.loads[0].copy()
            self.support = self.previous > 5.
            self.original = self.gait.policy.lead.effort
            self.gait.policy.lead.effort = self.apply
            return
        if age == 20:
            self.gait.policy.lead.effort = self.original
        super().step(k, s)

    def apply(self, age, q, dq, nominal):
        raw = self.original(age, q, dq, nominal)
        s = self.gait.policy.sample
        self.support &= s.loads[0] > 5.
        new = relieve(q[0], dq[0], raw[0], s.rot.inv().as_matrix()[0], s.loads[0],
                      np.where(self.support, self.previous, 0.))
        self.previous = s.loads[0].copy()
        self.history.append(np.r_[age[0], raw[0], new])
        return new[None] if self.enabled else raw

    def export(self):
        return dict(super().export(), r_first_support=np.asarray(self.history))
