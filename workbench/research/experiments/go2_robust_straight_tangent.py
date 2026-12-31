"""Reduce the outward part of a loaded leg's own impending brake command.

The action uses 100 Hz foot centers, measured support and the native command.
The separate audit copies ground contact vectors only after the physics step.
Neither raw contact forces nor subsequent states are available to the actor.
"""
import numpy as np

if __package__:
    from .go2_robust_straight import _Writer, JOINT, LEG, RepairRegression, leg_jacobians
else:
    from go2_robust_straight import _Writer, JOINT, LEG, RepairRegression, leg_jacobians


STEP = .00995
AXIS_FIELDS = ('native', 'kp', 'kd', 'native_Nm', 'margin_Nm', 'margin_rad',
               'demand_Nm', 'held_rad', 'applied_rad', 'applied_Nm', 'output')


def proposal(jacobian, nominal, travel, velocity, load):
    """Damped force equivalent of the command, not a measured ground force."""
    equivalents = np.linalg.solve(jacobian @ jacobian.transpose(0, 2, 1)+.001*np.eye(3),
                                  jacobian @ nominal.reshape(3, 4).T[..., None])[..., 0]
    horizontal = equivalents[:, :2]
    # At a 20 ms horizon, a compliant foot with effective mass 1.25 kg
    # would gain 0.16 mm per newton. It is a bounded predictor, not a fit
    # to a floor coefficient. Use a vector norm to preserve heading symmetry.
    length = np.linalg.norm(horizontal, axis=1, keepdims=True)
    velocity_scale = np.maximum(1., np.linalg.norm(velocity, axis=1, keepdims=True) / .2)
    projected = travel + .02*velocity/velocity_scale + .00016*horizontal/np.maximum(1., length/40.)
    distance = np.linalg.norm(projected, axis=1)
    direction = projected / np.maximum(distance[:, None], 1.e-8)
    outward = np.maximum(0., (horizontal*direction).sum(1))
    risk = np.clip((distance-.005)/.004, 0., 1.)
    risk *= np.clip((np.linalg.norm(travel, axis=1)-.002)/.003, 0., 1.)
    # The cap uses only normal support already reported by Home.
    fraction = risk * np.minimum(outward, .12*np.maximum(load-5., 0.))
    pull = -direction*fraction[:, None]
    torque = np.einsum('fij,fi->fj', jacobian[:, :2], pull)
    audit = np.column_stack((travel, velocity, equivalents, projected, outward, risk, pull))
    return torque.T.ravel(), audit


def scale_leg(command, max_abs):
    """Shrink all three axes together, preserving the tangent direction."""
    a = abs(command.reshape(3,4))
    ratio = np.divide(max_abs.reshape(3,4), a, out=np.ones_like(a), where=a>1.e-12)
    return command * np.tile(np.clip(ratio.min(axis=0), 0., 1.), 3)


class Tangent:
    def __init__(self, gain, sample):
        if type(gain) is not int or gain not in (-1, 0, 1):
            raise ValueError('signed tangent probe required')
        self.gain = gain
        self.previous = sample.feet[0, :, :2].astype(float)
        self.anchors = self.previous.copy()
        self.loaded = sample.loads[0] > 1.
        self.held = np.zeros(12)
        self.axes, self.legs, self.ticks = [], [], []

    def command(self, age, s, gait, original, position):
        if age != len(self.ticks):
            raise ValueError('missing or repeated leg write')
        policy = gait.policy
        kp, kd = ((gait.ref['kp'], gait.ref['kd']) if position else (policy.kp, policy.kd))
        kp, kd = (np.broadcast_to(np.asarray(v, dtype=float), (12,)) for v in (kp, kd))
        raw = np.asarray(original, dtype=float).reshape(12)[JOINT]
        q, dq = s.q[0].astype(float), s.dq[0].astype(float)
        tau = kp*(raw-q)-kd*dq if position else raw
        nominal = raw if position else q+(tau+kd*dq)/kp
        low = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
        high = np.clip(23.5*(1.-dq/30.), 0., 23.5)
        room = np.minimum(tau-low, high-tau)
        bounds = policy.bounds[:, JOINT]
        angle = np.minimum(bounds[1]-nominal, nominal-bounds[0])
        if not np.isfinite([raw, kp, kd, room, angle]).all() or room.min() < -2.e-5:
            raise ValueError('invalid native torque')

        xy, load = s.feet[0, :, :2].astype(float), s.loads[0].astype(float)
        planted = load > 1.
        renewed = ~(self.loaded & planted)
        self.anchors[renewed] = xy[renewed]
        travel = xy-self.anchors
        velocity = (xy-self.previous)*100.
        velocity[renewed] = 0.
        self.previous, self.loaded = xy, planted
        if age % 2 == 0:
            jac = s.rot.inv()[0].as_matrix() @ leg_jacobians(q)
            demand, self.forecast = proposal(jac, tau, travel, velocity, load)
            # Only the moving portion of braking. The late Stand trajectory
            # does not receive a new tangential drive.
            fade = np.clip((.64-age*.01)/.08, 0., 1.)
            self.demand = self.gain * fade * demand
            attempted = self.demand/kp
            desired = scale_leg(attempted, np.full(12, STEP))
            self.held += np.clip(desired-self.held, -STEP, STEP)
        # A return to zero is an immediate release, including on an odd
        # measured tick. Both probe signs have the same actuator headroom.
        contact = np.tile((load>5.) & ~renewed, 3)
        margin = np.maximum(0., np.minimum(room/kp, angle)-1.e-6)
        delta = scale_leg(self.held*contact, margin)
        delivered = raw + (delta if position else kp*delta)
        self.ticks.append(np.r_[age, float(position), load])
        self.legs.append(self.forecast.copy())
        self.axes.append(np.stack((raw,kp,kd,tau,room,angle,self.demand,
                                   self.held.copy(),delta,kp*delta,delivered)))
        return delivered[LEG].reshape(np.shape(original)) if delta.any() else original

    def export(self):
        return dict(r_tan_tick=np.asarray(self.ticks).reshape(-1,6),
                    r_tan_leg=np.asarray(self.legs).reshape(-1,4,13),
                    r_tan_axis=np.asarray(self.axes).reshape(-1,len(AXIS_FIELDS),12),
                    r_tan_channels=np.asarray(AXIS_FIELDS))


def pad_measurement(raw, ids):
    """Sum measured force vectors as read, and also orient each toward +z."""
    def array(value):
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        return np.asarray(value)
    valid = array(raw['valid_mask']).reshape(-1).astype(bool)
    a = array(raw['link_a']).reshape(-1)[valid]
    b = array(raw['link_b']).reshape(-1)[valid]
    f = array(raw['force_a']).reshape(-1,3)[valid].astype(float)
    oriented = np.where(f[:,2:3]<0., -f, f)
    result = np.empty((4,7))
    for i, idx in enumerate(ids):
        mask = (a==idx) | (b==idx)
        result[i] = np.r_[mask.sum(), f[mask].sum(0), oriented[mask].sum(0)]
    return result


class _ReadContacts:
    """Observe the existing regression contact read without issuing a second one."""

    def __init__(self, robot):
        self.robot, self.raw = robot, None

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def get_contacts(self, *args, **kwargs):
        self.raw = self.robot.get_contacts(*args, **kwargs)
        return self.raw


class TangentRegression(RepairRegression):
    def __init__(self, case, gait):
        super().__init__(case, gait)
        if (self.key not in ('W', 'S') or case['path'] != 'RFixed'
                or any(k in case for k in ('r_robust_landing','r_robust_straight',
                                           'r_phase','r_precision','r_airtime'))):
            raise ValueError('expected unmodified RFixed W/S')
        self.tangent = None
        self.measured = []

    def measure(self, s):
        if self.tangent is None:
            return super().measure(s)
        observer = _ReadContacts(self.robot)
        self.robot = observer
        try:
            super().measure(s)
        finally:
            self.robot = observer.robot
        self.measured.append(pad_measurement(observer.raw, [foot.idx for foot in self.gait.feet]))

    def step(self, k, s):
        if k == self.case['n']:
            self.tangent = Tangent(self.case['r_robust_tangent'], s)
        if self.tangent is None:
            return super().step(k, s)
        writer = _Writer(self.gait, s, self.tangent, k-self.case['n'])
        self.gait.robot = writer
        try:
            return super().step(k, s)
        finally:
            self.gait.robot = writer.robot

    def export(self):
        return {**super().export(), **(self.tangent.export() if self.tangent else {}),
                'r_tan_contact':np.asarray(self.measured).reshape(-1,4,7)}
