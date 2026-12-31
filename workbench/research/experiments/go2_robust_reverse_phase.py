"""Bound the native reverse swing while a foot still carries load.

This research overlay sits at the final RFixed writer. It cannot change the
mode, transfer order, start or end of braking. All decisions use the current
command, measurements and the preceding contact history only.
"""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_straight import LEG, JOINT, leg_jacobians
else:
    from go2_robust_straight import LEG, JOINT, leg_jacobians


ROLES = ('zero', 'support', 'landing')
SWITCH = 45
STEP = .00995
AXES = ('native', 'kp', 'kd', 'nominal_Nm', 'margin_Nm', 'margin_rad',
        'proposal_rad', 'applied_rad', 'applied_Nm', 'output')
LEGS = ('anchor_x', 'anchor_y', 'velocity_x', 'velocity_y', 'velocity_z',
        'bearing', 'receivers', 'clearance', 'risk', 'relieve_N',
        'pull_x_N', 'pull_y_N', 'swing_x_m', 'swing_y_m')


def support_request(travel, velocity, load, pressure, receivers):
    """Restrain outward shear before the next 50 Hz update.

    The force inferred from the native PD is an intent, never a measurement
    of ground reaction. Unloading additionally requires witnesses from the
    other feet. Do not replace missing support with expected future contact.
    """
    predicted = travel + .02*velocity
    extent = np.linalg.norm(predicted, axis=1)
    direction = predicted / np.maximum(extent[:, None], 1.e-9)
    progress = np.linalg.norm(travel, axis=1)
    compression = np.maximum(0., -pressure[:, 2])
    reserve = np.maximum(0., load-5.)
    outward = np.maximum(0., (pressure[:, :2]*direction).sum(1))
    # Watch both an approaching footprint limit and loss of passive grip
    # as the vertical motor demand is withdrawn under a loaded leg.
    shear = np.linalg.norm(pressure[:, :2], axis=1)
    departing = (compression < .8*load) & (shear > .60*compression)
    warning = np.clip((extent-.006)/.003, 0., 1.)
    risk = np.clip((progress-.003)/.002, 0., 1.) * np.maximum(warning, departing)
    pull = risk*np.minimum(.12*reserve, outward)
    # Relieve only the remaining compression. Never command an upward pull
    # on a planted leg or count a single impact as a pair of witnesses.
    relief = risk*receivers*departing*np.minimum(.08*reserve, .25*compression)
    force = np.column_stack((-direction*pull[:, None], relief))
    return force, risk


def limit_leg(request, margin, previous):
    """Preserve each 3-axis direction, even at a torque or slew limit."""
    room = np.minimum(margin, STEP)
    for old in previous:
        room = np.minimum(room, STEP+np.sign(request)*old)
    ratio = np.divide(room, abs(request), out=np.ones_like(room), where=request != 0.)
    factor = np.clip(ratio.reshape(3, 4).min(0), 0., 1.)
    return request*np.tile(factor, 3)


class ReversePhase:
    def __init__(self, spec, heading, sample, ref):
        if (set(spec) != {'mode', 'role'} or spec['mode'] != 'reverse_phase'
                or spec['role'] not in ROLES):
            raise ValueError('invalid reverse phase probe')
        self.role = spec['role']
        self.axis = np.array([np.cos(heading), np.sin(heading)])
        along = sample.world_velocity[0, :2] @ self.axis
        self.endpoint = sample.pos[0, :2] + .48*along*self.axis
        self.offsets = Rotation.from_euler('xyz', [*ref['rpy'][:2], heading]).apply(ref['feet'])[:, :2]
        self.previous = sample.feet[0].astype(float)
        self.anchor = self.previous[:, :2].copy()
        self.loaded = np.zeros(4, bool)
        self.bearing = np.zeros(4, int)
        self.cleared = np.zeros(4, bool)
        self.request = np.zeros(12)
        self.legs, self.axes = [], []

    def _landing(self, tick, sample, velocity, gap, loaded):
        """Aim only descending free toes at a common, bounded Stand center."""
        predicted = sample.pos[0, :2] + .5*max(.96-.01*tick, 0.)*sample.world_velocity[0, :2]
        centers = self.anchor-self.offsets
        bearing = (self.bearing >= 2) & (np.linalg.norm(centers-predicted, axis=1) < .05)
        center = (2.*predicted+centers[bearing].sum(0))/(2+bearing.sum())
        offset = center-self.endpoint
        # Allow an in-tolerance endpoint rather than pulling stance feet to
        # force an exact path. Limit only the commanded direction's offset.
        distance = offset @ self.axis
        center -= self.axis*(distance-np.clip(distance, -.04, .04))
        flight = np.minimum(.030, gap / np.maximum(.05, -velocity[:, 2]))
        future = sample.feet[0, :, :2]+flight[:, None]*np.clip(velocity[:, :2], -1., 1.)
        error = center+self.offsets-future
        radius = np.linalg.norm(error, axis=1)
        selected = (self.cleared & ~loaded & (gap > .002) & (velocity[:, 2] < -.04)
                    & (radius < .09) & (self.bearing >= 2).any())
        weight = np.clip((radius-.006)/.014, 0., 1.)
        return error*(selected*weight*.45)[:, None]

    def command(self, age, sample, gait, original, position):
        if age != len(self.axes) or bool(position) != (age >= SWITCH):
            raise ValueError('unexpected reverse brake command schedule')
        q, dq = sample.q[0].astype(float), sample.dq[0].astype(float)
        raw = np.asarray(original, dtype=float).reshape(12)[JOINT]
        kp, kd = (gait.ref['kp'], gait.ref['kd']) if position else (50., np.sqrt(50./80.))
        kp, kd = (np.broadcast_to(x, (12,)) for x in (kp, kd))
        tau = kp*(raw-q)-kd*dq if position else raw
        target = raw if position else q+(raw+kd*dq)/kp
        lo = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
        hi = np.clip(23.5*(1.-dq/30.), 0., 23.5)
        room = np.minimum(tau-lo, hi-tau)
        bounds = gait.policy.bounds[:, JOINT]
        angle = np.minimum(target-bounds[0], bounds[1]-target)
        feet = sample.feet[0].astype(float)
        load = sample.loads[0].astype(float)
        if (room.min() < -2.e-5 or not np.isfinite([raw, tau, room, angle, feet.ravel()]).all()
                or not np.isfinite(load).all()):
            raise ValueError('bad native reverse measurement')
        loaded = load > 1.
        velocity = (feet-self.previous)*100.
        new = ~(self.loaded & loaded)
        self.anchor[new] = feet[new, :2]
        self.previous, self.loaded = feet, loaded
        self.bearing = np.where(load >= 10., self.bearing+1, 0)
        firm = self.bearing >= 2
        # At least two other feet, including the opposite member of this
        # front/rear pair. Each must have carried >=10 N twice in a row.
        receivers = firm[[1, 0, 3, 2]] & ((firm.sum()-firm.astype(int)) >= 2)
        floor = np.median(feet[load > 5., 2]) if np.any(load > 5.) else feet[:, 2].min()
        gap = np.maximum(0., feet[:, 2]-floor)
        self.cleared = ~loaded & (self.cleared | (gap > .003))
        if age % 2 == 0:
            self.request.fill(0.)
            self.force, self.shift, self.risk = np.zeros((4, 3)), np.zeros((4, 2)), np.zeros(4)
            if not position or (age < 90 and self.role == 'landing'):
                jac = sample.rot.inv()[0].as_matrix() @ leg_jacobians(q)
            if not position:
                effort = tau.reshape(3, 4).T
                pressure = np.linalg.solve(jac@jac.transpose(0, 2, 1)+.001*np.eye(3),
                                           jac@effort[..., None])[..., 0]
                self.force, self.risk = support_request(
                    feet[:, :2]-self.anchor, velocity[:, :2], load, pressure, receivers)
                self.request = np.einsum('fij,fi->fj', jac, self.force).T.ravel()/kp
            elif age < 90 and self.role == 'landing':
                self.shift = self._landing(age, sample, velocity, gap, loaded)
                # Resolve a purely horizontal swing shift, with no vertical
                # movement added to the native forefoot transfer trajectory.
                rhs = np.column_stack((self.shift, np.zeros(4)))
                valid = abs(np.linalg.det(jac)) > 1.e-5
                delta = np.zeros((4, 3))
                delta[valid] = np.linalg.solve(jac[valid], rhs[valid, :, None])[..., 0]
                self.request = delta.T.ravel()
        # The 100 Hz guard can withdraw, never re-enable, a held correction.
        # In particular do not carry an effort request over the odd switch.
        if not position:
            active = (load > 5.) & ~new & ((self.force[:, 2] == 0.) | receivers)
        else:
            active = ((age > SWITCH) & self.cleared & (gap > .002)
                      & (velocity[:, 2] < 0.) & firm.any())
        if self.role == 'zero':
            active[:] = False
        self.request[~np.tile(active, 3)] = 0.
        margin = np.maximum(0., np.minimum(room/kp, angle)-1.e-6)
        if age % 2:
            # During a held motor interval the permitted increase is zero.
            # Falling contact pressure can shrink the tangential allowance.
            margin = np.minimum(margin, abs(self.axes[-1][7]))
            if not position:
                reserve = np.maximum(0., load-5.)
                ratio = np.maximum(np.linalg.norm(self.force[:, :2], axis=1)/.12,
                                   self.force[:, 2]/.08)
                cap = reserve/np.maximum(ratio, 1.e-9)
                margin = np.minimum(margin, abs(self.request)*np.tile(cap, 3))
        applied = limit_leg(self.request, margin, [a[7] for a in self.axes[-2:]])
        sent = raw+(applied if position else kp*applied)
        self.axes.append(np.stack((raw, kp, kd, tau, room, angle, self.request, applied,
                                   kp*applied, sent)))
        self.legs.append(np.column_stack((self.anchor, velocity, self.bearing, receivers, gap,
                                          self.risk, self.force[:, 2], self.force[:, :2], self.shift)))
        return sent[LEG].reshape(np.shape(original)) if applied.any() else original

    def export(self):
        return dict(r_phase_axis=np.asarray(self.axes).reshape(-1, len(AXES), 12),
                    r_phase_leg=np.asarray(self.legs).reshape(-1, 4, len(LEGS)),
                    r_phase_axes=np.asarray(AXES), r_phase_legs=np.asarray(LEGS))
