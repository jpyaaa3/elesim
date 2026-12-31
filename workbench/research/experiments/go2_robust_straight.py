"""Signed W/S brake probes at the last Home write, for research only.

The common probe is computed from the observed release state. Plus and minus
use the same two-sided headroom. The zero arm calls the original writer with
its original argument. Force mode stays force mode and the gains never change.
"""
import numpy as np

if __package__:
    from .go2_repair_home import JOINT, LEG, RepairRegression
    from .go2_repair_home_landing import leg_jacobians
else:
    from go2_repair_home import JOINT, LEG, RepairRegression
    from go2_repair_home_landing import leg_jacobians


# A measured support loss can withdraw the entire probe within one motor
# interval. Even a complete reversal consumes less than .010 rad in 20 ms.
LIMIT = .00499
STOP_SECONDS = .96
CHANNELS = ('raw', 'kp', 'kd', 'request_Nm', 'room_Nm', 'room_rad',
            'delta_rad', 'delta_Nm', 'sent')


def distribute(feet, load, force, yaw):
    """Weight ground reactions by measured excess support above 5 N."""
    available = np.maximum(np.asarray(load, dtype=float) - 5., 0.)
    shares = available / max(1., available.sum())
    action = shares[:, None] * force
    if available.sum() >= 1.:
        arm = feet[:, :2] - shares @ feet[:, :2]
        inertia = max(.012, shares @ (arm**2).sum(axis=1))
        action[:, :2] += shares[:, None] * arm[:, ::-1] * (-1., 1.) * (yaw / inertia)
    # A single scale preserves both translation and rotation as far as the
    # measured contacts allow. Do not amplify a change on a lightly loaded leg.
    scale = np.linalg.norm(action, axis=1) / np.maximum(.12 * available, 1.e-12)
    return action / max(1., scale.max())


def protect(u, position, q, dq, kp, kd, bounds, proposal):
    """All inputs in joint-major order. Never re-limit the original signal."""
    nominal = kp * (u - q) - kd * dq if position else u
    base = u if position else q + (u + kd * dq) / kp
    lower = np.clip(23.5 * (-1. - dq / 30.), -23.5, 0.)
    upper = np.clip(23.5 * (1. - dq / 30.), 0., 23.5)
    torque_room = np.minimum(upper - nominal, nominal - lower)
    angle_room = np.minimum(bounds[1] - base, base - bounds[0])
    if (not np.isfinite([u, kp, kd, torque_room, angle_room, proposal]).all()
            or np.min(kp) <= 0. or torque_room.min() < -2.e-5):
        raise ValueError('bad native W/S motor envelope')
    limit = np.clip(np.minimum(torque_room / kp, angle_room) - 1.e-6, 0., LIMIT)
    delta = np.clip(proposal / kp, -limit, limit)
    sent = u + (delta if position else kp * delta)
    return np.stack((u, kp, kd, proposal, torque_room, angle_room, delta, kp * delta, sent))


class BrakeFeedback:
    """Use the measured along-track speed on the first delivered brake tick."""

    def __init__(self, gain, heading, sample):
        if type(gain) is not int or gain not in (-1, 0, 1):
            raise ValueError('signed probe must be -1, 0 or +1')
        self.gain = gain
        self.heading = float(heading)
        axis = np.array([np.cos(heading), np.sin(heading)])
        self.origin = sample.pos[0, :2].astype(float)
        self.initial = axis * (sample.world_velocity[0, :2] @ axis)
        self.ticks, self.axes = [], []
        self.torque = np.zeros(12)

    def update(self, age, s):
        """50 Hz. The reference integrates to .48 times the measured speed."""
        t = min(age * .01, STOP_SECONDS)
        r = t / STOP_SECONDS
        error = self.origin + t * (1. - .5 * r) * self.initial - s.pos[0, :2]
        dv = (1. - r) * self.initial - s.world_velocity[0, :2]
        yaw = self.heading - s.rpy[0, 2]
        yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
        rate = s.rot.inv().apply(s.omega)[0, 2]
        # Remove some upward impulse while there is still support. No
        # extension of a previously unloaded leg and no final Stand offset.
        force = np.r_[140. * error + 26. * dv, -25. * max(0., s.world_velocity[0, 2])]
        moment = np.clip(20. * yaw - 1.5 * rate, -1., 1.)
        fade = np.clip((STOP_SECONDS - t) / .16, 0., 1.)
        loads = distribute(s.feet[0], s.loads[0], np.clip(force, -8., 8.), moment)
        reactions = s.rot[0].apply(loads)
        tau = -np.einsum('fij,fi->fj', leg_jacobians(s.q[0].astype(float)), reactions)
        self.torque = fade * tau.T.ravel()
        self.reference = np.r_[error, dv, yaw, rate, force, moment, fade]

    def command(self, age, s, gait, original, position):
        if age != len(self.ticks):
            raise ValueError('skipped or repeated release motor tick')
        if age % 2 == 0:
            self.update(age, s)
        # The old gains may switch between force and position on either
        # half-tick. Apply the held proposal to the actual issuing mode.
        policy = gait.policy
        kp, kd = ((gait.ref['kp'], gait.ref['kd']) if position else (policy.kp, policy.kd))
        kp, kd = (np.broadcast_to(np.asarray(v, dtype=float), (12,)) for v in (kp, kd))
        contact = np.tile(s.loads[0] > 5., 3)
        demand = self.gain * self.torque * contact
        native = np.asarray(original, dtype=float).reshape(12)[JOINT]
        record = protect(native, position, s.q[0].astype(float), s.dq[0].astype(float),
                         kp, kd, policy.bounds[:, JOINT], demand)
        self.ticks.append(np.r_[age, float(position), self.reference, s.loads[0]])
        self.axes.append(record)
        if not record[6].any():
            return original
        return record[-1, LEG].reshape(np.shape(original))

    def export(self):
        return dict(r_robust_tick=np.asarray(self.ticks).reshape(-1, 17),
                    r_robust_axis=np.asarray(self.axes).reshape(-1, len(CHANNELS), 12),
                    r_robust_channels=np.asarray(CHANNELS))


class _Writer:
    """One tick on this gait instance. The existing audit sees the sent value."""

    def __init__(self, gait, sample, feedback, age):
        self.gait, self.sample, self.feedback, self.age = gait, sample, feedback, age
        self.robot = gait.robot

    def __getattr__(self, key):
        return getattr(self.robot, key)

    def _write(self, base, position):
        return self.feedback.command(self.age, self.sample, self.gait, base, position)

    def control_dofs_force(self, base, *args, **kwargs):
        return self.robot.control_dofs_force(self._write(base, False), *args, **kwargs)

    def control_dofs_position(self, base, *args, **kwargs):
        return self.robot.control_dofs_position(self._write(base, True), *args, **kwargs)


class RobustStraight(RepairRegression):
    """Keep the RFixed clock, trajectory selection, safety checks and writer."""

    def __init__(self, case, gait):
        super().__init__(case, gait)
        if self.key not in ('W', 'S') or case['path'] != 'RFixed':
            raise ValueError('expected W/S RFixed')
        self.probe = None

    def step(self, k, s):
        if k == self.case['n']:
            spec = self.case['r_robust_straight']
            if isinstance(spec, dict) and spec.get('mode') == 'reverse_phase' and self.key == 'S':
                if __package__:
                    from .go2_robust_reverse_phase import ReversePhase
                else:
                    from go2_robust_reverse_phase import ReversePhase
                self.probe = ReversePhase(spec, self.gait.heading[0], s, self.gait.ref)
            elif isinstance(spec, dict) and self.key == 'S':
                if __package__:
                    from .go2_robust_reverse_reference import ReverseReference
                else:
                    from go2_robust_reverse_reference import ReverseReference
                self.probe = ReverseReference(spec, s)
            else:
                self.probe = BrakeFeedback(spec, self.gait.heading[0], s)
        if self.probe is None:
            return super().step(k, s)
        writer = _Writer(self.gait, s, self.probe, k - self.case['n'])
        self.gait.robot = writer
        try:
            return super().step(k, s)
        finally:
            self.gait.robot = writer.robot

    def export(self):
        trace = self.probe.export() if self.probe is not None else {}
        return {**super().export(), **trace}
