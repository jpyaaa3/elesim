"""Research-only swing targeting before the next contacts become irreversible.

Each foot implies a world-frame Stand center. Predict only the short remaining
flight, then reduce the largest disagreement with another plausible receiver.
No trial metadata, final-anchor labels or previous run traces enter this law.
"""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_straight import _Writer, JOINT, LEG, RepairRegression, leg_jacobians
else:
    from go2_robust_straight import _Writer, JOINT, LEG, RepairRegression, leg_jacobians


# In this signed test a saturated servo can drop all of a same-sign proposal
# at once. Limiting amplitude to one increment makes that drop admissible.
STEP = .00995
PAIR_GAP = .020
AXIS_FIELDS = ('native_rad_or_Nm', 'request_rad', 'held_rad', 'margin_Nm',
               'margin_rad', 'applied_rad', 'output_rad_or_Nm')


def pair_projection(centers, free, confidence):
    """Prefer the worst pair. One receiver moves twice as far as each of two."""
    separation = centers[None, :, :] - centers[:, None, :]
    length = np.linalg.norm(separation, axis=-1)
    excess = np.maximum(0., length - PAIR_GAP)
    priority = excess * confidence[:, None] * confidence[None, :]
    priority[~free] = 0.
    peak = priority.max(axis=1, keepdims=True)
    # All ties contribute equally, including across a left/right reflection.
    chosen = (priority == peak) & (priority > 0.)
    amount = priority / np.maximum(length, 1.e-8) / (1. + free[None, :])
    result = np.einsum('ij,ijc->ic', amount * chosen, separation)
    result /= np.maximum(1, chosen.sum(axis=1, keepdims=True))
    return result, peak[:, 0]


def swing_ik(q, world_to_body, shift):
    jac = leg_jacobians(q)
    vector = world_to_body.apply(np.column_stack((shift, np.zeros(4))))
    rhs = np.linalg.solve(jac @ jac.transpose(0, 2, 1) + .001*np.eye(3), vector[..., None])
    raw = (jac.transpose(0, 2, 1) @ rhs)[..., 0]
    # Keep the vertical part near zero by scaling the whole leg together.
    return (raw / np.maximum(1., abs(raw).max(axis=1, keepdims=True) / STEP)).T.ravel()


class Landing:
    def __init__(self, gain, heading, s, ref):
        if type(gain) is not int or gain not in (-1, 0, 1):
            raise ValueError('landing sign must be -1, 0 or +1')
        self.gain = gain
        self.axis = np.array([np.cos(heading), np.sin(heading)])
        self.origin = s.pos[0, :2].astype(float)
        self.distance = .48 * (s.world_velocity[0, :2] @ self.axis)
        self.offsets = Rotation.from_euler('xyz', [*ref['rpy'][:2], heading]).apply(ref['feet'])[:, :2]
        self.previous = s.feet[0].astype(float)
        self.anchor = self.previous[:, :2].copy()
        self.over = np.zeros(4, dtype=bool)
        self.planted = s.loads[0] > 1.
        self.floor = self.previous[:, 2].min()
        self.axes, self.ticks, self.legs = [], [], []
        self.request, self.held = np.zeros(12), np.zeros(12)

    def observe(self, age, sample, position):
        feet = sample.feet[0].astype(float)
        load = sample.loads[0]
        active = load > 1.
        if (load > 5.).any():
            self.floor = np.median(feet[load > 5., 2])
        touching = active & ~self.planted
        self.anchor[touching] = feet[touching, :2]
        self.planted = active
        gap = np.maximum(0., feet[:, 2]-self.floor)
        free = ~active & (gap > .002)
        self.over |= free
        velocity = (feet - self.previous) / .01
        self.previous = feet
        if age % 2 == 0:
            # A short measured ballistic projection avoids using a distant
            # swing waypoint as a landing. Loaded toes retain their anchors.
            vz = velocity[:, 2]
            fall = (vz + np.sqrt(vz**2 + 19.62*gap)) / 9.81
            lead = np.minimum(fall, .035)
            projection = feet[:, :2] + lead[:, None] * np.clip(velocity[:, :2], -1., 1.)
            centers = np.where(active[:, None], self.anchor, projection) - self.offsets
            progress = ((sample.pos[0, :2]-self.origin) @ self.axis) * np.sign(self.distance)
            progress /= max(.1, abs(self.distance))
            # A moving estimate near the requested endpoint distinguishes
            # likely receivers from trailing supports still awaiting a lift.
            nominal = self.origin + self.distance * self.axis
            horizon = max(0., .96-age*.01)
            predicted = sample.pos[0, :2] + .5*horizon*sample.world_velocity[0, :2]
            center = nominal + self.axis*np.clip((predicted-nominal) @ self.axis, -.04, .04)
            separation = np.linalg.norm(centers-center, axis=1)
            approach = np.clip((progress-.52)/.18, 0., 1.)
            close = np.clip((.135-separation)/.055, 0., 1.)
            timely = np.where(active, 1., np.clip((.20-fall)/.12, 0., 1.))
            confidence = close * timely * self.over * (active | free)
            shift, severity = pair_projection(centers, free, confidence)
            scale = approach * np.clip((.98-age*.01)/.08, 0., 1.) if position else 0.
            self.request = self.gain * swing_ik(sample.q[0].astype(float), sample.rot[0], scale * shift)
            self.held += np.clip(self.request-self.held, -STEP, STEP)
            self.estimate = np.column_stack((free, confidence, fall, centers, severity, shift))
            self.progress, self.scale = progress, scale
        self.legs.append(self.estimate.copy())
        self.ticks.append(np.r_[age, float(position), self.progress, self.scale, self.floor, load])

    def command(self, age, s, gait, original, position):
        if age != len(self.ticks):
            raise ValueError('missing Home motor write')
        self.observe(age, s, position)
        raw = np.asarray(original, dtype=float).reshape(12)[JOINT]
        q, dq = s.q[0].astype(float), s.dq[0].astype(float)
        kp, kd = gait.ref['kp'], gait.ref['kd']
        tau = kp * (raw - q) - kd * dq if position else raw
        lower = np.clip(23.5 * (-1.-dq/30.), -23.5, 0.)
        upper = np.clip(23.5 * (1.-dq/30.), 0., 23.5)
        room = np.minimum(upper-tau, tau-lower)
        bounds = gait.policy.bounds[:, JOINT]
        angle = np.minimum(bounds[1]-raw, raw-bounds[0]) if position else np.zeros(12)
        if not np.isfinite([raw, room, angle, self.held]).all() or room.min() < -2.e-5:
            raise ValueError('unexpected baseline motor limits')
        # Remove the entire offset as soon as that foot takes measurable
        # load. An odd tick may undo, but never start, a swing correction.
        allowed = np.tile(s.loads[0] <= 1., 3) & position
        margin = np.maximum(0., np.minimum(room/kp, angle) - 1.e-6)
        delta = np.where(allowed, np.clip(self.held, -margin, margin), 0.)
        sent = raw + delta
        self.axes.append(np.stack((raw, self.request, self.held, room, angle, delta, sent)))
        return sent[LEG].reshape(np.shape(original)) if delta.any() else original

    def export(self):
        return dict(r_touch_tick=np.asarray(self.ticks).reshape(-1, 9),
                    r_touch_leg=np.asarray(self.legs).reshape(-1, 4, 8),
                    r_touch_axis=np.asarray(self.axes).reshape(-1, len(AXIS_FIELDS), 12),
                    r_touch_channels=np.asarray(AXIS_FIELDS))


class LandingRegression(RepairRegression):
    def __init__(self, case, gait):
        super().__init__(case, gait)
        if (self.key not in ('W','S') or case['path'] != 'RFixed'
                or any(t in case for t in ('r_robust_straight', 'r_phase', 'r_precision', 'r_airtime'))):
            raise ValueError('separate airborne probe requires unmodified W/S RFixed')
        self.receiver = None

    def step(self, k, s):
        if k == self.case['n']:
            self.receiver = Landing(self.case['r_robust_landing'], self.gait.heading[0], s, self.gait.ref)
        if self.receiver is None:
            return super().step(k, s)
        writer = _Writer(self.gait, s, self.receiver, k - self.case['n'])
        self.gait.robot = writer
        try:
            return super().step(k, s)
        finally:
            self.gait.robot = writer.robot

    def export(self):
        return {**super().export(), **(self.receiver.export() if self.receiver is not None else {})}
