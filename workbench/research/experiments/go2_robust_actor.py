"""Event policy with 50 Hz contact feedback, using only delivered sensor data.

A stochastic action selects a gain on a joint-space feedback direction. Its
lifetime is one option (launch, stride, brake, placement or stabilization).
The policy density is over *unconstrained* gains. Saturated motor targets are
recorded separately. No action is sampled while a feedback basis is inactive.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from .go2_robust_control import LEG_ORDER, JOINT_ORDER, yaw_basis, landing_basis
    from .go2_repair_finish import _reaction_torque
else:
    from go2_robust_control import LEG_ORDER, JOINT_ORDER, yaw_basis, landing_basis
    from go2_repair_finish import _reaction_torque

CHANNELS = ("launch", "steer", "translate", "brake", "place", "settle", "footprint")
FEATURES = ("bias", "forward", "reverse", "lateral", "yaw", "cross", "arm",
            "arm_speed", "turn_error", "speed_error", "pitch", "roll", "fore", "lateral_load",
            "diagonal", "min_support", "motion", "age")
SHAPE = len(CHANNELS), len(FEATURES)
VERSION = 1


def save(path, weights, critic, updates=0):
    check_parameters(weights, critic)
    path = Path(path)
    with path.open("xb") as f:
        np.savez(f, version=VERSION, channels=CHANNELS, features=FEATURES,
                 actor=weights, critic=critic, updates=updates)
    return sha256(path.read_bytes()).hexdigest()


def check_parameters(*values):
    for x in values:
        if x.shape != SHAPE or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError("Invalid actor or critic")


def read(path, expected):
    if sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError("Checkpoint mismatch")
    with np.load(path, allow_pickle=False) as z:
        if (int(z["version"]) != VERSION or tuple(z["channels"]) != CHANNELS
                or tuple(z["features"]) != FEATURES):
            raise ValueError("Unknown actor")
        a, c = z["actor"], z["critic"]
        check_parameters(a, c)
        return a, c, int(z["updates"])


def body(sample):
    yaw = sample.rpy[0, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = sample.world_velocity[0, :2]
    return np.array([c*x+s*y, -s*x+c*y, sample.omega[0, 2]])


def shear(sample, force):
    """Distribute ground reaction on confirmed supports with bounded friction."""
    w = np.maximum(0., sample.loads[0].astype(float) - 7.)
    if np.count_nonzero(w) < 2:
        return np.zeros(12)
    f = w[:, None] * np.r_[force, 0.] / max(w.sum(), np.linalg.norm(force)/.06, 1.)
    q = sample.q[0, LEG_ORDER].reshape(4, 3)
    return _reaction_torque(q, f).ravel()[JOINT_ORDER] / 20.


class Actor:
    # Gaussian options last one stride. A categorical feedback controller
    # may instead commit to one maneuver until the command changes.
    whole_command = False
    checkpoint_reader = staticmethod(read)
    timed_refresh = True
    feature_names = FEATURES
    placement_active = True

    def __init__(self, spec):
        self.w, self.v, self.updates = self.checkpoint_reader(spec["path"], spec["sha256"])
        self.sha = spec["sha256"]
        self.sigma = float(spec.get("sigma", 0.))
        if (set(spec) - {"mode", "path", "sha256", "sigma", "noise", "sign"}
                or not 0. <= self.sigma <= 1. or (bool(self.sigma) != ("noise" in spec))
                or spec.get("sign", 1) not in (-1, 1)):
            raise ValueError("Invalid exploration spec")
        self.noise = spec.get("noise")
        self.sign = spec.get("sign", 1)
        self.reset()

    def reset(self):
        self.options, self.choices, self.trace, self.sensors = {}, [], [], []
        self.last = np.zeros(3)
        self.started = 0
        self.released = None
        self.motion = np.zeros(3)
        self.arm = np.zeros(24)
        self.stamp = None
        self.channel_count = np.zeros(len(CHANNELS), dtype=int)

    def observe(self, k, stamp, arm_q, arm_dq, *, stamps=None):
        arm = np.r_[arm_q, arm_dq]
        if (len(self.sensors) != k or not 0 <= stamp <= k or arm.shape != (24,)
                or not np.isfinite(arm).all()):
            raise ValueError("Unusable arm observation or acquisition time")
        self.sensors.append(np.r_[k, stamp, arm])
        self.arm, self.stamp = arm, stamp

    def features(self, k, s, side):
        x, y, w = self.last
        vx, vy, wz = self.motion
        p = np.maximum(0., s.loads[0].astype(float))
        a, b, c, d = p / max(1., p.sum())
        roll, pitch = s.rpy[0, :2]
        # Odd quantities transform with the commanded heading. Scalar arm
        # magnitudes are invariant under a reflection of the arm encoders.
        f = np.array([1., max(x, 0.)/.8, max(-x, 0.)/.8, abs(y)/.35, abs(w)/.8,
                      side*y/.35, abs(float(self.arm[1]))/1.53, np.linalg.norm(self.arm[12:]),
                      side*(wz-w)/.25, ((vx-x)*x+(vy-y)*y)/.16, pitch/.11, side*roll/.11,
                      a+b-c-d, side*(a+c-b-d), side*(a+d-b-c), p.min()/30.,
                      np.linalg.norm(s.omega[0])/2., (k-self.stamp)/2.])
        return np.clip(f, -1., 1.)

    def choose(self, k, ch, f):
        idx = self.options.get(ch)
        if idx is None:
            idx = len(self.choices)
            self.options[ch] = idx
            mean, value = self.w[ch] @ f, self.v[ch] @ f
            raw = mean
            logp = 0.
            if self.sigma:
                gen = np.random.default_rng([self.noise, ch, int(self.channel_count[ch])])
                raw += self.sign*self.sigma*gen.normal()
                logp = -.5*((raw-mean)/self.sigma)**2 - np.log(self.sigma*np.sqrt(2.*np.pi))
            self.channel_count[ch] += 1
            self.choices.append(np.r_[k, ch, raw, mean, self.sigma, logp, value, f])
        return idx, np.tanh(self.choices[idx][2])

    def update_support(self, k, sample, phase):
        """Optionally update contact history at the sensor clock, including odd ticks."""

    def step(self, k, s, u, phase, reference):
        if len(self.sensors) != k+1:
            raise ValueError("Missing delivered arm observation")
        measured = body(s)
        self.motion += (.16 if k else 1.)*(measured-self.motion)
        u = np.asarray(u)
        if np.any(u) and phase == "walk":
            if self.released is not None or not np.array_equal(self.last, u):
                self.options.clear()
                self.started, self.released = k, None
            self.last = u.copy()
        elif self.released is None:
            self.options.clear()
            self.released = k
        self.update_support(k, s, phase)
        if k % 2:
            return None
        side = np.sign(self.last[2]) or np.sign(self.last[1])
        f = self.features(k, s, side)
        out = np.zeros(12)
        ids = np.full(len(CHANNELS), -1, int)
        if f is None:
            self.trace.append(ids)
            return out
        def use(ch, basis):
            if np.max(abs(basis)) > 1.e-10:
                idx, gain = self.choose(k, ch, f)
                ids[ch] = idx
                out[:] += gain*basis
        if self.released is None:
            age = k-self.started
            if self.whole_command and self.last[2]:
                use(1, .45*side*yaw_basis(s))
            if 2 <= age < 10:
                offset = np.zeros(12)
                # Positive control flexes the outer fore calf.
                magnitude = .010 if self.whole_command else .012
                offset[8:10] = -magnitude*np.array([1.-side, 1.+side])/2.
                use(0, offset)
            if age >= 10:
                if self.timed_refresh and not self.whole_command and (age-10) % 48 < 2:
                    self.options.clear()
                if self.last[2] and not self.whole_command:
                    use(1, .55*side*yaw_basis(s))
                use(2, shear(s, np.clip(8.*(self.motion[:2]-u[:2]), -2., 2.)))
        elif phase == "decel":
            use(3, shear(s, np.clip(4.*measured[:2], -2., 2.)))
        elif phase == "settle" or (phase != "hold" and self.placement_active):
            damp, fit = landing_basis(s, phase, reference)
            if phase == "settle":
                use(5, damp)
                use(6, fit)
            else:
                use(4, damp)
        self.trace.append(ids)
        return out

    def export(self):
        return dict(rl_options=np.asarray(self.choices).reshape(-1, 7+len(self.feature_names)),
                    rl_index=np.asarray(self.trace, dtype=int).reshape(-1, len(CHANNELS)),
                    rl_sensors=np.asarray(self.sensors).reshape(-1, 26),
                    rl_checkpoint=self.sha, rl_updates=self.updates)
