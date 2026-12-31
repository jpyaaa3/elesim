"""Second-generation actor. Inputs are delivered encoders and load history only."""
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from . import go2_robust_actor as base
else:
    import go2_robust_actor as base

FEATURES = base.FEATURES + (
    "slide", "slide_rate", "roll_side", "arm_roll_rate", "bend1", "bend2",
    "bend1_rate", "bend2_rate", "roll_rate", "pitch_rate", "support_side", "support_age",
)
SHAPE = len(base.CHANNELS), len(FEATURES)
BRAKE = base.CHANNELS.index("brake")


def brake_exploration(spec):
    """The brake mask is an explicit signed training input, never an actor weight."""
    if "brake_only" not in spec:
        return False
    if (spec["brake_only"] is not True or spec.get("mode") != "gen2"
            or spec.get("sigma") != .12 or type(spec.get("noise")) is not int
            or spec["noise"] < 0 or type(spec.get("sign")) is not int
            or spec["sign"] not in (-1, 1)):
        raise ValueError("Invalid brake-only exploration")
    return True


def check(actor, critic, updates):
    if (any(x.dtype != np.float64 or x.shape != SHAPE or not np.isfinite(x).all()
            for x in (actor, critic)) or updates < 0 or int(updates) != updates):
        raise ValueError("Invalid gen2 parameters")


def save(path, weights, critic, updates=0):
    check(weights, critic, updates)
    with Path(path).open("xb") as f:
        np.savez(f, version=2, channels=base.CHANNELS, features=FEATURES,
                 actor=weights, critic=critic, updates=updates)
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path, expected):
    if sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError("Gen2 checkpoint mismatch")
    with np.load(path, allow_pickle=False) as z:
        if (z["version"] != 2 or tuple(z["features"]) != FEATURES
                or tuple(z["channels"]) != base.CHANNELS):
            raise ValueError("Incompatible gen2 actor")
        w, v, u = z["actor"], z["critic"], z["updates"].item()
        check(w, v, u)
        return w, v, int(u)


class Actor(base.Actor):
    feature_names = FEATURES
    checkpoint_reader = staticmethod(read)
    timed_refresh = False

    def __init__(self, spec):
        self.brake_only = brake_exploration(spec)
        if self.brake_only:
            spec = spec.copy()
            del spec["brake_only"]
        super().__init__(spec)

    def choose(self, k, ch, f):
        if not self.brake_only or ch == BRAKE:
            return super().choose(k, ch, f)
        # Preserve the parent action and its option index outside braking.
        # The ordinary deterministic branch logs sigma=logp=0 for replay.
        sigma, self.sigma = self.sigma, 0.
        try:
            return super().choose(k, ch, f)
        finally:
            self.sigma = sigma

    def reset(self):
        super().reset()
        self.pair = self.candidate = self.count = self.changed = 0
        self.phase = None

    def update_support(self, k, sample, phase):
        if phase != self.phase:
            self.options.clear()
            self.phase = phase
        fl, fr, rl, rr = np.maximum(sample.loads[0], 0.)
        a, b = fl + rr, fr + rl
        pair = (1 if min(fl, rr) > 7 and a > 1.5*b else
                -1 if min(fr, rl) > 7 and b > 1.5*a else 0)
        self.count = self.count + 1 if pair == self.candidate else 1
        self.candidate = pair
        if pair and self.count >= 2 and pair != self.pair:
            self.pair, self.changed = pair, k
            self.options.clear()

    def features(self, k, s, side):
        q, v = self.arm.reshape(2, 12)
        extras = [(float(q[0])+.065)/.065, float(v[0])/.12, side*q[1]/1.53, side*v[1]/2.,
                  float(q[2:7].mean())/.6, float(q[7:].mean())/.6, v[2:7].mean(), v[7:].mean(),
                  side*s.omega[0, 0]/2., s.omega[0, 1]/2., side*self.pair,
                  (k-self.changed)/48.]
        return np.r_[super().features(k, s, side), np.clip(extras, -1., 1.)]
