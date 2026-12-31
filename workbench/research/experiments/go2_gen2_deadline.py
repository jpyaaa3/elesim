"""Opt-in steering/translation policy for the deadline Sim experiments.

The early action shares the translate row but not its random stream or
option lifetime. The anchor belongs to the frozen DR parent, not the
preceding optimizer update. With exploration off and unchanged weights
the early correction therefore contributes exactly zero.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from . import go2_gen2_actor as parent
else:
    import go2_gen2_actor as parent


VERSION = "steer-translate-v1"
STEER = parent.base.CHANNELS.index("steer")
TRANSLATE = parent.base.CHANNELS.index("translate")
ACTIVE = (STEER, TRANSLATE)
FROZEN = tuple(i for i in range(parent.SHAPE[0]) if i not in ACTIVE)
EARLY = -1  # Temporary option key, never a channel index.


def anchor(spec):
    row = np.asarray(spec.get("anchor"), dtype=float)
    if (spec.get("deadline") != VERSION or spec.get("mode") != "gen2"
            or "brake_only" in spec or row.shape != (parent.SHAPE[1],)
            or not np.isfinite(row).all()):
        raise ValueError("invalid deadline policy or parent row")
    return row.copy()


def draw(noise, channel, count, *, early=False):
    key = [noise, channel, count]
    if early:
        key.append(1)
    return np.random.default_rng(key).normal()


def save(path, weights, critic, updates, *, frozen):
    """Keep the original v10 reference in every portable descendant."""
    parent.check(weights, critic, updates)
    if updates <= 10:
        raise ValueError("only a deadline descendant can be saved")
    with Path(path).open("xb") as f:
        np.savez(f, version=2, channels=parent.base.CHANNELS, features=parent.FEATURES,
                 actor=weights, critic=critic, updates=updates, deadline=VERSION,
                 deadline_anchor=anchor(dict(mode="gen2", deadline=VERSION, anchor=frozen)))
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path, expected, *, frozen):
    w, v, updates = parent.read(path, expected)
    if updates == 10:
        reference = w[TRANSLATE]
    else:
        with np.load(path, allow_pickle=False) as data:
            if updates < 10 or str(data.get("deadline")) != VERSION:
                raise ValueError("unregistered deadline ancestor")
            reference = data["deadline_anchor"]
    if not np.array_equal(frozen, reference):
        raise ValueError("deadline anchor differs from v10")
    return w, v, updates


class Actor(parent.Actor):
    def __init__(self, spec):
        self.anchor = anchor(spec)
        spec = spec.copy()
        self.probe = spec.pop("probe_early", False)
        if (type(self.probe) is not bool or spec.get("sigma", 0.) not in (0., .12)
                or self.probe and not spec.get("sigma")
                or spec.get("sigma") and (type(spec.get("noise")) is not int or spec["noise"] < 0
                                          or type(spec.get("sign")) is not int)):
            raise ValueError("invalid signed deadline exploration")
        del spec["anchor"], spec["deadline"]
        super().__init__(spec)

    def checkpoint_reader(self, path, expected):
        return read(path, expected, frozen=self.anchor)

    def reset(self):
        super().reset()
        self.early_count = 0
        self.early_indices = []
        self.reversing = np.zeros(2, dtype=bool)

    def choose(self, k, ch, f):
        if ch in ACTIVE and not self.probe:
            return super().choose(k, ch, f)
        sigma, self.sigma = self.sigma, 0.
        try:
            return super().choose(k, ch, f)
        finally:
            self.sigma = sigma

    def _early(self, k, sample):
        idx = self.options.get(EARLY)
        if idx is None:
            side = np.sign(self.last[2]) or np.sign(self.last[1])
            features = self.features(k, sample, side)
            mean = self.w[TRANSLATE] @ features
            value = self.v[TRANSLATE] @ features
            raw, logp = mean, 0.
            if self.sigma:
                raw += self.sign*self.sigma*draw(self.noise, TRANSLATE, self.early_count, early=True)
                logp = -.5*((raw-mean)/self.sigma)**2 - np.log(self.sigma*np.sqrt(2.*np.pi))
            self.early_count += 1
            idx = self.options[EARLY] = len(self.choices)
            self.early_indices.append(idx)
            self.choices.append(np.r_[k, TRANSLATE, raw, mean, self.sigma, logp, value, features])
        option = self.choices[idx]
        baseline = self.anchor @ option[7:]
        return idx, .5*(np.tanh(option[2])-np.tanh(baseline))

    def step(self, k, s, u, phase, reference):
        u = np.asarray(u)
        if phase != "walk" or not u.any():
            self.reversing[:] = False
        elif self.released is not None or not np.array_equal(self.last, u):
            self.reversing = ((self.last[:2]*u[:2] < 0.) & (self.released is None))
        # Stop on the first delivered crossing, including odd sensor ticks.
        # An unloaded phase cannot initiate a new reversal.
        self.reversing &= parent.base.body(s)[:2]*u[:2] < 0.
        out = super().step(k, s, u, phase, reference)
        if k-self.started >= 10:
            self.reversing[:] = False
        if not self.reversing.any():
            self.options.pop(EARLY, None)
            return out
        if out is None:
            return None
        force = np.clip(8.*(self.motion[:2]-u[:2]), -2., 2.) * self.reversing
        basis = parent.base.shear(s, force)
        if abs(basis).max() > 1.e-10:
            idx, gain = self._early(k, s)
            self.trace[-1][TRANSLATE] = idx
            out += gain*basis
        return out

    def export(self):
        result = super().export()
        early = np.zeros(len(self.choices), dtype=bool)
        early[self.early_indices] = True
        return dict(result, rl_early=early, rl_anchor=self.anchor.copy())
