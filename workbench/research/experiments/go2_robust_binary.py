"""Learn a contextual on/off policy over measured motor feedback directions.

Training randomizes a single gain while all other choices are greedy. The
companion episode uses the opposite draw, on the exact same external stream.
Only the first randomized choice enters the critic target and advantage fit.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from .go2_robust_actor import Actor, CHANNELS, FEATURES, SHAPE, check_parameters
else:
    from go2_robust_actor import Actor, CHANNELS, FEATURES, SHAPE, check_parameters

# Bounds refer to normalized contact feedback, not physical actuator limits.
SCALE = np.array([1., 1., .5, .5, .85, .85, .85])
VERSION = 2


def save(path, w, v, updates=0):
    check_parameters(w, v)
    path = Path(path)
    with path.open("xb") as f:
        np.savez(f, version=VERSION, channels=CHANNELS, features=FEATURES, authority=SCALE,
                 actor=w, critic=v, updates=updates)
    return sha256(path.read_bytes()).hexdigest()


def load(path, expected):
    if sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError("Binary policy digest")
    with np.load(path, allow_pickle=False) as z:
        if (int(z["version"]) != VERSION or tuple(z["channels"]) != CHANNELS
                or tuple(z["features"]) != FEATURES or not np.array_equal(z["authority"], SCALE)):
            raise ValueError("Wrong option policy")
        w, v = z["actor"], z["critic"]
        check_parameters(w, v)
        return w, v, int(z["updates"])


class OptionPolicy(Actor):
    whole_command = True

    def __init__(self, spec):
        self.w, self.v, self.updates = load(spec["path"], spec["sha256"])
        self.sha = spec["sha256"]
        optional = {"explore", "noise", "sign"}
        if (set(spec)-{"mode","path","sha256"} not in (set(), optional)
                or spec.get("sign",1) not in (-1,1) or
                ("explore" in spec and spec["explore"] not in range(len(SCALE)))):
            raise ValueError("Unknown binary intervention")
        self.explore = spec.get("explore")
        self.sigma = .5 if self.explore is not None else 0.
        self.noise = spec.get("noise")
        self.sign = spec.get("sign", 1)
        self.reset()

    def choose(self, k, ch, f):
        idx = self.options.get(ch)
        if idx is None:
            idx = len(self.choices)
            self.options[ch] = idx
            gap, value = self.w[ch] @ f, self.v[ch] @ f
            explore = ch==self.explore and self.channel_count[ch] == 0
            self.channel_count[ch] += 1
            if explore:
                bit = int(np.random.default_rng([self.noise, ch]).integers(2))
                selected = bit if self.sign==1 else 1-bit
            else:
                selected = int(gap > 0.)
            p = .5 if explore else 1.
            self.choices.append(np.r_[k, ch, selected, gap, p, np.log(p), value, f])
        return idx, self.choices[idx][2]*SCALE[ch]


def _predict(spec, ch, features, w, v):
    gap = np.sum(w[ch]*features, axis=1)
    value = np.sum(v[ch]*features, axis=1)
    d = np.flatnonzero(ch==spec["explore"])[:1]
    bit = int(np.random.default_rng([spec["noise"],spec["explore"]]).integers(2))
    return gap, value, d, bit


def credit(z, w, v):
    return checked_credit(z, w, v, _predict)


def checked_credit(z, w, v, predict, *, placement_phases=None):
    import json
    if __package__:
        from .go2_robust_reward import reward, labels
    else:
        from go2_robust_reward import reward, labels

    c = json.loads(str(z["case"]))
    spec = c["robust"]
    h = c["n"]+c.get("tail",220)
    r, t, o = z["rows"], z["robust_targets"], z["rl_options"]
    fault = str(z["fault"])
    cut = not fault and len(t)<h
    if (not z["boot"] or np.any(z["prep"]) or len(z["attempts"]) or
            np.any(z["write"][:,0]!=1.) or np.any(z["write"][:,2:7]) or
            (cut and len(t)!=c.get("training_limit")) or not np.isfinite(o).all()
            or spec["sha256"]!=str(z["rl_checkpoint"])):
        raise ValueError("Unregistered rollout")
    rt = reward(r, z["knee_z"], t, fault=fault, horizon=h, truncated=cut,
                placement_phases=placement_phases)
    if not len(o):
        return dict(empty=True, reward=rt)
    ch = o[:,1].astype(int)
    features = o[:,7:]
    gap, value, d, bit = predict(spec, ch, features, w, v)
    selected = (gap > 0.).astype(int)
    prob = np.ones(len(o))
    if len(d):
        selected[d] = bit if spec["sign"]==1 else 1-bit
        prob[d] = .5
    expected = np.column_stack((selected,gap,prob,np.log(prob),value))
    np.testing.assert_allclose(o[:,2:7],expected,atol=1.e-10,rtol=1.e-10)
    bootstrap = float(value[-1]) if cut else 0.
    data = labels(o,z["rl_index"],r,rt,fault=fault,truncated=cut,bootstrap=bootstrap)
    return dict(data, options=o, reward=rt, empty=not len(d), bootstrap=bootstrap,
                experiment=d, residual_peak=abs(t[:,14:26]).max(),
                limited=float(np.mean(abs(t[:,2:14]-t[:,14:26])>1.e-9)))


def improve(batch, w, v):
    """Fit paired Monte Carlo advantages and values, then act greedily.

    The estimate uses only equal pre-intervention observations. A fall stays
    in the return. Never compare a partial final trajectory to a complete pair.
    """
    pairs = {}
    for c, data in batch:
        if data["empty"] or data["timeout"].any():
            continue
        spec = c["robust"]
        j = int(data["experiment"][0])
        o = data["options"][j]
        k = (spec["noise"], int(o[1]))
        a = int(o[2])
        pair = pairs.setdefault(k, {})
        if a in pair:
            raise ValueError("Duplicate categorical action")
        pair[a] = (o, float(data["returns"][j]))
    examples = [[] for _ in range(len(CHANNELS))]
    for (_, ch), pair in pairs.items():
        if len(pair)!=2:
            continue
        (left, base), (right, active) = pair[0], pair[1]
        np.testing.assert_array_equal(left[7:], right[7:])
        if left[0]!=right[0]:
            raise ValueError("Different moment of treatment")
        examples[ch].append((left[7:], active-base, .5*(active+base)))
    return fit_examples(examples, w, v)


def fit_examples(examples, w, v):
    """Fit each row independently. Leave unobserved parameters unchanged."""
    after, critic = w.copy(), v.copy()
    report = np.zeros((len(examples),4))
    for i, rows in enumerate(examples):
        if not rows:
            continue
        x = np.stack([a for a, _, _ in rows])
        y = np.array([b for _, b, _ in rows])
        m = np.array([b for _, _, b in rows])
        gram = x.T@x + .5*np.eye(x.shape[1])
        after[i] += np.linalg.solve(gram, x.T @ (y-x@w[i]))
        critic[i] += np.linalg.solve(gram, x.T @ (m-x@v[i]))
        report[i] = [len(m), m.mean(), y.mean(), np.sqrt(np.mean((y-x@after[i])**2))]
    if not report[:,0].sum():
        raise ValueError("No complete stochastic pairs")
    return after, critic, report
