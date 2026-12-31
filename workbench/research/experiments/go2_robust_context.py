"""Matched binary corrections for mirrored compound commands, version 3.

No case identifier enters inference. Command geometry selects the parameters,
and only fresh, delivered foot loads can trigger a new stride decision.
"""
from __future__ import annotations

from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .go2_robust_actor import Actor, CHANNELS, FEATURES as BASE
    from .go2_robust_binary import SCALE, checked_credit, fit_examples
else:
    from go2_robust_actor import Actor, CHANNELS, FEATURES as BASE
    from go2_robust_binary import SCALE, checked_credit, fit_examples

VERSION = 3
FAMILIES = ("forward_turn", "reverse_turn", "lateral_same", "lateral_opposite")
DECISIONS = (*CHANNELS, "steer_transfer", "translate_transfer")
FEATURES = (*BASE, "roll_rate", "pitch_rate", "load_drop", "diagonal_rate",
            "load_age", "arm_age", "imu_age", "swing_number", "swing_fore",
            "swing_turn_side", "recheck")
SHAPE = len(FAMILIES)*len(DECISIONS), len(FEATURES)
PLACEMENTS = ("place_FL", "place_FR", "place_RL", "place_RR")


def check(w, v, updates):
    if type(updates) is not int or updates < 0:
        raise ValueError("Invalid update count")
    for item in (w, v):
        if item.shape != SHAPE or item.dtype != np.float64 or not np.isfinite(item).all():
            raise ValueError("Invalid context policy")


def save(path, w, v, updates=0):
    check(w, v, updates)
    path = Path(path)
    with path.open("xb") as stream:
        np.savez(stream, version=VERSION, families=FAMILIES, decisions=DECISIONS, features=FEATURES,
                 authority=SCALE, actor=w, critic=v, updates=updates)
    return sha256(path.read_bytes()).hexdigest()


def load(path, expected):
    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Context policy digest")
    with np.load(path, allow_pickle=False) as data:
        if (data["version"].item() != VERSION or tuple(data["families"]) != FAMILIES
                or tuple(data["decisions"]) != DECISIONS or tuple(data["features"]) != FEATURES
                or not np.array_equal(data["authority"], SCALE)):
            raise ValueError("Wrong context policy")
        w, v, updates = data["actor"], data["critic"], data["updates"].item()
        check(w, v, updates)
        return w, v, updates


def family(f):
    """Read the geometry from the same normalized command recorded for credit."""
    forward, reverse, lateral, yaw, cross = f[1:6]
    if yaw <= 0 or sum(x > 0 for x in (forward, reverse, lateral)) != 1:
        return None
    if forward:
        return 0
    if reverse:
        return 1
    return 2 if cross > 0 else 3


def head(ch, features):
    group = family(features)
    later = features[-1]
    if (group is None or ch not in range(len(CHANNELS)) or later not in (0, 1)
            or (later and ch not in (1, 2))
            or (ch == 4 and (features[-4] not in (.25, .5, .75, 1.)
                            or abs(features[-3]) != 1. or abs(features[-2]) != 1.))
            or (ch != 4 and np.any(features[-4:-1]))):
        raise ValueError("No such compound decision")
    return len(DECISIONS)*group + (len(CHANNELS)+ch-1 if later else ch)


def _draw(spec):
    key = [spec["noise"], spec["explore"], spec["occurrence"]]
    return int(np.random.default_rng(key).integers(2))


def _validate(spec):
    extra = set(spec) - {"mode", "path", "sha256"}
    if spec.get("mode") != "context" or not {"path", "sha256"} <= spec.keys():
        raise ValueError("Invalid context checkpoint")
    if not extra:
        return
    if "window" in extra:
        win = spec["window"]
        if (spec.get("explore") not in (1, 2) or spec.get("occurrence") != 1
                or not isinstance(win, list) or len(win) != 2 or any(type(t) is not int for t in win)
                or win[0] < 0 or win[1]-win[0] != 48):
            raise ValueError("Invalid training intervention window")
        extra.remove("window")
    channel = spec.get("explore")
    count = 4 if channel == 4 else 2 if channel in (1, 2) else 1
    if (extra != {"noise", "sign", "explore", "occurrence"}
            or any(type(spec[k]) is not int for k in extra)
            or spec["sign"] not in (-1, 1) or spec["noise"] < 0
            or spec["explore"] not in range(len(CHANNELS))
            or spec["occurrence"] not in range(count)):
        raise ValueError("Unknown context intervention")


class ContextPolicy(Actor):
    whole_command = True
    feature_names = FEATURES

    def __init__(self, spec):
        _validate(spec)
        self.w, self.v, self.updates = load(spec["path"], spec["sha256"])
        self.sha = spec["sha256"]
        self.explore = spec.get("explore")
        self.sigma = .5 if self.explore is not None else 0.
        self.occurrence = spec.get("occurrence")
        self.window = spec.get("window")
        if self.sigma:
            self.draw = _draw(spec) ^ int(spec["sign"] == -1)
        self.reset()

    def reset(self):
        super().reset()
        self.clocks = []
        self.boundary = None
        self.previous = None
        self.rate = np.zeros(4)
        self.explored = False
        self.placement_active = False
        self.last_phase = None
        self.swing_count = 0

    def observe(self, k, stamp, arm_q, arm_dq, *, stamps=None):
        times = np.asarray(stamps if stamps is not None else (stamp,)*4)
        if (times.shape != (4,) or times.dtype.kind not in "iu" or times[0] != stamp
                or np.any(times > k) or np.any(times < max(0, k-2))
                or (self.clocks and np.any(times < self.clocks[-1]))):
            raise ValueError("Invalid delivered sensor clock")
        super().observe(k, stamp, arm_q, arm_dq)
        self.clocks.append(times.astype(int))

    def update_support(self, k, sample, phase):
        boundary = (self.started, self.released)
        if self.boundary != boundary:
            self.boundary = boundary
            self.confirmed = self.pending = None
            self.seen = set()
            self.last_phase = None
            self.swing_count = 0
        # The fixed landing servo can veto a tentative toe on the next
        # tick. A swing exists only on the second consecutive place_X.
        # Count at 100 Hz even when the 50 Hz feedback basis is zero.
        if phase != self.last_phase:
            self.options.pop(4, None)
            self.placement_active = False
        elif phase in PLACEMENTS and not self.placement_active:
            self.swing_count += 1
            self.placement_active = True
        self.last_phase = phase
        stamp = self.clocks[-1][1]
        p = np.maximum(0., sample.loads[0].astype(float))
        if self.previous is not None:
            last, old = self.previous
            if stamp == last:
                if not np.array_equal(p, old):
                    raise ValueError("Different loads at one capture time")
                return
            self.rate = (p-old)/(stamp-last)
        self.previous = stamp, p
        if self.released is not None or stamp < self.started:
            return
        # A single strike, a dangling partner, or one repeated observation
        # cannot confirm transfer. No assumption about the gait period.
        diagonal = None
        for a, b in ((0, 3), (1, 2)):
            if min(p[a], p[b]) > 5. and p[a]+p[b] >= .65*p.sum():
                diagonal = a
        if diagonal is not None and diagonal == self.pending:
            if self.confirmed is not None and self.confirmed != diagonal:
                for ch in (1, 2):
                    self.options.pop(ch, None)
            self.confirmed = diagonal
        self.pending = diagonal

    def features(self, k, s, side):
        f = super().features(k, s, side)
        if family(f) is None:
            # A pure pivot, single-axis command or three-axis command has no
            # matched data in this fit. Preserve its fixed controller.
            return None
        a, b, c, d = self.rate
        ages = (k-self.clocks[-1][1:])/2.
        placement = (0., 0., 0.)
        if self.placement_active:
            if self.swing_count > 4:
                raise ValueError("More than four swings in one landing")
            leg = PLACEMENTS.index(self.last_phase)
            placement = (self.swing_count/4., 1. if leg < 2 else -1.,
                         side if leg % 2 == 0 else -side)
        return np.clip(np.r_[f, side*s.omega[0, 0], s.omega[0, 1],
                             -min(0., self.rate.min())/75., side*(a+d-b-c)/150., ages,
                             placement], -1., 1.)

    def choose(self, k, ch, f):
        idx = self.options.get(ch)
        if idx is None:
            recheck = ch in (1, 2) and ch in self.seen
            x = np.r_[f, float(recheck)]
            i = head(ch, x)
            gap, value = self.w[i] @ x, self.v[i] @ x
            # Only the stochastic training override knows the intervention
            # window. It cannot force a decision or change a feature.
            event = self.swing_count-1 if ch == 4 else int(recheck)
            explore = (not self.explored and ch == self.explore and event == self.occurrence
                       and (self.window is None or self.window[0] <= k < self.window[1]))
            self.explored |= explore
            selected = self.draw if explore else int(gap > 0.)
            p = .5 if explore else 1.
            idx = len(self.choices)
            self.choices.append(np.r_[k, ch, selected, gap, p, np.log(p), value, x])
            self.options[ch] = idx
            self.seen.add(ch)
            self.channel_count[ch] += 1
        return idx, self.choices[idx][2]*SCALE[ch]

    def export(self):
        return dict(super().export(), rl_clock=np.asarray(self.clocks, dtype=int).reshape(-1, 4))


def _predict(spec, ch, features, w, v, *, ticks, phases):
    if features.shape != (len(ch), len(FEATURES)):
        raise ValueError("Wrong context features")
    ids = [head(i, x) for i, x in zip(ch, features)]
    gap = np.array([w[i] @ x for i, x in zip(ids, features)])
    value = np.array([v[i] @ x for i, x in zip(ids, features)])
    # Reconstruct the four placement ordinals from the original servo
    # trace, including placements with no available feedback direction.
    same = np.r_[False, phases[1:] == phases[:-1]] & np.isin(phases, PLACEMENTS)
    starts = same & ~np.r_[False, same[:-1]]
    sequence = starts.cumsum()
    swings = sequence-np.maximum.accumulate(np.where(phases == "walk", sequence, 0))
    mask = ch == 4
    at = ticks[mask]
    if (not same[at].all() or not np.array_equal(features[mask, -4]*4., swings[at])
            or len(np.unique(sequence[at])) != len(at)):
        raise ValueError("Mislabeled or repeated swing decision")
    event = np.where(mask, features[:, -4]*4.-1., features[:, -1])
    eligible = (ch == spec["explore"]) & (event == spec["occurrence"])
    if "window" in spec:
        lo, hi = spec["window"]
        eligible &= (ticks >= lo) & (ticks < hi)
    d = np.flatnonzero(eligible)[:1]
    return gap, value, d, _draw(spec)


def credit(z, w, v):
    spec = json.loads(str(z["case"]))["robust"]
    _validate(spec)
    o, phases = z["rl_options"], z["robust_phase"]
    if ("explore" not in spec or np.any(o[:, :2] % 1)
            or np.any(o[:, 0] < 0) or np.any(o[:, 0] >= len(phases))):
        raise ValueError("Missing or malformed action index")
    predict = partial(_predict, ticks=o[:, 0].astype(int), phases=phases)
    data = checked_credit(z, w, v, predict, placement_phases=phases)
    if data["empty"]:
        return data
    j = int(data["experiment"][0])
    tick = int(data["start"][j])
    # Hash the entire prefix including pre-write state and base target. This
    # information belongs only to the offline pairing audit, never to the actor.
    prefix = sha256()
    for field in ("rows", "robust_feedback", "rl_sensors", "rl_clock", "robust_phase"):
        prefix.update(z[field][:tick+1].tobytes())
    prefix.update(z["write"][:tick].tobytes())
    prefix.update(z["robust_targets"][tick, 26:38].tobytes())
    active = np.repeat(z["rl_index"][:, spec["explore"]] == j, 2)[:len(phases)]
    active &= phases == phases[tick]
    active &= np.all(z["rows"][:-1, 56:59] == z["rows"][tick, 56:59], axis=1)
    if "window" in spec:
        active[spec["window"][1]:] = False
    return dict(data, prefix=np.frombuffer(prefix.digest(), dtype=np.uint8),
                writes=z["write"][tick:, 7:].copy(),
                active=active[tick:], phase=np.asarray(phases[tick]))


def _common(case):
    # A truncated last trial is always excluded. A real fall is retained,
    # even if its mate has a different remaining step allowance.
    common = {k: v for k, v in case.items() if k not in ("name", "training_limit")}
    common["robust"] = {k: v for k, v in case["robust"].items() if k != "sign"}
    return common


def matched(batch, *, effects=None):
    """Only credit a matched action if it reached a motor during that action."""
    pairs = {}
    reasons = ["missing_mate"]*len(batch)
    for index, (case, data) in enumerate(batch):
        spec = case["robust"]
        _validate(spec)
        pair = pairs.setdefault(spec["noise"], {})
        if spec["sign"] in pair:
            raise ValueError("Duplicate pair member")
        pair[spec["sign"]] = index
        if data["empty"]:
            reasons[index] = "decision_unreached"
        elif data["timeout"].any():
            reasons[index] = "budget_cut"
    examples = [[] for _ in range(SHAPE[0])]
    for pair in pairs.values():
        if len(pair) != 2:
            continue
        a, b = pair[1], pair[-1]
        (ca, left), (cb, right) = batch[a], batch[b]
        if _common(ca) != _common(cb):
            raise ValueError("Different external inputs in a pair")
        if reasons[a] != "missing_mate" or reasons[b] != "missing_mate":
            continue
        ia, ib = int(left["experiment"][0]), int(right["experiment"][0])
        x, y = left["options"][ia], right["options"][ib]
        if (ia != ib or not np.array_equal(left["prefix"], right["prefix"])
                or not np.array_equal(x[:2], y[:2]) or not np.array_equal(x[3:], y[3:])
                or {x[2], y[2]} != {0., 1.} or x[4] != .5):
            raise ValueError("Mismatched pre-action state, timing or draw")
        n = min(len(left["writes"]), len(right["writes"]))
        diff = np.flatnonzero(np.any(left["writes"][:n] != right["writes"][:n], axis=1))
        if not len(diff) or not (left["active"][diff[0]] and right["active"][diff[0]]):
            reasons[a] = reasons[b] = "no_motor_effect"
            continue
        i = head(int(x[1]), x[7:])
        p, q = left["returns"][ia], right["returns"][ib]
        examples[i].append((x[7:], (p-q)*(2*x[2]-1.), .5*(p+q)))
        reasons[a] = reasons[b] = ""
        if effects is not None:
            effects.append(dict(direction=ca["key"], target=target_name(ca["robust"]),
                                pair=ca["robust"]["noise"], phase=str(left["phase"]),
                                chosen=int(x[0]), motor=int(x[0]+diff[0])))
    return examples, reasons


def improve(batch, w, v):
    examples, _ = matched(batch)
    return fit_examples(examples, w, v)


def target_name(spec):
    ch = spec["explore"]
    if ch == 4:
        return "place_" + str(spec["occurrence"]+1)
    if "window" in spec:
        start = spec["window"][0]
        return CHANNELS[ch] + "_transfer_" + {0: "early", 112: "mid"}.get(start, "late")
    return CHANNELS[ch] + ("_transfer" if spec["occurrence"] else "")


def coverage(schedule, batch, stats):
    """Separate scheduled pairs, reached actions and pairs used in the fit."""
    effects = []
    examples, reasons = matched(batch, effects=effects)
    fitted = np.array([len(group) for group in examples])
    if not np.array_equal(stats[:, 0], fitted):
        raise ValueError("Update statistics differ from delivered pairs")
    by_direction = {}
    for row in schedule:
        spec = row["robust"]
        name = target_name(spec)
        cell = by_direction.setdefault(row["key"], {}).setdefault(
            name, dict(planned_pairs=0, attempted_trials=0, reached_trials=0, used_pairs=0))
        if not row["train_reserve"] and spec["sign"] == 1:
            cell["planned_pairs"] += 1
    for (row, data), reason in zip(batch, reasons, strict=True):
        spec = row["robust"]
        name = target_name(spec)
        cell = by_direction[row["key"]][name]
        cell["attempted_trials"] += 1
        cell["reached_trials"] += int(not data["empty"])
        cell["used_pairs"] += int(not reason and spec["sign"] == 1)
    missing = [[key, name] for key, cells in by_direction.items()
               for name, cell in cells.items() if cell["planned_pairs"] and not cell["used_pairs"]]
    return dict(directions=by_direction, missing=missing, fitted_pairs=int(fitted.sum()), effects=effects,
                discarded={s: reasons.count(s) for s in sorted(set(reasons)) if s})
