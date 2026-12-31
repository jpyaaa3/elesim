"""Teacher96 §5.2. Prepare approved causal windows and compute one BC loss.

No acquisition, rollout, optimization or serialization. The acquisition verifier
must register the exact bytes of a new, independent teacher episode and a replay
witness. The public pilot, even its old 'train' split, is never a BC source.

Teacher NPZ fields are listed below. T includes the uninterrupted preparation
history. 'realized' and 'limited' describe the completed physical tick, including
held outputs. 'chosen', 'executed' and 'saturated' refer to the decision tick
(consumption of an event is credited back to that decision). The replay NPZ
binds the teacher digest, final actuator writes and T+1 physical-state digests.
Only Encoder.step receives observations. Labels and identities stay separate.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import numpy as np
import torch

from . import go2_teacher96_student as s

SCHEMA = "teacher96.training.v1"
EVENTS = ("first_move", "switch", "first_stop", "restart", "final_stop")
BATCH_SIZE = 32
WITNESS = {"schema", "tick", "motor", "position", "state_sha256"}
IDENTITY = {"split", "scene", "family", "lineage", "verdict", "event", "event_tick"}
BITS = dict(valid=(4,), support=(4,), eligible=(9,), chosen=(9,), executed=(9,),
            saturated=(9,), limited=(9,), joint_valid=(), map_support=(4,), position=())
VALUES = dict(feedback=(52,), arm_q=(4,), arm_dq=(4,), sensor_stamps=(4,), realized=(9,),
              action=(9,), motor=(12,), joint_map=(12, 9))
OPTIONAL = {"planned_leg", "swing_event", "cts_phase", "goal_stamp", "arm_goal"}


@dataclass(frozen=True)
class Evidence:
    approval: s.Approval
    teacher: bytes
    replay: bytes


@dataclass(frozen=True)
class Window:
    """Sample identifier, never a model input. Ticks are physical, not offsets."""
    source: str
    first_tick: int


@dataclass
class _Episode:
    record: s.Approval
    event: str
    data: dict
    starts: tuple[int, ...]


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _read(raw, mandatory, optional=()):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        keys = set(z.files)
        _require(len(z.files) == len(keys) and mandatory <= keys <= mandatory.union(optional),
                 "unexpected teacher or witness fields")
        _require(z["schema"].shape == () and str(z["schema"]) == SCHEMA, "wrong training schema")
        return {k: z[k] for k in keys}


def _admit(registry, pair, public):
    rec = pair.approval
    _require(isinstance(rec, s.Approval) and rec.source not in public and rec.replay not in public
             and type(pair.teacher) is bytes and type(pair.replay) is bytes
             and sha256(pair.teacher).hexdigest() == rec.source
             and sha256(pair.replay).hexdigest() == rec.replay, "public or unbound evidence")
    # Use the existing verifier before decoding or aggregating even one feature.
    empty = np.zeros((s.WINDOW, 9), dtype=bool)
    registry.labels(rec, chosen=empty, executed=empty, saturated=empty,
                    action=empty.astype(float), first_tick=0)
    d = _read(pair.teacher, WITNESS | IDENTITY | set(BITS) | set(VALUES) | {"phase", "central"}, OPTIONAL)
    replay = _read(pair.replay, WITNESS | {"teacher_sha256"})
    _require(str(replay["teacher_sha256"]) == rec.source and all(
        d[key].dtype == replay[key].dtype and np.array_equal(d[key], replay[key]) for key in WITNESS),
        "teacher and replay differ")
    _require(all(d[k].shape == () for k in IDENTITY) and str(d["split"]) == "train"
             and str(d["event"]) in EVENTS and d["event_tick"].dtype.kind in "iu"
             and all(str(d[k]) == getattr(rec, k) for k in ("scene", "family", "lineage", "verdict")),
             "unverified split, event or lineage")
    t = d["tick"]
    _require(t.ndim == 1 and len(t) >= s.WINDOW and t.dtype.kind == "i"
             and np.array_equal(t, int(t[0])+np.arange(len(t))), "non-contiguous episode")
    n = len(t)
    _require(d["state_sha256"].shape == (n+1,) and all(s._pin(v) for v in d["state_sha256"]),
             "missing physical state evidence")
    for name, shape in BITS.items():
        s._bits(d[name], (n, *shape))
    for name, shape in VALUES.items():
        d[name] = s._finite(d[name], (n, *shape))
    _require(d["phase"].shape == (n,) and d["central"].shape == (n, 6)
             and d["central"].dtype.kind == "f" and not np.isinf(d["central"]).any(),
             "invalid phase or central wrench")
    for key in ("planned_leg", "swing_event", "goal_stamp"):
        if key in d:
            _require(d[key].shape == (n,) and d[key].dtype.kind == "i", "invalid planner clock")
    _require(("goal_stamp" in d) == ("arm_goal" in d), "arm target needs a delivery timestamp")
    if "arm_goal" in d:
        d["arm_goal"] = s._finite(d["arm_goal"], (n, 4))
    if "cts_phase" in d:
        d["cts_phase"] = s._finite(d["cts_phase"], (n,))
    return d


def _encode(d):
    tick = d["tick"]
    encoder = s.Encoder(int(tick[0]))
    frames = []
    for i, k in enumerate(tick):
        kwargs = {k: d[k][i] for k in ("feedback", "arm_q", "arm_dq", "sensor_stamps",
                                        "valid", "support", "eligible", "phase")}
        if "cts_phase" in d:
            kwargs["cts_phase"] = d["cts_phase"][i]
        for name in ("planned_leg", "swing_event"):
            if name in d and d[name][i] != -1:
                kwargs[name] = int(d[name][i])
        if "goal_stamp" in d:
            kwargs["delivered_arm_goal"] = (int(d["goal_stamp"][i]), d["arm_goal"][i])
        frames.append(encoder.step(int(k), **kwargs,
                                   previous_residual=d["realized"][i-1] if i else np.zeros(9),
                                   limited=d["limited"][i-1] if i else np.zeros(9, bool)))
    d["features"] = np.stack([f.features for f in frames])
    d["decision"] = np.stack([f.decision for f in frames])
    # The causal encoder can veto a stale or insufficiently supported foot.
    offset = sum(list(s.WIDTHS.values())[:list(s.WIDTHS).index("supports")])
    support = d["features"][:, offset:offset+4].astype(bool)
    d["joint_valid"] &= np.all(support == d["map_support"], axis=1)
    d["wrench"], d["wrench_valid"] = s.wrench_supervision(d["central"])


def _episode(registry, pair, public):
    d = _admit(registry, pair, public)
    _encode(d)
    _require(not (d["chosen"] & ~d["decision"]).any()
             and not (d["executed"] & ~d["chosen"]).any()
             and not d["action"][~d["chosen"]].any()
             and np.all(np.abs(d["action"]) <= s.LIMITS) and np.all(d["action"][:, 8] >= 0.)
             and (pair.approval.verdict != "preserve" or not d["action"].any()),
             "invalid teacher decision or nonzero preservation target")
    # Exactly one nominated event per family. Never pad across a reset, and
    # require the event itself to fall inside the supervised 48-tick suffix.
    index = int(d["event_tick"])-int(d["tick"][0])
    first = max(0, index-s.WINDOW+1)
    last = min(len(d["tick"])-s.WINDOW, index-s.BURN_IN)
    active = (d["executed"] & ~d["saturated"]).any(axis=1)
    starts = tuple(i for i in range(first, last+1) if active[i+s.BURN_IN:i+s.WINDOW].any())
    _require(starts, "no active full causal window for this event")
    return _Episode(pair.approval, str(d["event"]), d, starts)


def _scale(episodes):
    """Only verified training episodes, each family once regardless of overlap."""
    count, total, square = np.zeros((3, 12))
    for ep in episodes:
        d = ep.data
        n = d["wrench_valid"].sum(axis=0)
        count += n > 0
        total += d["wrench"].sum(axis=0)/np.maximum(n, 1)
        square += np.square(d["wrench"]).sum(axis=0)/np.maximum(n, 1)
    mean = total/np.maximum(count, 1)
    variance = np.maximum(square/np.maximum(count, 1)-mean**2, 0.)
    good = (count > 0) & (variance > 1.e-12)
    _require(np.isfinite(mean).all() and np.isfinite(variance).all(), "invalid wrench scale")
    return mean, np.sqrt(np.where(good, variance, 1.)), good


class Batches:
    """An in-memory corpus of verified independent episodes, with no file writer."""

    def __init__(self, registry, pairs):
        _require(type(registry) is s.TrainingRegistry, "training registry required")
        self.registry = registry
        public = s.public_sources()
        self._episodes = {}
        seen = set()
        for pair in pairs:
            ep = _episode(registry, pair, public)
            _require(ep.record.family not in seen, "duplicate family")
            seen.add(ep.record.family)
            self._episodes[ep.record.source] = ep
        _require(seen, "empty training corpus")
        self.mean, self.std, self.available = _scale(self._episodes.values())

    def sample(self, *, seed, size=BATCH_SIZE):
        """Round robin over shuffled event groups, each family at most once."""
        _require(type(size) is int and 0 < size <= BATCH_SIZE, "invalid BC batch size")
        rng = np.random.default_rng(seed)
        groups = defaultdict(list)
        for key in sorted(self._episodes):
            groups[self._episodes[key].event].append(key)
        for group in groups.values():
            rng.shuffle(group)
        result = []
        while len(result) < min(size, len(self._episodes)):
            events = sorted(k for k, g in groups.items() if g)
            rng.shuffle(events)
            for event in events:
                source = groups[event].pop()
                ep = self._episodes[source]
                first = int(ep.data["tick"][rng.choice(ep.starts)])
                result.append(Window(source, first))
                if len(result) == size:
                    break
        return tuple(result)

    def _loss(self, policy, window):
        _require(isinstance(window, Window) and window.source in self._episodes
                 and type(window.first_tick) is int, "unregistered window")
        ep = self._episodes[window.source]
        d = ep.data
        start = window.first_tick-int(d["tick"][0])
        _require(start in ep.starts, "window outside registered event")
        span = slice(start, start+s.WINDOW)
        target, active = self.registry.labels(ep.record, first_tick=window.first_tick,
            **{k: d[k][span] for k in ("chosen", "executed", "saturated", "action")})
        device = policy.approved.device

        def tensor(x):
            return torch.as_tensor(x, device=device,
                                   dtype=torch.bool if x.dtype == bool else policy.actor.weight.dtype)[None]

        # Rebuild memory with current weights and actual earlier observations.
        # No future frames and no gradients across the first 16 window ticks.
        split = start+s.BURN_IN
        def predict(part, memory=None):
            return policy(tensor(d["features"][part]), tensor(d["decision"][part]),
                          first_tick=int(d["tick"][part.start]), hidden=memory)
        with torch.no_grad():
            prefix = predict(slice(0, split))
        suffix = predict(slice(split, span.stop), prefix.hidden)
        def joined(key):
            return torch.cat((getattr(prefix, key)[:, -s.BURN_IN:], getattr(suffix, key)), dim=1)
        output = s.PolicyOutput(suffix.hidden, *(joined(k) for k in
            ("wrench", "log_variance", "value", "latent", "action", "decision")))
        valid = d["wrench_valid"][span] & self.available
        normalized = np.where(valid, (d["wrench"][span]-self.mean)/self.std, 0.)
        return ep.event, s.imitation_loss(output, tensor(target), tensor(active),
            joint_map=tensor(d["joint_map"][span]), joint_valid=tensor(d["joint_valid"][span]),
            wrench=tensor(normalized), wrench_valid=tensor(valid), verdict=ep.record.verdict)

    def loss(self, policy, windows):
        """One scalar, without backward or an optimizer. Equal group means
        prevent frequent events from dominating an incomplete final batch.
        """
        windows = tuple(windows)
        _require(0 < len(windows) <= BATCH_SIZE and len({w.source for w in windows}) == len(windows),
                 "empty, oversized or repeated family batch")
        grouped = defaultdict(list)
        for window in windows:
            event, value = self._loss(policy, window)
            grouped[event].append(value)
        result = torch.stack([torch.stack(v).mean() for v in grouped.values()]).mean()
        _require(torch.isfinite(result), "nonfinite BC loss")
        return result
