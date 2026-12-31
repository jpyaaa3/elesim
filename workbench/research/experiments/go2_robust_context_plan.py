"""Matched training pairs for the seven feedback channels on the common D2 path."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from .go2_repair_evaluation import controller
from .go2_robust_actor import CHANNELS
from .go2_robust_plan import DIRECTIONS, SEEDS
from .go2_robust_routes import fixed_support


_EXPOSED = (
    "N-settle-X1-AQ", "N-lead-X1-AQ", "N-settle-X1-SE",
    "N-random-X2-DE", "N-random-X2-SE", "N-random-X2-SQ",
)
_FOCUS = ("N-settle-X1-AQ", "N-random-X2-DE")
_BLOCKS = (("launch", "steer", "translate"), ("brake", "place", "settle", "footprint"))
_MIRRORS = (("WQ", "WE"), ("SQ", "SE"), ("AE", "DQ"))


def _target(seed, key, anchor, channel, occurrence, n):
    """Stratify the existing pairs without changing physics or noise draws.

    Only the training override receives a time window. No cached decision
    is invalidated by a clock. Missed events stay missing.
    """
    if not occurrence and channel != 4:
        return dict(occurrence=0)
    shift = SEEDS.index(seed)
    if key in ("AQ", "DE"):
        slot = _FOCUS.index(anchor) if anchor in _FOCUS else 2
        # The exposed impact and final stance occupy swings two and four.
        swing = (1, 3, 0 if key == "AQ" else 2)[slot]
        band = slot + (key == "DE")
    else:
        group = next(i for i, pair in enumerate(_MIRRORS) if key in pair)
        side = _MIRRORS[group].index(key)
        swing = ((0, 2), (0, 3), (1, 2))[(group+shift) % 3][side ^ shift]
        band = group+side
    if channel == 4:
        return dict(occurrence=swing)
    # The 100..109 impulse and up to two ticks of sensor delay end by 112.
    start = (0, 112, n-48)[(band+shift+channel-1) % 3]
    return dict(occurrence=1, window=[start, start+48])


def _anchors(root):
    source = json.loads((Path(root) / "jg05/plans/jg05.json").read_text())
    zero = [c for c in source if c["robust"]["mode"] == "zero"]
    by_name = {c["condition"]: c for c in zero}
    if len(zero) != len(_EXPOSED) or set(by_name) != set(_EXPOSED):
        raise ValueError("Expected the six exposed jg05 conditions exactly once")
    for name, c in by_name.items():
        _, _, domain, key = name.split("-")
        moving = domain == "X2"
        if (c["split"] != "development" or c["path"] != "D2" or c["key"] != key
                or c["domain"] != domain or c["dynamic"] is not moving
                or c["pose"] != ("home" if moving else "capture")
                or c["arm_certificate"]["accepted"] is not True
                or type(c["n"]) is not int or c["n"] < 350):
            raise ValueError(f"Invalid development condition {name}")
    return by_name


def _assignments(rng, channels):
    """Cross both difficult physical settings with both signs of lateral travel."""
    other = [k for k in DIRECTIONS if k not in ("AQ", "DE")]
    static = [a for a in _EXPOSED if a not in _FOCUS and "-X1-" in a]
    moving = [a for a in _EXPOSED if a not in _FOCUS and "-X2-" in a]
    pairs = []
    decision = 0
    for channel in channels:
        ch = CHANNELS.index(channel)
        for occurrence in range(2 if channel in ("steer", "translate") else 1):
            # Every decision sees all six anchors before the focused repeats.
            rng.shuffle(other)
            # Fix the duration multiset across both training seeds, including
            # the two extra draws. Permute which command gets which source.
            extra = [static[decision % len(static)], moving[decision % len(moving)]]
            decision += 1
            rng.shuffle(extra)
            pairs.extend((key, a, ch, occurrence) for key, a in zip(other, _EXPOSED, strict=True))
            for key, anchor in zip(("AQ", "DE"), extra, strict=True):
                pairs.append((key, anchor, ch, occurrence))
                pairs.extend((key, a, ch, occurrence) for a in _FOCUS)
    rng.shuffle(pairs)
    return pairs


def _case(anchor, key, randomized, noise_seed):
    # Rebuild reflection, scales and braking from the actual command. No stored
    # development overlay or original direction may change the controller.
    physical = dict(pose="home", dynamic=False, mu=1., gain=1., delay=0,
                    gyro_sigma=0., push=0., domain="train")
    if randomized:
        physical = {k: anchor[k] for k in (*physical, "arm_certificate")}
    case = dict(physical, key=key, n=anchor["n"], seed=anchor["seed"],
                noise_seed=noise_seed, group="train", split="train")
    return fixed_support(controller(case, "D2"))


def _varied(case, anchor, channel, occurrence, axes, rng):
    """Keep the actual impact on the two exposed failures, even on the mirror.

    For each decision, the remaining eight pairs get independent continuous
    draws and a shuffled, balanced set of world-frame forces. The policy and
    the opposing member of a pair cannot change this draw.
    """
    if case['key'] in ('AQ', 'DE') and anchor in _FOCUS:
        return dict(case, train_push_axis=('+y', '-y')[_FOCUS.index(anchor)])
    index = channel, occurrence
    if index not in axes:
        axes[index] = rng.permutation(['+x', '-x', '+y', '-y']*2).tolist()
    return dict(case, train_push_axis=axes[index].pop(), mu=rng.uniform(.93, 1.07),
                gain=rng.uniform(.95, 1.025), delay=int(rng.integers(1, 3)),
                gyro_sigma=rng.uniform(.004, .012), push=rng.uniform(.50, .90)/1.9803112030029297)


def contextual(root, seed, randomized, initial):
    """Build walk and stop updates from exposed development data, in memory.

    A pair changes only the sign of one decision. The worker stops at the
    primary tick budget, reaching reserve rows only after early termination.
    """
    if seed not in SEEDS or type(randomized) is not bool:
        raise ValueError("Unknown training branch")
    if not isinstance(initial, str) or not re.fullmatch("[0-9a-f]{64}", initial):
        raise ValueError("Expected an initial checkpoint digest")
    anchors = _anchors(root)
    branch = ("dr-" if randomized else "nominal-") + str(seed)
    rows = []
    for block, channels in enumerate(_BLOCKS):
        order, spare, sensor, physics = np.random.SeedSequence([seed, block, 914]).spawn(4)
        primary = _assignments(np.random.default_rng(order), channels)
        reserve = _assignments(np.random.default_rng(spare), channels)
        rng = np.random.default_rng(sensor)
        draws = np.random.default_rng(physics)
        budget = sum(2 * (anchors[a]["n"] + 220) for _, a, _, _ in primary)
        for slot, (key, a, ch, occurrence) in enumerate(primary + reserve):
            if slot in (0, len(primary)):
                axes = {}
            case = _case(anchors[a], key, randomized, int(rng.integers(1, 10**8)))
            if randomized:
                case = _varied(case, a, ch, occurrence, axes, draws)
            case.update(film=False, branch=branch, train_block=block, train_budget=budget,
                        train_slot=slot, train_reserve=slot >= len(primary))
            # Keep decision IDs unique even when an anchor is sampled twice.
            spec = dict(mode="context", path="/trial/plans/initial.npz", sha256=initial,
                        noise=1000 * seed + len(rows) // 2, explore=ch,
                        **_target(seed, key, a, ch, occurrence, case["n"]))
            for sign in (1, -1):
                name = f"{branch}-b{block}-p{slot}-s{int(sign > 0)}"
                rows.append(dict(case, name=name, robust=dict(spec, sign=sign)))
    return rows
