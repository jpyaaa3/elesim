"""Public D2 inputs for fixed Home, no object, with and without a reversal.

All clocks are 100 Hz relative to the first walking request. The nominal
center path is a planning aid. Only measured loaded feet can prove exposure.
"""
from hashlib import sha256
import json
import re

import numpy as np

from ..analysis.go2_compound_score import commanded
from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_gen2_surface import surface
from ..experiments.go2_repair_evaluation import controller
from ..experiments.go2_robust_factor_design import COMMANDS
from .go2_gen2_stage_two_development import scene_id
from .go2_gen2_surface_commands import case_for

SEED = 2703227
SPLIT = "surface_unloaded"
STRATA = ("friction", "friction_reverse")


def _prior(exposed):
    # Input identities from the previous ledgers, never trial names or dates.
    seen = set(exposed)
    if any(not isinstance(x, str) or not re.fullmatch("[a-f0-9]{64}", x) for x in seen):
        raise ValueError("invalid prior scene fingerprint")
    return seen


def materialize(stratum, *, exposed=()):
    """Return four eight-direction batches as one independent boot plan."""
    if stratum not in STRATA:
        raise ValueError("unknown unloaded surface stratum")
    seen = _prior(exposed)
    cases = []
    for index in range(4):
        for key in COMMANDS:
            drive = case_for(seed=SEED, split=SPLIT, stratum=stratum, index=index, key=key)
            # Same static support as d2-WQ-432. gen2_ideal already selects
            # the ideal warm start. No moving probe or gen2_first needed.
            case = controller(dict(
                drive, name=f"surface3-{stratum}-{index}-{key}", seed=SEED, split=SPLIT,
                stratum=stratum, analysis_only=True, promote=False, arm_diagnostics=True,
                gen2_stage_two=True, gen2_stage_three=True, gen2_diagonal_catch=True,
                gen2_ideal=True, gen2_walk_support="gravity", gen2_terminal="angular135"), "D2")
            surface(case)
            case["scene"] = scene_id(case)
            if case["scene"] in seen:
                raise ValueError("duplicate or previously exposed surface scene")
            seen.add(case["scene"])
            cases.append(case)
    return cases


def _record(case):
    n = case["n"]
    # Include the zero request at release and all of the Stand tail, as
    # logged in rows[:, 56:59]. The physical scene ID excludes idle padding.
    u = commanded(case, n + case["tail"])
    changes = np.flatnonzero(np.any(np.diff(u, axis=0), axis=1)) + 1
    events = [[int(k), u[k].tolist()] for k in [0, *changes]]
    expected = [[0, velocity(case["key"]).tolist()], *case.get("switch", ()), [n, [0.]*3]]
    if events != expected or not u[:n].any(axis=1).all():
        raise ValueError("unexpected release or command history")
    switch = events[1][0] if len(events) == 3 else None

    # Exact integration of the constant body twist in each sample. Keep
    # the world map unchanged when the translation or yaw rate changes sign.
    normal, offset, mu = surface(case)
    crossings = []
    if mu[0] != mu[1]:
        delta = u[:n, 2] * .01
        midpoint = np.cumsum(delta) - .5*delta
        body = u[:n, 0] + 1j*u[:n, 1]
        step = .01 * body * np.exp(1j*midpoint) * np.sinc(delta/(2*np.pi))
        center = np.r_[0j, np.cumsum(step)]
        side = center.real*normal[0] + center.imag*normal[1] >= offset
        ticks = np.flatnonzero(np.diff(side)) + 1
        if not ticks.size or ticks[0] >= (switch or n):
            raise ValueError("planned boundary misses the first dwell")
        crossings = [dict(tick=k, to="after" if side[k] else "before",
                          from_switch_ticks=None if switch is None else k-switch)
                     for k in ticks.tolist()]
    return dict(name=case["name"], scene=case["scene"], direction=case["key"],
                events=events, command_sha256=sha256(u.astype("<f8").tobytes()).hexdigest(),
                nominal_center_crossings=crossings)


def _digest(cases):
    return sha256(json.dumps(cases, sort_keys=True, allow_nan=False).encode()).hexdigest()


def registered(cases, stratum, *, exposed=()):
    """Reconstruct the plan before accepting inputs from a saved JSON list."""
    if _digest(cases) != _digest(materialize(stratum, exposed=exposed)):
        raise ValueError("changed unloaded surface plan")
    return [_record(c) for c in cases]


def register(*, exposed=()):
    """Return an in-memory ledger. Previous coverage is limited to supplied IDs."""
    prior = _prior(exposed)
    seen = set(prior)
    records, pins = {}, {}
    for stratum in STRATA:
        cases = materialize(stratum, exposed=seen)
        seen.update(c["scene"] for c in cases)
        pins[stratum] = _digest(cases)
        records[stratum] = [_record(c) for c in cases]
    return dict(stage=3, criteria_version=2, analysis_only=True, promote=False,
                seed=SEED, split=SPLIT, exposed=sorted(prior), records=records,
                canonical_sha256=pins)
