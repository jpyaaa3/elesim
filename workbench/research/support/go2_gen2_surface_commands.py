"""Deterministic 100 Hz drive inputs for the three stage-three strata.

One command and one map per physical scene, shared by all policy roles.
The caller still has to attach a certified plant and trajectory to a carried
scene and register its final identity before running it.
"""
from random import Random

from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_robust_factor_design import COMMANDS
from .go2_gen2_criteria import registered
from .go2_gen2_surface_plan import surface_for


STRATA = ("friction", "friction_load_arm", "friction_reverse")
_REVERSE = str.maketrans("WSAD", "SWDA")
_TURN = str.maketrans("QE", "EQ")


def _tick(stream, index, key, *, start=0, steady=None):
    """Balance command and release ticks over both halves of the CTS clock."""
    rng = Random(stream)
    row = rng.sample(range(4), 4).index(index)
    col = rng.sample(COMMANDS, 8).index(key)
    # The first three rows cover all 24 nominal phases. The fourth offsets
    # the direction within the first eight and samples the other 100 Hz tick.
    phase = (rng.randrange(24) + 8*row + (col + 2*row) % 8) % 24
    parity = (rng.randrange(2) + row + col) % 2
    if steady is None:
        # Each direction samples all four 0.8–3.0 s dwell bands, before
        # and after its switch. Every band contains a full 48-tick cycle.
        band = (row + col//2) % 4
        lo, hi = 80 + 55*band, 134 + 55*band if band < 3 else 300
    else:
        lo, hi = steady
    first = start + lo
    return rng.choice(range(first + (2*phase + parity - first) % 48, start + hi + 1, 48))


def _next_key(stream, index, key):
    # In each batch, one of Q/E per W/S/A/D changes its yaw sign and
    # the other reverses translation. Flip the assignment in two batches.
    rng = Random(stream)
    positive = (rng.choice("WS"), rng.choice("AD"))
    turn = (key[0] in positive) == (key[1] == "Q")
    if index in rng.sample(range(4), 2):
        turn = not turn
    return key.translate(_TURN if turn else _REVERSE)


def command_for(*, seed: int, split: str, stratum: str, index: int, key: str) -> dict:
    """Return the drive portion of a case for one of four eight-key batches."""
    if (type(seed) is not int or not isinstance(split, str) or not split.strip()
            or stratum not in STRATA or type(index) is not int or not 0 <= index < 4
            or key not in COMMANDS):
        raise ValueError("invalid stage-three drive assignment")
    stream = repr(("surface_commands", seed, split, stratum))
    if stratum == "friction_reverse":
        at = _tick(stream + "/switch", index, key)
        n = _tick(stream + "/release", index, key, start=at)
        target = velocity(_next_key(stream + "/axis", index, key)).tolist()
        # The v2 scorer uses the final 50 ticks of each uninterrupted dwell.
        return dict(key=key, n=n, switch=[[at, target]])
    # Steady commands need the complete standard tracking window [150, 350).
    # The longer horizon accommodates a 100 mm quintic rail round trip at
    # the reference 0.1072885 m/s² acceleration limit. Check each path again.
    bounds = (470, 517) if stratum == "friction_load_arm" else (350, 500)
    return dict(key=key, n=_tick(stream + "/release", index, key, steady=bounds))


def case_for(*, seed: int, split: str, stratum: str, index: int, key: str) -> dict:
    """Pair the drive with the precommitted map and the v2 stopping horizon."""
    args = dict(seed=seed, split=split, stratum=stratum, index=index, key=key)
    drive = command_for(**args)
    first = drive["switch"][0][0] if "switch" in drive else drive["n"]
    return registered(dict(drive, gen2_surface=surface_for(**args, first_ticks=first)))
