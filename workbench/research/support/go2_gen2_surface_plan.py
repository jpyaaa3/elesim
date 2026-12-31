"""Stage-three friction allocation. The map is fixed before any physics runs."""
from math import cos, hypot, sin
from random import Random

from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_robust_factor_design import COMMANDS


def _mode(stream, index, key):
    # Two shuffled Latin squares. Every direction sees each treatment once,
    # and every eight-command batch has two of each, even on a shared plant.
    rank = Random(stream + "/commands").sample(COMMANDS, 8).index(key)
    group, column = divmod(rank, 4)
    rng = Random(f"{stream}/square/{group}")
    rows = rng.sample(range(4), 4)
    modes = rng.sample(("low", "high", "up", "down"), 4)
    return modes[(rows[index] + column) % 4]


def _materials(stream, mode, key):
    def fraction(side):
        seed = f"{stream}/{mode}/{side}"
        rank = Random(seed).sample(COMMANDS, 8).index(key)
        return (rank + Random(f"{seed}/{key}").random()) / 8

    if mode in ("low", "high"):
        u = fraction("uniform")
        mu = .65 + .15*u if mode == "low" else .95 - .15*u
        return mu, mu

    # Leave at least .20 between the two coefficients. Exercise each exact
    # limit once without repeating a uniform map in different partitions.
    a, b = fraction("low"), fraction("high")
    low = .65 if mode == "up" and a < .125 else .65 + .05*a
    high = .95 if mode == "down" and b < .125 else .95 - .05*b
    return (low, high) if mode == "up" else (high, low)


def _plane(key, first_ticks, rng):
    # Integrate constant body vx, vy and yaw rate. Aim along the chord
    # through the first dwell, before a long turn can bend back on itself.
    vx, vy, yaw = velocity(key)
    angle = yaw * min(first_ticks, 350) * .01
    s, c = sin(angle), 1. - cos(angle)
    x, y = (vx*s - vy*c)/yaw, (vy*s + vx*c)/yaw
    length = hypot(x, y)
    nx, ny = x / length, y / length
    # Project the nominal Home foot envelope onto that same world normal.
    # A short lateral dwell leaves much less room than a forward arc.
    home = .280*abs(nx) + .194*abs(ny)
    start = max(home, .39*length)
    if start >= length:
        raise ValueError("insufficient planned travel for a friction boundary")
    return [nx, ny], start + rng.uniform(.12, .25)*(length - start)


def surface_for(*, seed: int, split: str, stratum: str, index: int, key: str,
                first_ticks: int) -> dict:
    """Return only the physical gen2_surface spec for one of 4×8 assignments.

    Use a shared seed, partition and stratum across the four batches. Pass
    the first switch tick for a reversal or the release tick for a steady
    command. Actual per-foot load and boundary exposure require a replay.
    """
    if (type(seed) is not int or type(index) is not int or not 0 <= index < 4
            or not all(isinstance(s, str) and s.strip() for s in (split, stratum))
            or key not in COMMANDS or type(first_ticks) is not int
            or not (80 <= first_ticks <= 300 or first_ticks >= 350)):
        raise ValueError("invalid stage-three surface assignment")
    stream = repr(("surface", seed, split, stratum))
    mode = _mode(stream, index, key)
    before, after = _materials(stream, mode, key)
    normal, offset = [1., 0.], 0.
    if before != after:
        normal, offset = _plane(key, first_ticks, Random(f"{stream}/{mode}/{key}/plane"))
    return dict(normal=normal, offset_m=offset, before=before, after=after)


def mirror(spec):
    """Reflect a world map in y along with its drive and arm command."""
    x, y = spec["normal"]
    return dict(normal=[x, -y or 0.], offset_m=spec["offset_m"],
                before=spec["before"], after=spec["after"])
