"""Unsigned stage-three D2 practice inputs. No actors, rollouts or updates."""
from functools import lru_cache
from random import Random

from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_gen2_surface import surface
from ..experiments.go2_repair_evaluation import controller
from .go2_gen2_stage_two_development import scene_id
from .go2_gen2_surface_commands import _next_key
from .go2_gen2_surface_plan import _plane
from . import go2_gen2_surface_unloaded as public


# Per direction mean and largest symmetric offset, before the common 300
# ticks of braking/Stand. Even a partial group of four has the same mean.
_CLOCKS = {"friction": (380, 30), "friction_reverse": (310, 140),
           "edge": (540, 60), "retain": (420, 70)}


def _stream(seed, epoch, kind):
    if any(type(n) is not int or n < 0 for n in (seed, epoch)):
        raise ValueError("invalid surface practice seed or epoch")
    return f"surface-practice/{kind}/{seed}/{epoch}"


def materials(seed, epoch, kind):
    """Return eight (before, after) pairs, ordered expanded, previous, full.

    Each adjacent pair has a uniform map and a boundary. Both neighboring
    durations should add to the same sum for the exact 4/2/2 tick mix.
    """
    if kind not in ("friction", "friction_reverse", "edge", "carry-G", "carry-H"):
        raise ValueError("unknown surface material group")
    rng = Random(_stream(seed, epoch, kind) + "/materials")

    def pair(bounds, low, up):
        # Sample in millionths. Never round a changed floor to nominal .8.
        lo, hi = bounds
        u = (800000 + (-1 if low else 1)*rng.randint(lo, hi)) / 1e6
        # The previous band spans only .112. In the wider bands keep
        # at least .20 contrast across the plane, as in the public probes.
        near = max(lo, 100001) if hi >= 100001 else lo
        a = (800000 - rng.randint(near, hi)) / 1e6
        b = (800000 + rng.randint(near, hi)) / 1e6
        output = [(u, u), (a, b) if up else (b, a)]
        rng.shuffle(output)
        return output

    bands = [(56001, 150000)]*2 + [(1, 56000), (1, 150000)]
    if kind == "edge":
        bands = [(150000, 150000)]*4
    result = []
    for i in (0, 2):
        low, up = rng.choice((True, False)), rng.choice((True, False))
        result.extend(pair(bands[i], low, up))
        result.extend(pair(bands[i+1], not low, not up))
    return result


@lru_cache(maxsize=1)
def _public_scenes():
    return frozenset(c["scene"] for s in public.STRATA for c in public.materialize(s))


def _keys(kind, rng):
    # Each half contains W/S/A/D and both yaw signs. In a reversal half
    # the common next-key selector flips one translation per axis and
    # one turn per sign. Rotate the assignment before allocating materials.
    turns = rng.sample("QE", 2)
    straight = (rng.choice("WS"), rng.choice("AD"))
    for half in range(2):
        row = []
        for i, axis in enumerate(("WS", "AD")):
            for key in axis:
                pure = kind == "retain" and (key == straight[i]) != bool(half)
                row.append(key if pure else key + turns[i ^ half])
        rng.shuffle(row)
        yield from row


def _durations(kind, maps, rng, *, excluded=()):
    mean, width = (495, 22) if kind in ("carry-G", "carry-H") else _CLOCKS[kind]
    # Complementary offsets keep every two scenes on budget. Also cancel
    # the four uniform offsets (a - b - c + d = 0) so uniform and split
    # floors each receive exactly half the ticks despite varying lengths.
    for _ in range(256):
        a = rng.randint(1, width//4)
        b = a + rng.randint(width//8, width//3)
        c = a + rng.randint(width//2, 2*width//3)
        d = b + c - a
        offsets = [a, -b, -c, d]
        if d > width or sum(t % 2 for t in offsets) != 2:
            continue
        times = {mean + sign*t for t in offsets for sign in (-1, 1)}
        if len({t//2 % 24 for t in times}) != 8 or times.intersection(excluded):
            continue
        if kind == "retain" and times.intersection((350, 385, 432, 491)):
            continue
        rng.shuffle(offsets)
        for i, delta in enumerate(offsets):
            if maps and maps[2*i][0] != maps[2*i][1]:
                delta = -delta
            yield mean + delta
            yield mean - delta
        return
    raise ValueError("no balanced practice clock")


def materialize(kind, *, seed, epoch, exposed=()):
    """Build eight drives before the nominal clone and paired signs are added."""
    if kind not in _CLOCKS:
        raise ValueError("unknown surface practice kind")
    stream = _stream(seed, epoch, kind)
    seen = public._prior(exposed) | _public_scenes()
    keys = _keys(kind, Random(stream + "/keys"))
    maps = [] if kind == "retain" else materials(seed, epoch, kind)
    excluded = ()
    if kind == "retain" and epoch % 3:
        # A retention update appends four drives from one of two additional
        # draws to the base eight. They must not duplicate a mirrored drive.
        base = _stream(seed, epoch - epoch % 3, kind)
        excluded = tuple(_durations(kind, maps, Random(base + "/times")))
    times = _durations(kind, maps, Random(stream + "/times"), excluded=excluded)
    rows = []
    for i, (key, n) in enumerate(zip(keys, times, strict=True)):
        rng = Random(f"{stream}/{key}")
        drive = {}
        first = n
        if kind in ("friction_reverse", "edge"):
            # A short lateral arc needs a few extra samples to put the
            # center across a plane beyond the initial foot envelope.
            lo = 85 if key[0] in "AD" and maps[i][0] != maps[i][1] else 80
            first = rng.randint(max(lo, n-300), min(300, n-80))
            target = _next_key(stream + "/axis", epoch % 4, key)
            drive["switch"] = [[first, velocity(target).tolist()]]
        if maps:
            before, after = maps[i]
            normal, offset = ([1., 0.], 0.) if before == after else _plane(key, first, rng)
            drive["gen2_surface"] = dict(normal=normal, offset_m=offset, before=before, after=after)
        case = controller(dict(
            drive, name=f"train3-{kind}-{seed}-{epoch}-{key}", seed=seed, key=key, n=n, tail=300,
            split="train", stratum=kind, arm_diagnostics=True, gen2_stage_two=True,
            gen2_stage_three=True, gen2_diagonal_catch=True, gen2_ideal=True,
            gen2_walk_support="gravity", gen2_terminal="angular135"), "D2")
        if maps:
            surface(case)
        case["scene"] = scene_id(case)
        if case["scene"] in seen:
            raise ValueError("duplicate or previously exposed practice scene")
        seen.add(case["scene"])
        rows.append(case)
    return rows
