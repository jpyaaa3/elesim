"""Unsigned stage-three training inputs for one assembly and eight directions.

Friction and rail draw four expanded, two previous-edge and two full-range
scenes in that order. Since one D2 batch shares one URDF, mass follows the
same ratio over four epochs. Certification precedes any actor assignment.
"""
from math import ceil, floor, sqrt
from random import Random

from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_gen2_surface_rail import _ACCEL, _SPEED
from .go2_gen2_stage_two_development import scene_id
from .go2_gen2_surface_plan import _plane
from .go2_gen2_surface_practice import _durations, _keys, _stream, materials
from .go2_gen2_surface_transport import _case
from .go2_gen2_surface_unloaded import _prior


def _mass(mode, epoch, rng):
    grams = 500 if mode == "G" else 1000
    previous = grams // 2
    band = epoch % 4
    if band == 0:
        return grams / 1000
    if band == 1:
        return rng.randint(previous+1, grams) / 1000
    if band == 2:
        return rng.randint(9*previous//10, previous) / 1000
    return rng.randint(1, grams) / 1000


def _strokes(rng, clocks):
    expanded = [(rng.randint(66, 75), rng.randint(76, 85)), (100, rng.randint(86, 99))]
    rng.shuffle(expanded)
    spans = [*expanded[0], *expanded[1], rng.randint(60, 64), 65, 20]
    spans.append(rng.choice([mm for mm in range(20, 101) if mm not in spans]))
    for i in range(0, 8, 2):
        # The longest quintics need the longer slot to leave 200 ms after
        # returning. The exact 100 mm endpoint uses the faster S-curve.
        swap = clocks[i+1] < clocks[i] if spans[i+1] > 94 else rng.randrange(2)
        if swap:
            spans[i], spans[i+1] = spans[i+1], spans[i]
    for span, n in zip(spans, clocks, strict=True):
        if span == 100:
            yield span, 198
            continue
        length = span * .001
        fastest = ceil(100*sqrt(10/sqrt(3)*length/_ACCEL))
        slowest = min((n-21)//2, floor(100*1.875*length/(.20*_SPEED)))
        yield span, rng.randint(fastest, slowest)


def allocations(index, *, seed, epoch, four_axis=False):
    """Return the reproducible draws before the Pilot and Sim geometry checks."""
    if type(index) is not int or index not in (0, 1):
        raise ValueError("unknown surface carry assembly")
    if type(four_axis) is not bool or (four_axis and index != 0):
        raise ValueError("four-axis training requires a gripper load")
    mode = ("G", "H")[index]
    kind = "carry-"+mode
    maps = materials(seed, epoch, kind)
    stream = _stream(seed, epoch, kind)
    mass = _mass(mode, epoch, Random(stream+"/mass"))
    keys = _keys(kind, Random(stream+"/keys"))
    clocks = list(_durations(kind, maps, Random(stream+"/times")))
    strokes = _strokes(Random(stream+"/rail"), clocks)
    plans = []
    for key, n, (before, after), (span, half) in zip(keys, clocks, maps, strokes, strict=True):
        normal, offset = [1., 0.], 0.
        if before != after:
            normal, offset = _plane(key, n, Random(stream+"/plane/"+key))
        spec = dict(normal=normal, offset_m=offset, before=before, after=after)
        drive = dict(key=key, seed=seed, n=n, tail=300, gen2_surface=spec)
        plans.append(dict(index=index, key=key, split="train", mode=mode, mass_kg=mass,
                          span_mm=span, half_ticks=half, drive=drive))
    if four_axis:
        from .go2_gen2_surface_grip_practice import assign
        return assign(plans, seed=seed, epoch=epoch)
    return plans


def materialize(index, *, seed, epoch, exposed=(), four_axis=False):
    """Certify 6,360 physical ticks per sign, with a shared payload per group."""
    seen = _prior(exposed)
    plans = allocations(index, seed=seed, epoch=epoch, four_axis=four_axis)
    if four_axis:
        from .go2_gen2_surface_grip_practice import certify
        return certify(plans, seed=seed, epoch=epoch, seen=seen)
    cases = []
    for plan in plans:
        # _case binds the full clock and its rail_certificate to each plant.
        case = _case(plan)
        del case["analysis_only"], case["promote"]
        case["name"] = f"train3-carry-{plan['mode']}-{seed}-{epoch}-{plan['key']}"
        stamp = scene_id(case)
        if stamp != case["scene"] or stamp in seen:
            raise ValueError("changed, duplicate or exposed surface carry scene")
        seen.add(stamp)
        cases.append(case)
    common_plant(cases)
    return cases
