"""Open stage-two load variation for training development. Never a sealed split."""
from random import Random
from math import ceil, floor, sqrt

from .go2_gen2_carry_plan import rail_panels
from .go2_gen2_development import settings
from ..experiments.go2_gen2_carry import common_plant


def strokes(seed):
    """One load per scene build, eight different certified quintics per load."""
    rng = Random(seed)
    vmax, amax = (float(x[0]) for x in settings())
    # Keep the mass and the motion paired for all eight directions, both teacher
    # and ablations. Vary both masses between builds, independent of actor seed.
    tip = rng.randint(1,250)
    cylinder = rng.randint(1,500)
    spans = [rng.randint(lo,hi) for lo,hi in
             ((15,20),(21,26),(27,32),(33,38),(39,45),(46,52),(53,59),(60,65))]
    rng.shuffle(spans)
    for span in spans:
        distance = span / 1000
        low = ceil(100*max(1.875*distance/(.5*vmax), sqrt(10*distance/(sqrt(3)*amax))))
        high = min(210, floor(100*1.875*distance/(.2*vmax)))
        if low > high:
            raise ValueError("no admissible stroke")
        yield span, rng.randint(low,high), tip, cylinder


def moving_loads(seed):
    groups = {"tip": [], "cylinder": []}
    for i,(span,half,tip,cylinder) in enumerate(strokes(seed)):
        for key,plan in rail_panels(span,half,tip_kg=tip/1000,cylinder_kg=cylinder/1000):
            if key in groups:
                c = plan[i]
                groups[key].append(dict(c, name=f"open-{seed}-{c['name']}"))
    for cases in groups.values():
        common_plant(cases)
        if len({c["key"] for c in cases}) != 8:
            raise ValueError("missing direction")
    return groups
