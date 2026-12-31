"""Change the approach before D250's first plate or housing collision.

The previous trials all stopped by tick 1042. Advance the distal jaw
before the proximal pulse and optionally move the slide earlier as well.
Use the same small pressure increase later in the roll for all variants.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_deeper import hold
from .wide_lift_lerp import transfer


def lead(source, jaw, slide):
    """Retain the shape of each axis, changing the time of its advance."""
    path = source.copy()
    for axis, ticks in ((3, jaw), (0, slide)):
        clock = TICKS+ticks*(_ramp(TICKS, 965, 995)-_ramp(TICKS, 1055, 1095))
        path[:, axis] = np.interp(clock, TICKS, source[:, axis])
    return hold(path, 4., 1185)


def factory(target):
    def study(d, a, b, k, w, q, sol):
        out = {}
        for depth in (188., 197., 206.):
            for pressure in (1., 3.):
                for opening in (0., .35):
                    try:
                        path = transfer(d, q, sol['xy_mm'], target['q_deg'], (-d/2-52.5, depth),
                                        pressure=pressure, duration=200, bow=0., opening=opening)
                    except ValueError as exc:
                        path = str(exc)
                    for jaw, slide in ((0, 0), (10, 0), (10, 25)):
                        key = f'entry_{depth:g}_{pressure:g}_{opening:g}_{jaw}_{slide}'
                        out[key] = path if isinstance(path, str) else lead(path, jaw, slide)
        return out
    return study
