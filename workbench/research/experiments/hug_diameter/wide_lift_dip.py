"""Release the upper load briefly during the D225-derived lift.

The D200 trace places first unloading near 36 degrees of inclination. In
the faster moving catch, q3 is still opening at that point. Estimate the
required q4 correction from each loaded pose and reduce it as q3 opens.
This is an open-loop comparison. The release tick names an intended event.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_lerp import PARAMS, transfer
from .wide_lift_roll import tilted


def event_tick(inclination_deg=36.6):
    """Convert inclination to a tick on a 200-tick upright transfer."""
    start = 1000.-643.+664.-PARAMS[6]
    duration = PARAMS[8]
    phase = .05+.9*(90.-inclination_deg)/90.
    return int(round(start+phase*duration+10.))


def excess(d, source, tick):
    """Degrees of q4 closure beyond the .15 N tilted reference."""
    roll = float(np.rad2deg(source[tick-10, 1]))
    u, v = 5.*np.rad2deg(source[tick, 2:])
    return tilted(d, float(u), .15, roll)['q_command_deg'][1]-v


def dip(d, source, target, offset, support):
    """Repeat the D200 release lead, tracking the changing elbow after it."""
    if not 1125 <= target <= 1150 or abs(offset) > 2. or not 0. <= support <= 1.:
        raise ValueError('Outside axial adjustment study')
    # During the return to horizontal, the nominal closure relative to
    # the tangent decreases rapidly. Keep only a small opening once the
    # proximal bend arrives. Close the upper contact again by tick 1205.
    knots = np.arange(target, 1180, 4)
    desired = np.array([max(.55, excess(d, source, int(t))+offset) for t in knots])
    opening = np.interp(TICKS, knots, desired)
    opening *= _ramp(TICKS, target-56, target-11)-_ramp(TICKS, 1175, 1205)
    path = source.copy()
    closure = support*_ramp(TICKS, 1180, 1220)
    path[:, 3] += np.deg2rad(opening-closure)/5.
    return validate(path)


def factory(target):
    """Accept the target chart row, normally point 45 of this diameter."""
    def study(d, a, b, k, w, q, sol):
        base = transfer(d, q, sol['xy_mm'], target['q_deg'], target['solutions'][0]['xy_mm'],
                        pressure=3., duration=200, bow=0., opening=.35)
        out = dict(original=base)
        for tick in (event_tick()-4, event_tick(), event_tick()+4):
            for offset in (-.65, .45):
                for support in (0., .5):
                    name = f'drop_{tick}_{offset:g}_{support:g}'
                    out[name] = dip(d, base, tick, offset, support)
        return out
    return study
