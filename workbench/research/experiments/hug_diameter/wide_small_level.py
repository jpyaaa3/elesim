"""Reduce the axial offset when the same small cylinder sits higher in the grip.

The physical inputs are the measured diameter and solver centre. The clock
and guards are the same for all commands, independently of body support.
"""
import numpy as np

from .blend import TICKS, validate
from .wide_small import _closing_tick
from .wide_small_clock import retime
from .wide_small_guard import _guarded, slowed
from .wide_small_load import _finish
from .wide_small_scoop import intercept


def seat(path, d, y, *, bearing=4., advance=True, ease=False, loaded=False):
    """Hold the jaw closer to the end while rolling underneath the cylinder."""
    hit = _closing_tick(path, -180.)
    ref = min(-33., intercept(y, d, 12.))
    initial = min(-33., intercept(y, d, bearing))
    # At larger proximal bends the cylinder is nearer the folded claw.
    # Advance roll to lower the first grip on the upright cylinder. Preserve
    # the late roll at small bends since the distal contact is already early.
    lead = np.clip(2.*(-ref-36.), 0., 30.) if advance else np.clip(-ref-40., 0., 15.)
    out = _guarded(path, hit, lean=120.+lead, carry=0., initial=initial)
    if d >= 57.5 or loaded:
        out = _finish(out, 1140, -78.)
    if ease:
        # More time for axial descent under gravity during the second
        # half of rotation. Keep acquisition and terminal posture intact.
        start = hit+65
        clock = np.interp(TICKS, [0., start, start+160., TICKS[-1]],
                          [0., start, start+100., TICKS[-1]-60.])
        out[:, 1] = np.interp(clock, TICKS, out[:, 1])
    return retime(out)


def study(d, a, b, k, w, q, sol):
    if not 50 <= d < 62.5:
        raise ValueError('Expected a retracted tip approach')
    args = (slowed(validate(a)), d, sol['xy_mm'][1])
    variants = dict(level_roll=seat(*args, bearing=12.),
                    level_tip=seat(*args, advance=False),
                    level_both=seat(*args),
                    level_over=seat(*args, bearing=-4.),
                    level_ease=seat(*args, ease=True))
    if d < 57.5:
        variants['level_load'] = seat(*args, loaded=True)
    return variants
