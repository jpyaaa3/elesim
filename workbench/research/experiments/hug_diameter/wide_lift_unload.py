"""After the initial pressure transient, open the proximal support early.

In the D225 pulse experiment the cylinder cleared the floor at tick 817
but later retreated to the housing. Test advancing the transition to the
outer saddle. Once there, retain a load proportional to the axial weight
and reduce it to the shallow seat load at horizontal.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_pulse import pulse
from .wide_lift_roll import continuation
from .wide_lift_transfer import transfer


def advance(d, source, begin, duration, pressure, stop=-5.):
    """Replace the post-switch bends, preserving the matched roll and slide."""
    result = source.copy()
    angles, target, _ = continuation(d, stop, stop, pressure, .15, 65.)
    # Allow enough time even at the widest starting bend in each batch.
    distance = abs(stop-np.rad2deg(source[begin,2])*5.)
    end = begin+max(duration, int(np.ceil(distance/.7)))
    progress = np.rad2deg(source[:,1])+90.
    shift = _ramp(TICKS, begin, end)
    result[begin:,2] = source[begin,2]+shift[begin:]*(np.deg2rad(stop)/5-source[begin,2])
    q4 = np.deg2rad(np.interp(progress, angles, target[:,1]))/5.
    result[:,3] += shift*(q4-source[:,3])
    return validate(result)


def study(d, a, b, k, w, q, sol):
    xy = sol['xy_mm']
    source = pulse(d, q, xy, 12., -10, 0., 0.)
    out = {}
    for begin in (790, 805, 817):
        for duration in (45, 85):
            for pressure in (8., 15., 22., 29.):
                key = f'advance_{begin}_{duration}_{pressure:g}'
                try:
                    out[key] = advance(d, source, begin, duration, pressure)
                except ValueError as exc:
                    out[key] = str(exc)
    # Independent approach. In the no-pulse D250 trial, changing support
    # before roll removed most plate contacts but lost the grip.
    for before in (-15., -5.):
        source = transfer(d, q, xy, before=before)
        for extra in (4., 8., 12., 16.):
            rough = source.copy()
            shape = _ramp(TICKS, 905, 935)-_ramp(TICKS, 975, 1070)
            rough[:,3] -= np.deg2rad(extra)/5.*shape
            key = f'change_{-before:g}_{extra:g}'
            try:
                out[key] = validate(rough)
            except ValueError as exc:
                out[key] = str(exc)
    return out
