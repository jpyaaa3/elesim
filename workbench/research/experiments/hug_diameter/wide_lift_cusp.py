"""Adjust the D175–185 grasp before opening the distal joint during roll.

The short cylinder radius produces more proximal bend at the outer
development points. Compare lateral offsets to an upright grasp with the
same total q3 for every point, in order to bring the cylinder nearer to
the shallow two-corner support at the end of the lift.
"""
import numpy as np
from scipy.optimize import brentq

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_acquire import tangent
from .wide_lift_wrap import pregrip
from .wide_seated import seated


def width_at_contact(d, q, xy):
    """Invert the 9 N upright tangent at q3 = −40°, with slide travel capped."""
    reference = pregrip(d, -25., 8.)['linear_reference_solver_y_mm']
    depth = min(xy[1]+6., reference)
    stroke = float(np.clip(reference-depth, 0., 55.))
    radius = d/2.+np.hypot(35., 44.)
    # Match the original width reference in wide_nudge.paddled at angle 6.
    base = max(-xy[0], radius+(.5-max(50., depth-6.-119.5)/150.)*1.5)

    def error(v):
        state = tangent(d, tuple(q), (-v, depth), stroke, 9.)
        return state['q_command_deg'][0]+40.

    return float(brentq(error, radius-4., radius+4.)-base)


def study(d, a, b, k, w, q, sol):
    if not 175. <= d <= 185.:
        raise ValueError('Outside short-radius comparison')
    xy = sol['xy_mm']
    # The observed pressure trend is conditional on the earlier approach.
    # Include a zero-opening control and compare two recapture schedules.
    pivot = np.interp(d, [175., 180., 185.], [2.75, 2.25, 1.95])
    step = np.interp(d, [175., 185.], [.5, .3])
    levels = np.round(pivot+step*np.arange(-2, 3), 4)
    out = {}
    for width in (-4., -2., 0., None):
        label = 'q40' if width is None else f'{width:g}'
        if width is None:
            width = width_at_contact(d, q, xy)
        source, _ = seated(d, q, xy, width=width, extra=13., relief=0.)
        out[f'cusp_{label}_0_0'] = source
        for when, duration in [(925, 22), (938, 57)]:
            scale = _ramp(TICKS, 858, 903)-_ramp(TICKS, when, when+duration)
            for amount in levels:
                path = source.copy()
                path[:, 3] += np.deg2rad(amount*scale)/5.
                out[f'cusp_{label}_{when}_{amount:g}'] = validate(path)
    return out
