"""Carry the distal pressure through the transition to horizontal support.

An inclined catch can reduce eccentricity. The upper claw can also supply
a balancing moment about the proximal edge if pressure remains after the
roll. Vary the two separately. The nominal opening correction is the
difference of two unloaded-seat reference commands. Additional closure
is recorded in degrees and does not prescribe the physical contact load.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_lean import aperture, lean
from .wide_lift_seat import saddle
from .wide_nudge import paddled


def carry(d, source, q3, extra, begin):
    """Move the final proximal support and retain a residual jaw closure."""
    if not 0. < extra <= 3. or not 825 <= begin <= 930:
        raise ValueError('Outside pressure transfer study')
    target = np.deg2rad(saddle(d, q3, .15)['q_command_deg'])/5.
    adjustment = target-source[-1, 2:]
    path = source.copy()
    path[:, 2:] += _ramp(TICKS, 860, 950)[:, None]*adjustment
    path[:, 3] -= np.deg2rad(extra)/5.*_ramp(TICKS, begin, begin+50)
    return validate(path)


def study(d, a, b, k, w, q, sol):
    xy = sol['xy_mm']
    source = paddled(d, q, xy, angle=6., stride=40., bias=2., extra=13.)
    correction = aperture(d, q, xy, float(-source[630, 0]*1000.), 6.)
    inclined = lean(source, correction, 6., 1., 665)
    out = dict(original=source, inclined=inclined)
    for angle, path in [(0, source), (6, inclined)]:
        for q3 in (-5., -8., -11.):
            for extra in (.4, 1.25, 2.5):
                for begin in (830, 925):
                    name = f'bearing_{angle}_{q3:g}_{extra:g}_{begin}'
                    out[name] = carry(d, path, q3, extra, begin)
    return out
