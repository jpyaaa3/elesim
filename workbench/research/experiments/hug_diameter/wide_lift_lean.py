"""Acquire a standing cylinder with the roll axis below its center of mass.

At a 488 mm roll height a 1.1 m cylinder's mass center lies 62 mm above
the axis. Starting contact at -90 + delta degrees shifts the axial offset
toward the middle of the proximal support. Compensate the corner sweep
during the empty turn using a second tangent solution. No height sensor,
contact feedback or changes to placement or support physics are used.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_acquire import tangent
from .wide_nudge import paddled


def aperture(d, q, xy, stroke, angle):
    """Approximate additional opening in total bend degrees.

    At positive lean the proximal (+44 mm) and distal (-51 mm) axial
    edges approach the upright cylinder from opposite sides. Solve for
    the center and half-width of its projected interval in the arm plane.
    The true projection is not a disk. This approximation is most accurate
    for contact normals nearly perpendicular to the slide.
    """
    x, y = xy
    # The padded approach has already nudged the object during empty roll.
    v = max(-x, d/2+np.hypot(35., 44.)+(.5-max(50., y-119.5)/150.)*1.5)+2.
    u = y+6.
    s, c = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
    near = (v-d/2-44.*s)/c
    far = (v+d/2+51.*s)/c
    ref = tangent(d, tuple(q), (-v, u), stroke, 0.)
    inclined = tangent(far-near, tuple(q), (-(near+far)/2., u), stroke, 0.)
    return np.subtract(inclined['q_command_deg'], ref['q_command_deg'])


def lean(source, correction, angle, scale, release):
    """Apply the roll lead only after the original empty sweep."""
    if not 0. <= angle <= 15. or not 0. <= scale <= 1.4 or not 650 <= release <= 760:
        raise ValueError('Outside tilted acquisition')
    path = source.copy()
    rise = _ramp(TICKS, 525, 620)
    path[:, 1] += np.deg2rad(angle)*(rise-_ramp(TICKS, 770, 930))
    opening = rise-_ramp(TICKS, release-40, release)
    path[:, 2:] += np.deg2rad(correction)*scale/5.*opening[:, None]
    return validate(path)


def study(d, a, b, k, w, q, sol):
    xy = sol['xy_mm']
    source = paddled(d, q, xy, angle=6., stride=40., bias=2., extra=13.)
    out = dict(original=source)
    stroke = float(-source[630, 0]*1000.)
    for angle in (6., 9., 12.):
        correction = aperture(d, q, xy, stroke, angle)
        out[f'lean_{angle:g}_plain'] = lean(source, correction, angle, 0., 690)
        for scale in (.6, 1., 1.3):
            for release in (665, 710, 755):
                name = f'lean_{angle:g}_{scale:g}_{release}'
                try:
                    out[name] = lean(source, correction, angle, scale, release)
                except ValueError as exc:
                    out[name] = str(exc)
    return out
