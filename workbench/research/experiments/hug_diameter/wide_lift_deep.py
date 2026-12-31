"""Hold the D225 approach depth and vary the transient jaw pressure.

The D225 point-45 solution has solver Y = 176.26 mm and an object edge
52.51 mm from the arm centerline. Shift its center with the radius and
scan small changes of the two distances. The true initial pose is unchanged.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_lerp import transfer


def deepen(d, q, xy, side, depth, q_target):
    """Reach the shifted center while still upright."""
    target = (-d/2-side, depth)
    return transfer(d, q, xy, q_target, target, pressure=3., duration=200, bow=0., opening=.35)


def transient(path, extra):
    """Add total q4 closure after the catch and release before horizontal."""
    result = path.copy()
    shape = _ramp(TICKS, 1050, 1090)-_ramp(TICKS, 1145, 1195)
    result[:, 3] -= np.deg2rad(extra)/5.*shape
    return validate(result)


def factory(q_target):
    """Use point 45 of the given diameter as the inverse solver seed."""
    def study(d, a, b, k, w, q, sol):
        out = {}
        for side in (50.5, 52.5, 54.5):
            for depth in (170., 176.26, 182.):
                for extra in (-2., 0., 2., 4.):
                    name = f'deep_{side:g}_{depth:g}_{extra:g}'
                    try:
                        base = deepen(d, q, sol['xy_mm'], side, depth, q_target)
                        out[name] = transient(base, extra)
                    except ValueError as exc:
                        out[name] = str(exc)
        return out
    return study
