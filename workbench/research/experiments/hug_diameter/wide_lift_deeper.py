"""Keep extra pressure through the late roll on the large charts.

In deep-235 the near target (176.26 mm) was often lost to plate contact
before the pulse. At greater depth the contact survived into the late
roll. Compare two end times for the pulse and stronger closing commands.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_deep import deepen


def hold(path, extra, release):
    shape = _ramp(TICKS, 1050, 1090)-_ramp(TICKS, release, release+50)
    result = path.copy()
    result[:, 3] -= np.deg2rad(extra)/5.*shape
    return validate(result)


def factory(target):
    """Accept a chart row for the initial guess of the upright solver."""
    def study(d, a, b, k, w, q, sol):
        out = {}
        # At D250 the nominal planar friction demand already exceeds .5
        # near a side distance of 57 mm. Include a smaller lateral offset.
        sides = (54.5, 57.) if d <= 240. else (52.5, 54.5)
        for side in sides:
            for depth in (182., 188., 194.):
                try:
                    base = deepen(d, q, sol['xy_mm'], side, depth, target['q_deg'])
                except ValueError as exc:
                    base = str(exc)
                for extra in (4., 7., 10.):
                    for release in (1145, 1185):
                        key = f'deeper_{side:g}_{depth:g}_{extra:g}_{release}'
                        out[key] = base if isinstance(base, str) else hold(base, extra, release)
        return out
    return study
