"""Use a constant forward coordinate for the tip at the q4 stop.

For distant placements the proximal and distal contacts cannot always be
realized simultaneously at a small roll lead. Preserve the tip's forward
coordinate instead and let the moving distal contact do the lateral work.
"""
import numpy as np
from scipy.optimize import brentq

from .blend import validate
from .wide_small import _closing_tick
from .wide_small_guard import _guarded, slowed
from .wide_small_load import _finish
from .wide_small_tip import _residual, fit


def intercept(y_mm, d, bearing=12.):
    """Solve for q3 with the tip just behind the cylinder centre at q4=-π."""
    centre = np.array([0., y_mm - 144.5])
    unit = np.array([0., -np.sin(np.deg2rad(bearing))])

    def error(q3):
        return _residual((q3, -180., 0.), centre, d/2, unit)[1]

    # The rear end of the workspace is limited by proximal clearance.
    if error(-58.) > 0.:
        return -58.
    return brentq(error, -58., -10.)


def study(d, a, b, k, w, q, sol):
    if not 50 <= d <= 65:
        raise ValueError('Tip intercept requires D50–65')
    path = slowed(validate(a))
    hit = _closing_tick(path, -180.)
    xy = sol['xy_mm']
    if d < 60:
        initial = intercept(xy[1], d)
        def close(target=initial, lead=135.):
            return _guarded(path, hit, lean=lead, carry=0., initial=target)
        return dict(scoop=close(),
                    scoop_open=close(intercept(xy[1], d, 4.)),
                    scoop_late=close(lead=120.),
                    scoop_press=_finish(close(), 1140, -78.))

    # D60 initial corner approach reached lift in all 45 trials. Compare
    # holding with a constant bend after that motion to earlier guard_lean.
    start = fit(xy, d)[0][0] - 1.
    corner = _guarded(path, hit, lean=135., carry=0., initial=start)
    guard = _guarded(path, hit, lean=135., carry=0.)
    return dict(corner_press=_finish(corner, 1140, -78.),
                corner_deep=_finish(corner, 1140, -79.),
                guard_deep=_finish(guard, 1140, -79.))
