"""Open-loop D50–100 transfer from the three D100 sources alone.

All decisions use the estimated diameter, the nominal chart, and the D100
blend at its inferred weights. No simulation state or success map is read.
"""
import numpy as np

from .blend import validate
from .wide_small import STOP_DIAMETER, candidates
from .wide_small_clock import blend_retracted, retime
from .wide_small_guard import slowed
from .wide_small_load import _finish
from .wide_small_sync import catch


def _between(left, right, alpha):
    # Commands, slew and cumulative linear travel are convex constraints.
    if alpha == 0:
        return left
    if alpha == 1:
        return right
    return validate((1. - alpha)*left + alpha*right)


def _opening(a, degrees):
    return _finish(a, 840, -degrees)


def controls(d, a, b, k, w, q, sol):
    """Test a constant opening and a smooth continuation of the D85–95 law."""
    if not 85 <= d <= 95:
        raise ValueError('Opening controls require D85–95')
    return dict(load_48=_opening(a, 48.),
                load_smooth=_opening(a, 48. + 1.7*(d - 85.)))


def _side(d, a):
    if d <= 85.:
        return 'load_open', _opening(a, 48.)
    if d <= 95.:
        angle = float(np.interp(d, [85., 90., 95.], [48., 86., 65.]))
        return 'side_load', _opening(a, angle)
    return 'side_release', _between(_opening(a, 65.), a, (d-95.)/5.)


def _press(d, a, k, w):
    # The source q4 reaches the same stop in this entire smaller range.
    # At D75–80 the arm reaches the grasp horizontally, then lifts.
    paths = candidates(d, a, k, w)
    if d >= 75.:
        return 'small_flat', paths['small_flat']
    if d > 70.:
        return 'press_roll', _between(paths['small_quiet'], paths['small_flat'], (d-70.)/5.)
    if d == 70.:
        return 'small_quiet', paths['small_quiet']
    mild = _finish(paths['small_press'], 912, -71.)
    if d <= 65.:
        return 'load_mild', mild
    return 'press_load', _between(mild, paths['small_quiet'], (d-65.)/5.)


def _tip(d, a, sol):
    args = (slowed(a), d, sol['xy_mm'][1])
    if d == 50.:
        return 'scoop_late', catch(*args, rolling=False)
    if d >= 60.:
        return 'sync_lead_press', catch(*args, press=True)
    # Compare corresponding phases so the contact timing does not mix
    # a retracted arm in one path with a closing jaw in the other.
    middle = retime(catch(*args))
    if d == 55.:
        return 'clock_lead', middle
    if d < 55.:
        return 'tip_roll', blend_retracted(catch(*args, rolling=False), middle, (d-50.)/5.)
    return 'tip_press', blend_retracted(catch(*args, press=True), middle, (60.-d)/5.)


def rule(d, a, k, w, q, sol):
    """Return a strategy name and the validated 2001-by-4 command in SI units."""
    if not 50 <= d <= 100:
        raise ValueError('Small rule requires D50–100')
    a = validate(a)
    if d == 100.:
        return 'd100', a.copy()
    if d >= STOP_DIAMETER:
        return _side(d, a)
    # Keep the retracted approach intact. Mixing with the ordinary D100
    # extension risks sweeping the arm through the cylinder.
    if d < 62.5:
        return _tip(d, a, sol)
    return _press(d, a, k, w)
