"""Synchronize the q4-stop tip intercept with the start of roll and loading."""
import numpy as np

from .blend import validate
from .wide_small import _closing_tick
from .wide_small_guard import _guarded, slowed
from .wide_small_load import _finish
from .wide_small_scoop import intercept


def catch(path, d, y, *, rolling=True, press=False):
    """A 12-degree intercept followed by lifting and optional sustained load."""
    hit = _closing_tick(path, -180.)
    # Preserve capacity to travel to -76 degrees within the 80-tick cubic.
    initial = min(-33., intercept(y, d))
    # A closer cylinder intercepts the claw at a deeper q3. Its contact
    # precedes the nominal stop, so advance roll for those bends, up to
    # the earlier guard_lean timing. Far placements retain the late roll.
    lead = 120. + (np.clip(-initial - 40., 0., 15.) if rolling else 0.)
    out = _guarded(path, hit, lean=lead, carry=0., initial=initial)
    return _finish(out, 1140, -78.) if press else out


def study(d, a, b, k, w, q, sol):
    if not 50 <= d <= 65:
        raise ValueError('Synchronized approach requires D50–65')
    args = (slowed(validate(a)), d, sol['xy_mm'][1])
    return dict(sync_late=catch(*args, rolling=False),
                sync_late_press=catch(*args, rolling=False, press=True),
                sync_lead=catch(*args),
                sync_lead_press=catch(*args, press=True))
