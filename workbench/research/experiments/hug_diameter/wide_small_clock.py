"""Use available slew during the unloaded, retracted part of the approach."""
import numpy as np

from .blend import _phase, validate
from .wide_small import STEP, _closing_tick
from .wide_small_guard import _guarded, slowed
from .wide_small_load import _finish
from .wide_small_sync import catch
from .wide_small_tip import fit


def _clock(path, ticks):
    # Each unit of this geometric parameter costs at least one tick under
    # the joint slew constraints. Allocate ten ticks to each speed ramp.
    ds = np.max(np.abs(np.diff(path, axis=0))/STEP, axis=1)
    s = np.r_[0., np.cumsum(ds)]
    velocity = np.minimum(np.arange(ticks+1), np.arange(ticks, -1, -1)).clip(max=10)
    clock = np.r_[0., np.cumsum((velocity[1:] + velocity[:-1])/2.)]
    target = clock*(s[-1]/clock[-1])
    target[-1] = s[-1]
    if np.max(np.diff(target)) > 1. + 1e-9:
        raise ValueError('The unloaded prefix does not fit the requested time')
    return np.column_stack([np.interp(target, s, axis) for axis in path.T])


def retime(path):
    """Save 165 ticks before extension. Leave all subsequent speeds unchanged."""
    path = validate(path)
    if not np.allclose(path[:631, 0], path[0, 0], atol=1e-9, rtol=0):
        raise ValueError('Approach must stay retracted through tick 630')
    open_arm = _clock(path[:376], 268)
    roll = _clock(path[375:631], 197)
    return validate(np.vstack((open_arm[:-1], roll[:-1], path[630:],
                               np.repeat(path[-1:], 165, axis=0))))


def blend_retracted(original, early, fraction):
    """Interpolate at matched opening, extension and terminal dwell phases."""
    if not 0 <= fraction <= 1:
        raise ValueError('Expected convex time interpolation')
    if fraction == 0.:
        return original
    if fraction == 1.:
        return early
    # The 165-tick advance remains constant through capture and lifting.
    # Absorb the time difference in the final, stationary dwell.
    aligned, _ = _phase([original, early], dict(events=[0, 375, 630, 1500, 2000]),
                        dict(events=[0, 268, 465, 1335, 2000]), fraction)
    return validate((1.-fraction)*aligned[0] + fraction*aligned[1])


def study(d, a, b, k, w, q, sol):
    if not 50 <= d < 62.5:
        raise ValueError('Prefix study requires the retracted approach')
    path = slowed(validate(a))
    xy = sol['xy_mm']
    out = dict(clock_late=retime(catch(path, d, xy[1], rolling=False)))
    if d < 57.5:
        out['clock_lead'] = retime(catch(path, d, xy[1]))
    else:
        start = fit(xy, d)[0][0] - 1.
        grasp = _guarded(path, _closing_tick(path, -180.), lean=135., carry=0., initial=start)
        out['clock_corner'] = retime(_finish(grasp, 1140, -78.))
    return out
