"""After acquisition, vary q3 to distinguish a pressure loss from a poor catch."""
import numpy as np

from .blend import validate
from .wide_small import _ramp, candidates
from .wide_small_guard import study as guarded


def _finish(path, start, degrees, draw=0.):
    """Move smoothly to a loaded bend and optionally continue closing under load."""
    out = path.copy()
    end = np.deg2rad(degrees + draw * _ramp(start + 125, 400)) / 5
    out[:, 2] += _ramp(start, 125) * (end - path[:, 2])
    return validate(out)


def study(d, a, b, k, w, q, sol):
    if 55 <= d <= 70:
        # Keep the full acquisition motion, then compare moving the claw
        # toward the tip and squeezing toward the housing clearance limit.
        if d < 65:
            path = guarded(d, a, b, k, w, q, sol)['guard_lean']
            start = 1140
        else:
            path = candidates(d, a, k, w)['small_press']
            start = 912
        return dict(load_open=_finish(path, start, -62.),
                    load_mild=_finish(path, start, -71.),
                    load_press=_finish(path, start, -78.),
                    load_draw=_finish(path, start, -71., -7.))
    if 84 <= d <= 95:
        # The original grasp reached lift throughout D85–90. At D85,
        # -86 degrees places the loaded jaw against the housing, so
        # bracket the onset between previous -82 and -86 degree commands.
        return dict(load_open=_finish(a, 840, -48.),
                    load_mild=_finish(a, 840, -56.),
                    load_press=_finish(a, 840, -83.),
                    load_deep=_finish(a, 840, -84.),
                    load_draw=_finish(a, 840, -75., -8.))
    raise ValueError('Outside small-cylinder post-contact sweep')
