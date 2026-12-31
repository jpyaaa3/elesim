"""Study q3 timing, roll lead, and loaded bend in small-cylinder transfer."""
import numpy as np

from .blend import TICKS, validate
from .wide_small import _closing_tick, _ramp
from .wide_small_guard import _guarded, slowed
from .wide_small_load import _finish
from .wide_small_tip import fit


def close(path, hit, *, initial, lead=135., lag=0., loaded=-76.):
    """Separate the instant of squeezing from the start of rolling."""
    out = _guarded(path, hit, lean=lead, carry=0., initial=initial, final=initial)
    # Do not use an earlier start for the second bend than the first
    # bend's end. A late start keeps the outer corner in contact longer.
    if lag < 0:
        raise ValueError('Expected nonnegative squeeze lag')
    out[:, 2] += np.deg2rad(loaded-initial) / 5 * _ramp(hit + lag, 85)
    return validate(out)


def _side(path, *, bend=0., lead=0., loaded=-82.):
    """Change the approach before a side grip at D85, then hold a fixed bend."""
    out = path.copy()
    # Large enough diameter for q4 to stay off the hard stop. Shift q3
    # while preserving the timing of distal closure. Lead roll by 0.16 s
    # during contact and carry the lead through to the end.
    out[:, 2] += np.deg2rad(bend)/5 * _ramp(640, 115)
    out[:, 1] = np.interp(TICKS + lead*_ramp(635, 95), TICKS, path[:, 1])
    return _finish(out, 840, loaded)


def initial_bend(d, xy):
    if d >= 60:
        # Start 6 degrees more open than guard_lean to reduce sliding
        # from the fingers onto the gripper base during the lift.
        return -52.
    # At far centres use a shallower bearing. Keep the roll lead small
    # even when the simultaneous-contact fit requires a large tilt.
    x, y = xy
    bearing = np.clip(40. - 1.6*(y - 175.), 10., 40.)
    return fit([x, y], d, bearing)[0][0] - 1.


def study(d, a, b, k, w, q, sol):
    path = validate(a)
    if 84 <= d <= 90:
        return dict(lead_bend=_side(path, bend=-8.),
                    lead_roll=_side(path, lead=16.),
                    lead_mild=_side(path, loaded=-73.),
                    lead_both=_side(path, bend=-8., lead=16.))
    if not 50 <= d <= 70:
        raise ValueError('Study the tip at D50–70 or the side at D84–90')

    slow = slowed(path)
    hit = _closing_tick(slow, -180.)
    kwargs = dict(initial=initial_bend(d, sol['xy_mm']))
    return dict(lead_bend=close(slow, hit, **kwargs),
                lead_roll=close(slow, hit, lead=150., **kwargs),
                lead_wait=close(slow, hit, lag=20., **kwargs),
                lead_mild=close(slow, hit, loaded=-69., **kwargs))
