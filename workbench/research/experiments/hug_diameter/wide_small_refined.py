"""Diameter-conditioned D100 transfer, with identical commands in either stance.

The original fixed-body rule remains available in wide_small_rule. Parameters
here are determined on development charts and require separate confirmation.
"""
import numpy as np

from .blend import TICKS, _phase, validate
from .wide_small import _closing_tick, _ramp, candidates
from .wide_small_edge import _extension, shift
from .wide_small_improve import clock_fraction
from .wide_small_pivot import pivot
from .wide_small_rule import _between, _opening, rule as fixed_rule
from .wide_small_scoop import intercept
from .wide_small_settle import apply


def _quicker_extension(path, fraction):
    """Interpolate clocks at extension and acquisition boundaries."""
    if fraction == 0.:
        return path
    quicker = _extension(path)
    if fraction == 1.:
        return quicker
    pair, _ = _phase([path, quicker], dict(events=[0, 465, 805, 1400, 2000]),
                     dict(events=[0, 465, 755, 1350, 2000]), fraction)
    return _between(*pair, fraction)


def seat(path, amount):
    result=path.copy()
    result[:,2]+=np.deg2rad(amount)*_ramp(1040,80)/5.
    return validate(result)


def _tip(d, a, y):
    # Interpolate physical parameters at the estimated location. The
    # additional lead depends on how deeply the tip curls before contact.
    bend = -min(-33., intercept(y, d, 12.))
    lead = np.interp(d, [50., 55., 60.], [np.clip(bend-40., 0., 15.),
                                         np.clip(2.*(bend-36.), 0., 30.),
                                         np.interp(bend, [42., 51.], [12., 30.])])
    bearing = np.interp(d, [50., 55., 60.], [4., 12., 4.])
    fraction = float(np.clip((d-55.)/5., 0., 1.))
    path = pivot(d, a, y, bearing=bearing, gain=0., advance=lead, load=-76.-2.*fraction)
    extra = 60.*(1.-fraction)
    if extra > 0.:
        t = _closing_tick(path, -180.) + 65
        clock = np.interp(TICKS, [0., t, t+100.+extra, TICKS[-1]],
                          [0., t, t+100., TICKS[-1]-extra])
        path[:, 1] = np.interp(clock, TICKS, path[:, 1])
    # A shallow intercept can switch the grip to a different tilted pose
    # if the extension is accelerated. Use the shorter clock progressively
    # as the static side contact moves onto the claw.
    if fraction:
        fraction *= clock_fraction(d, y, bearing)
    return _quicker_extension(validate(path), fraction)


def _press_roll(d, a, k, w):
    """Keep the D100 linear motion and distal bending clock throughout."""
    paths = candidates(d, a, k, w)
    press = paths['small_press']
    if d == 80.:
        return 'small_press', press
    if d < 80.:
        return 'press_roll', _between(paths['small_flat'], press, (d-75.)/5.)
    # Approach the side contact continuously from below D*. The distal
    # command reaches its stop even when the actual jaw is resisted earlier.
    return 'press_open', _between(press, _opening(a, 48.), (d-80.)/5.)


def _side(d, a):
    if d <= 90.:
        return 'load_48', _opening(a, 48.)
    return 'side_load', _opening(a, 48. + (d-90.)*(65.-48.)/5.)


def rule(d, a, k, w, q, sol):
    """Return the strategy and 2001 SI command samples for an estimated pose."""
    if not 50 <= d <= 100:
        raise ValueError('Small rule requires D50–100')
    a = validate(a)
    if d < 62.5:
        name = 'pivot_tip_ease' if d == 50 else 'pivot_roll_ease' if d == 55 else 'tip_roll'
        y=sol['xy_mm'][1]
        path=_tip(d,a,y)
        if 60. < d < 61.5:
            # The shallow end is close to the 33-degree intercept clamp.
            # Keep the opposite end at full opening close to the housing.
            bend=-intercept(y,d,12.)
            amount=min(1.,d-60.)
            if bend < 32.5:
                return 'tip_steer',steer_tip(path,-amount,-2.*amount)
            return 'tip_steer',steer_tip(path,0. if bend >= 51. else -.5*amount,amount)
        if 61.5 <= d:
            # At the 58° intercept stop, further extension can no longer
            # move the jaw behind the centre. Use the side contact early.
            if intercept(y,d,4.) <= -55.:
                from .wide_small_rule import _press
                return 'edge_shift',shift(_press(d,a,k,w)[1],65.)
            return 'tip_settled',seat(path,1.)
        return ('jaw_clock' if d >= 60 else name), path
    if 75 < d < 85:
        return _press_roll(d, a, k, w)
    if 85 <= d < 95:
        return _side(d, a)
    mode, path = fixed_rule(d, a, k, w, q, sol)
    if d < 70:
        fraction = np.interp(d, [62.5, 65., 70.], [0., 1., 0.])
        if d < 64.:
            fraction = max(fraction, min(1., 64.-d))
        return 'edge_shift', shift(path, 65.*fraction)
    if d > 95:
        return apply(d, sol, path)
    return mode, path


def steer_tip(path, bend, preload):
    """Taper the q3 shift to zero as roll completes, then take up slack."""
    out=seat(path,preload)
    out[:,2]+=np.deg2rad(bend)*(_ramp(760,60)-_ramp(925,90))/5.
    return validate(out)
