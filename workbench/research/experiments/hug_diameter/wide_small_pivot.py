"""Use the same roll and closing motion for fixed and planted bodies."""
import numpy as np

from .blend import validate
from .wide_small import _closing_tick, candidates
from .wide_small_clock import retime
from .wide_small_guard import _guarded, slowed
from .wide_small_level import seat
from .wide_small_load import _finish
from .wide_small_rule import rule
from .wide_small_scoop import intercept


def pivot(d, a, y, *, advance=0., bearing=4., gain=1., load=None):
    """Set the roll clock from the tip intercept, independently of body pose."""
    if not 50 <= d < 62.5:
        raise ValueError('Expected a retracted tip approach')
    path = slowed(validate(a))
    hit = _closing_tick(path, -180.)
    ref = min(-33., intercept(y, d, 12.))
    initial = min(-33., intercept(y, d, bearing))
    lead = 120. + gain*np.clip(2.*(-ref-36.), 0., 30.) + advance
    out = _guarded(path, hit, lean=lead, carry=0., initial=initial)
    if load is None:
        load = -78. if d >= 57.5 else -76.
    if load != -76.:
        out = _finish(out, 1140, load)
    return retime(out)


def study(d, a, b, k, w, q, sol):
    if d in (65, 80, 90):
        control = rule(d, a, k, w, q, sol)[1]
        if d == 90:
            return dict(control=control, load_48=_finish(a, 840, -48.))
        paths = candidates(d, a, k, w)
        if d == 80:
            # Bring weight onto the grip during closing, instead of
            # allowing a second tilted contact mode before the roll.
            return dict(control=control, small_press=paths['small_press'],
                        small_quiet=paths['small_quiet'])
        # Keep the same acquisition and progressively take up the loss
        # of compression as the cylinder seats under load.
        return dict(control=control, load_draw=_finish(paths['small_press'], 912, -71., -7.),
                    half_draw=_finish(paths['small_press'], 912, -71., -3.5))
    args = (d, a, sol['xy_mm'][1])
    if 50 <= d < 52.5:
        base = (slowed(validate(a)), d, args[2])
        return dict(control=rule(d, a, k, w, q, sol)[1],
                    level_tip=seat(*base, advance=False),
                    pivot_tip_ease=seat(*base, advance=False, ease=True),
                    pivot_half=pivot(*args, gain=.5, bearing=8.),
                    pivot_shallow=pivot(*args, gain=.5, bearing=4.))
    if 52.5 <= d < 57.5:
        # At 12 degrees the cylinder stayed clear of the wedge. At four
        # degrees four lanes struck it. Slow the final roll to reduce slip.
        base = (slowed(validate(a)), d, args[2])
        return dict(level_roll=pivot(*args, bearing=12.),
                    pivot_mid=pivot(*args, bearing=8.),
                    pivot_rear=pivot(*args, bearing=10.),
                    pivot_mid_ease=seat(*base, bearing=8., ease=True),
                    pivot_rear_ease=seat(*base, bearing=10., ease=True),
                    pivot_roll_ease=seat(*base, bearing=12., ease=True),
                    pivot_late=pivot(*args, gain=.8, bearing=8.))
    # D60 had most hold resets near the slew cap, where changing the
    # requested intercept alone leaves the actual approach unchanged.
    return dict(level_both=pivot(*args),
                pivot_early=pivot(*args, advance=6.),
                pivot_lead=pivot(*args, advance=12.),
                pivot_release=pivot(*args, advance=6., load=-77.),
                pivot_press=pivot(*args, advance=6., load=-79.))
