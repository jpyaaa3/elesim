"""Test open-loop roll timing and hold drift at D100 and D110."""
import numpy as np

from .blend import TICKS, blend, validate


def delay(path, ticks):
    """Close the distal jaw ahead of the roll, keeping its time history."""
    out = path.copy()
    # Speed recovery starts only after the rapid part of the roll.
    t = np.interp(TICKS, [0, 650, 750, 1050, 1200, 2000],
                  [0, 650, 750-ticks, 1050-ticks, 1200, 2000])
    out[:, 1] = np.interp(t, TICKS, path[:, 1])
    return validate(out)


def settle(path, *, axes=(1, 2), freeze=False):
    """End the slow drift once both fingers have taken up the load."""
    out = path.copy()
    t = np.interp(TICKS, [0, 1040, 1190, 2000], [0, 1040, 1490, 2000])
    for axis in axes:
        if freeze:
            out[1040:, axis] = path[1040, axis]
        else:
            out[:, axis] = np.interp(t, TICKS, path[:, axis])
    return validate(out)


def apply(d, sol, path):
    """Taper the D100 lag to zero at both adjoining five-mm samples."""
    amount = max(0., 1. - abs(d-100.)/5.)
    if amount == 0.:
        return 'unchanged', path
    return 'lag_6', delay(path, 6.*amount)


def study(planner):
    def variants(d, a, b, k, w, q, sol):
        if d == 100:
            # The horizontal clearance becomes limiting near the base.
            local = np.clip((220.-sol['xy_mm'][1])/40., 0., 1.)
            return dict(control=a, lag_6=delay(a, 6.), lag_12=delay(a, 12.),
                        lag_near=delay(a, 12.*local))
        if d != 110:
            raise ValueError('Expected D100 or D110')
        # Preserve the previous control even when the main planner adopts
        # a new hold correction at this diameter.
        path = blend('brace', q, d, *planner.src.banks, planner.vertices(d))[0]
        return dict(control=path, fast_settle=settle(path), fast_roll=settle(path, axes=(1,)),
                    static_hold=settle(path, freeze=True))
    return variants
