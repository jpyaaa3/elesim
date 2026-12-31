"""Test axial centring while the upright cylinder still touches the floor.

Vary the roll lead during the brief reopening after the upright transfer.
Move the proximal opening slightly ahead or behind the roll during lift.
Each profile recovers the same slide, roll and both bends before the hold.
Use identical commands for fixed and planted replay, with no body input.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_lerp import transfer


def catch(source, angle, advance):
    """Add a transient roll lead in degrees and a q3 phase shift in ticks."""
    if not 0. <= angle <= 9. or abs(advance) > 8.:
        raise ValueError('Outside upright catch study')
    path = source.copy()
    # Give the hand a head start opening both bends. The lead is already
    # present when the hand closes and tapers off during the upward swing.
    lead = _ramp(TICKS, 976, 1000)-_ramp(TICKS, 1020, 1100)
    path[:, 1] += np.deg2rad(angle)*lead
    # Shift only the reopening limb of q3, leaving q4 and the slide intact.
    # A positive shift relieves the jaw load as the elbow opens earlier.
    phase = _ramp(TICKS, 1045, 1100)-_ramp(TICKS, 1165, 1210)
    path[:, 2] = np.interp(TICKS+advance*phase, TICKS, source[:, 2])
    return validate(path)


def factory(target):
    """Use point 45 of the same chart for the upright transfer endpoint."""
    def study(d, a, b, k, w, q, sol):
        out = {}
        for opening in (.35, .6, .86):
            base = transfer(d, q, sol['xy_mm'], target['q_deg'], target['solutions'][0]['xy_mm'],
                            pressure=3., duration=200, bow=0., opening=opening)
            for angle in (0., 3., 6., 9.):
                for advance in (0., -8., 8.):
                    name = f'catch_{opening:g}_{angle:g}_{advance:g}'
                    out[name] = catch(base, angle, advance)
        return out
    return study
