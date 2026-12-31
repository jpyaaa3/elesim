"""Small-object diagnostics separating approach, rolling contact, and hold."""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_small import _join, _contact, _closing_tick, _ramp as cubic


def _guarded(path, hit, *, lean, carry, initial=-58., final=-76.):
    # At zero roll, the arm has 44 mm lateral half-width. Rolling a node
    # while it is alongside a close cylinder sweeps a corner into it.
    # Rotate while retracted, bending toward the unoccupied side, then
    # extend only once the proximal cross section is narrow again.
    out = path.copy()
    out[:, 0] = path[0, 0] + (-carry - path[0, 0]) * _ramp(TICKS, 630, 920)
    out[:, 0] += carry * _ramp(TICKS, hit, hit + 85)
    roll = -90 * cubic(375, 255)
    # With lean=0 both contacts are attempted before lifting. The other
    # trial brings the jaws under load during the first part of the roll.
    out[:, 1] = np.deg2rad(roll + 90 * cubic(hit + 80 - lean, 265))
    opened = np.deg2rad(28.) / 5
    out[:, 2] = _join(path[:, 2], opened, 375, 2)
    out[:, 2] -= opened * cubic(610, 240)
    out[:, 2] += np.deg2rad(initial) / 5 * cubic(hit - 145, 145)
    out[:, 2] += np.deg2rad(final - initial) / 5 * cubic(hit, 80)
    return validate(out)


def slowed(path):
    slow = path.copy()
    source = np.interp(TICKS, [0, 375, 630, 900, 1100, 2000],
                       [0, 375, 580, 675, 875, 1775])
    slow[:, 3] = np.interp(source, TICKS, path[:, 3])
    return slow


def study(d, a, b, k, w, q, sol):
    """Use the D100 command and the estimated diameter, independent of replay."""
    if not 50 <= d < 100:
        raise ValueError('Expected 50–100 mm development diameter')
    path = validate(a)
    if d < 85:
        # Retain D100 q4's shape but allow time for the separate roll and
        # extension. Start the proximal loading at the tight side boundary.
        slow = slowed(path)
        hit = _closing_tick(slow, _contact(d, k))
        return dict(guard_flat=_guarded(slow, hit, lean=0, carry=0.),
                    guard_lean=_guarded(slow, hit, lean=135, carry=0.),
                    guard_carry=_guarded(slow, hit, lean=135, carry=.015))

    # Above the side-root merger the cylinder can keep the distal bend off
    # the hard stop. Change only the supported q3 target after wrapping.
    variants = {}
    for angle in (65, 82, 86):
        out = path.copy()
        shift = cubic(840, 125)
        out[:, 2] += shift * (-np.deg2rad(angle)/5 - path[:, 2])
        variants[f'loaded_{angle}'] = validate(out)
    return variants
