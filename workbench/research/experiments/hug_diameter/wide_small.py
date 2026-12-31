"""D100 transfer hypotheses for 50–100 mm, without replay feedback.

The distal bend already reaches its negative stop on all three source paths.
Use the proximal bend to close a side contact, and separate that motion from
roll to distinguish capture losses from motion during the lift.
"""
from functools import lru_cache

import numpy as np

from . import geometry
from .blend import TICKS, validate


DT = geometry.MANIFEST['dt_s']
STOP_DIAMETER = float(50 / np.tan(np.pi / 10) - 70.46)
STEP = np.minimum(geometry.MANIFEST['max_step'],
                  np.array(geometry.MANIFEST['required_physics']['command_slew_per_s']) * DT)


@lru_cache(maxsize=128)
def _contact(d, kernel):
    # At the D50 distal stop this q3 places the centre close to the end of
    # the 89 mm gripper face, on the positive side root. A flatter q3 can
    # move contact off that face. Larger cylinders meet it before the stop.
    tight, _ = geometry._bands(np.array([-58.]), d, kernel)
    return float(tight[0])


def _ramp(start, duration):
    u = np.clip((TICKS - start) / duration, 0., 1.)
    return u * u * (3. - 2. * u)


def _join(original, target, tick, axis):
    """Retain the source while a slew-limited connection is still possible."""
    room = np.maximum(tick - TICKS, 0.) * STEP[axis]
    return np.clip(original, target - room, target + room)


def _closing_tick(path, threshold):
    crossings = np.flatnonzero(np.rad2deg(path[:, 3]) * 5 <= threshold + 1e-5)
    if not len(crossings):
        raise ValueError('D100 path does not reach the target contact interval')
    return int(crossings[0])


def candidates(d, path, kernel, weights):
    """Return open-loop candidates for one D100 barycentric path, in SI units."""
    d = float(d)
    w = np.asarray(weights, dtype=float)
    if (not 50 <= d <= 100 or w.shape != (3,) or not np.isfinite(w).all()
            or w.min() < -1e-9 or abs(w.sum()-1) > 1e-9):
        raise ValueError('Expected a small diameter and three convex D100 weights')
    path = validate(path)
    if d == 100:
        return {key: path.copy() for key in ('small_quiet', 'small_press', 'small_flat')}

    # Nominal distal stop with q3=-80 degrees is already beyond self
    # clearance for D60 and D75. Leave a margin at the terminal bend.
    q3 = np.deg2rad(-76.) / 5
    stop = _closing_tick(path, -180.)
    hit = _closing_tick(path, _contact(d, kernel))

    # First isolate the effect of a constant loaded q3 and a quiet roll.
    # Suppress residual rotation only after the nominal lift.
    quiet = path.copy()
    quiet[:, 2] = _join(path[:, 2], q3, stop, 2)
    quiet[:, 1] = _join(path[:, 1], 0., stop + round(2. / DT), 1)

    # Close q3 while keeping q4 loaded. A 0.8 s cubic has peak speed
    # 33.75 deg/s total, below the allowed total bend rate.
    duration = round(.8 / DT)
    loaded = hit + duration
    press = quiet.copy()
    start = np.deg2rad(-58.) / 5
    target = start + (q3 - start) * _ramp(hit, duration)
    press[:, 2] = _join(path[:, 2], target, hit, 2)

    # Keep the opening motion, square the arm while the gripper is still
    # open, and start the roll only after a short stable-contact interval.
    flat = press.copy()
    level = _closing_tick(path, -130.)
    flat_roll = geometry.MANIFEST['lower'][1]
    roll = flat_roll * (1. - _ramp(loaded + round(.2 / DT), round(3. / DT)))
    flat[:, 1] = _join(path[:, 1], roll, level, 1)

    variants = dict(small_quiet=quiet, small_press=press, small_flat=flat)
    if d > 95:
        strength = (100. - d) / 5.
        for variant in variants.values():
            variant[:, 1:3] = path[:, 1:3] + strength * (variant[:, 1:3] - path[:, 1:3])
    return {key: validate(value) for key, value in variants.items()}
