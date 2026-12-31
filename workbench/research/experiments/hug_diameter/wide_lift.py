"""D150 motion controls for studying the loaded roll at larger diameters.

Input is a blend of the aligned, measured D150 commands. No physics outcomes
or object measurements are consumed. The nominal contact is the selected
mapper q in total degrees. Distal preload is commanded deflection past the
static contact boundary, not a pressure or a penetration specification.
"""
from functools import lru_cache

import numpy as np

from . import geometry
from .blend import TICKS, validate
from .extension_transfer import _ramp, correct, landmarks


# Frozen vertices and measured event ticks from bank/d150.npz.
VERTICES = ((-98.5, -133.5), (-44.5, -147.5), (-23.5, -137.5))
EVENTS = (0, 716, 735, 794, 1024, 2000)


@lru_cache(maxsize=64)
def postures(d, kernel):
    """Select proximal opening and the matching unloaded distal boundary."""
    if not 150 <= d <= 250:
        raise ValueError('Expected 150–250 mm cylinder')
    q = np.arange(-55., -9.)
    bands = geometry._run('fibers', d, kernel, step=.1, points=q.tolist())
    pairs = [(a, b[0][0]) for a, b in zip(q, bands, strict=True) if len(b) == 1]
    if len(pairs) < 3:
        raise ValueError('Insufficient connected distal support')
    # At larger D, the support of q3 narrows again. Allow the controller to
    # open only as far as the mapper provides an unloaded contact.
    desired = np.clip(-34. + .8*(d-175.), -44., -15.)
    end = min(pairs[:-1], key=lambda x: abs(x[0]-desired))
    start = min(pairs, key=lambda x: abs(x[0]-(end[0]-14.)))
    return pairs[0], start, end


def _reach(path, opened):
    """Advance both bend commands 0.26 s, leaving the original roll and slide."""
    result = path.copy()
    ticks = np.interp(TICKS, [0, opened, 660, 814, 926, 2000],
                      [0, opened, 686, 840, 926, 2000])
    for axis in (2, 3):
        result[:, axis] = np.interp(ticks, TICKS, path[:, axis])
    return validate(result)


def candidates(d, path, kernel, weights, q_deg):
    """Matched development trials. Keys are shared over all positions and sizes."""
    source = validate(path)
    w = np.asarray(weights, float)
    if w.shape != (3,) or not np.isfinite(w).all() or min(w) < -1e-8 or abs(w.sum()-1) > 1e-8:
        raise ValueError('Expected D150 barycentric coordinates')
    target = np.asarray(q_deg, float)
    if target.shape != (2,) or not np.isfinite(target).all() or not np.all((-180 <= target) & (target < 0)):
        raise ValueError('Expected a negative q3,q4 contact in total degrees')
    q150 = w @ VERTICES
    ticks = landmarks(source, q150, EVENTS)
    base, start, end = postures(float(d), kernel)

    def fixed(pair, preload):
        return correct(source, ticks, q150, target, (pair[0], pair[1]-preload))

    def push(preload, fast=False):
        result = fixed(start, preload)
        if fast:
            # Keep the approach roll intact. Complete the active stroke in
            # 1.95 s within 1 rad/s, returning exactly to horizontal.
            result[735:, 1] = result[735, 1]*(1-_ramp(TICKS[735:], 735, 930))
        # In the rolling plane, increasing q3 pushes the distal contact
        # forward. Follow the tight edge in q4 to recover clamping force.
        angle = np.rad2deg(result[:, 1])
        phase = _ramp(angle, -84., -27.)
        phase[:735] = 0.
        result[:, 2:] += phase[:, None]*np.deg2rad(np.subtract(end, start))/5
        return validate(result)

    primary = push(7.5)
    slide = primary.copy()
    # The housing moves with the linear actuator. Hold 10 mm of travel in
    # reserve to change when the object accelerates, with no extra stroke.
    cap = -.010*(1-_ramp(TICKS, 735, 815))
    slide[:, 0] = np.minimum(slide[:, 0], cap)
    return dict(base=fixed(base, 7.5), open=fixed(end, 7.5), push=primary,
                push_early=_reach(primary, ticks[0]), push_fast=push(7.5, fast=True),
                push_slide=validate(slide), soft=push(4.), firm=push(12.))
