"""Separate reaching the two-corner support from reaching horizontal.

Delay the swing after capture without slowing the proximal opening. At
the shallow elbow pose a small q4 relief can allow the cylinder to slide
axially under gravity. Compare a direct finish and a pause near horizontal,
with and without a coordinated change of the support height.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_cross import upright
from .wide_lift_roll import tilted


def finish(d, source, mode):
    """Compare braking to an 8° incline followed by a gentle final turn."""
    if mode == 'direct':
        return source.copy()
    if mode not in ('pause', 'raise'):
        raise ValueError('Unknown landing mode')
    path = source.copy()
    first = 1160
    start = path[first, 1]
    speed = start-path[first-1, 1]
    goal = np.deg2rad(-8.)
    if not start < goal or speed <= 0.:
        raise ValueError('Expected a rising loaded roll before horizontal')
    length = 2.*(goal-start)/speed
    stop = first+length
    u = np.clip((TICKS-first)/length, 0., 1.)
    path[first:, 1] = (goal+(start-goal)*(1.-u[first:])**2)
    # Let the supported object settle. The last arc uses a smooth cubic
    # so that both roll velocities are zero at the join.
    v = np.clip((TICKS-stop-40.)/130., 0., 1.)
    path[:, 1] -= goal*v*v*(3.-2.*v)
    if mode == 'raise':
        q0, q1 = [np.array(tilted(d, q3, .15, -8.)['q_command_deg']) for q3 in (-3., -7.)]
        # Raise the nominal corner seat while tracking jaw tangency. Undo
        # both bends in the second half of the final turn.
        shape = _ramp(TICKS, stop-5., stop+30.)-_ramp(TICKS, stop+90., stop+155.)
        path[:, 2:] += np.deg2rad(q1-q0)/5.*shape[:, None]
    return validate(path)


def glide(path, delay, relief):
    """Delay only the roll. Actuate q4 near the end of the q3 opening."""
    if not 0 <= delay <= 47 or abs(relief) > 1.5:
        raise ValueError('Outside delayed-roll study')
    source = path.copy()
    time = TICKS-delay*_ramp(TICKS, 1060, 1150)
    source[:, 1] = np.interp(time, TICKS, path[:, 1])
    # Use a brief window centred at the end of elbow motion, before the
    # optional raise. The small seat adjustment follows the delayed roll.
    # q3 is fully extended at 1175. Hold both bend commands until the
    # delayed roll reaches the old angle, then replay the original tail.
    phase = np.maximum(1175., TICKS[1175:]-delay)
    for j in (2, 3):
        source[1175:, j] = np.interp(phase, TICKS, path[:, j])
    change = _ramp(TICKS, 1138, 1166)-_ramp(TICKS, 1183, 1215)
    source[:, 3] += np.deg2rad(relief)/5.*change
    return validate(source)


def factory(target):
    def study(d, a, b, k, w, q, sol):
        base = upright(d, q, sol['xy_mm'], target)
        # At q3 = -3° and roll -35°, the predicted closure relative to
        # t1175 is about 0.4° lower at D220 than D225.
        levels = np.round(np.array([-.2, .25, .7, 1.15])+.08*(d-225.), 4)
        out = {}
        for mode in ('direct', 'pause', 'raise'):
            source = finish(d, base, mode)
            out[f'glide_{mode}_0_0'] = source
            for delay in (32, 37, 42, 47):
                for relief in levels:
                    key = f'glide_{mode}_{delay}_{relief:g}'
                    out[key] = glide(source, delay, relief)
        return out
    return study
