"""Brake the loaded roll before the cylinder reaches horizontal.

The measured long holds can fail after axial overshoot near the end of
rotation. Keep the acquisition, slide, commanded bends and final roll.
Compare a longer stop and a brief pause with the raised hand still
inclined. All profiles end at exactly zero roll.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_lerp import PARAMS
from .wide_nudge import paddled
from .wide_residual import command
from .wide_settle import seat


def brake(source, lead, *, pause=False):
    """Match the incoming roll speed and taper it linearly to zero."""
    active = np.flatnonzero(np.abs(source[:, 1]) > 1e-8)
    stop = int(active[-1]+1)
    if not 40 <= lead <= 95 or stop <= lead or stop > 1100:
        raise ValueError('Outside late roll study')
    begin = stop-lead
    a = source[begin, 1]
    speed = a-source[begin-1, 1]
    goal = np.deg2rad(-2.5) if pause else 0.
    if speed <= 0. or a >= goal:
        raise ValueError('Expected incoming upward roll')
    duration = 2.*(goal-a)/speed
    u = np.clip((TICKS[begin:]-begin)/duration, 0., 1.)
    path = source.copy()
    path[begin:, 1] = goal+(a-goal)*(1.-u)**2
    if pause:
        resume = begin+duration+70
        path[:, 1] -= goal*_ramp(TICKS, resume, resume+100)
    return validate(path)


def study(d, a, b, k, w, q, sol):
    xy = sol['xy_mm']
    out = {}
    sources = [(5., 13., 0.)]+[(bias, extra, 1.) for bias in (5., 8., 11.) for extra in (13., 15.)]
    paths = {}
    for bias, extra, press in sources:
        cmd = paddled(d, q, xy, angle=6., stride=40., bias=bias, extra=extra)
        key = f'pad_{bias:g}_{extra:g}_{press:g}'
        paths[key] = seat(cmd, d, -5., press, begin=875, end=982) if press else cmd
    paths['ce85'] = command(d, q, xy, PARAMS)
    for key, path in paths.items():
        out[f'{key}_direct'] = path
        out[f'{key}_short'] = brake(path, 48)
        out[f'{key}_long'] = brake(path, 85)
        out[f'{key}_pause'] = brake(path, 65, pause=True)
    return out
