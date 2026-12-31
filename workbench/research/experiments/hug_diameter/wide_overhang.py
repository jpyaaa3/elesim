"""Support a small axial overhang, keeping the original acceptance gate.

At the first horizontal hold on the planted D225 replay, the cylinder
centre is beyond the downhill edge. For a circular section tilted by β
relative to horizontal, the bottom reaction gains about R tan β of lever
arm. Test that SMALL signed terminal bias against a zero-angle control,
with a sustained jaw demand instead of a short braking pulse. The measured
terminal pose still has to meet the original roll / slide / drift gates.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_cross import upright
from .wide_relay import relay
from .wide_lift_seat import saddle


def support(source, d, *, angle, pressure, duration, shift=0):
    # Match the velocity of the incoming arc. Decelerate uniformly to end
    # at -angle. Do not alter the acquisition, the stroke or the elbow.
    path = source.copy()
    r = path[:, 1]
    velocity = r[1151]-r[1150]
    end = -np.deg2rad(angle)
    first = 1150+(end-r[1150])/velocity-duration/2.
    if not (1100. < first < 1185. and 0 <= angle <= 4 and 0 < velocity <= .01):
        raise ValueError('Bad overhang approach')
    t = np.clip((TICKS-first)/duration, 0., 1.)
    r[TICKS>=first] = end - .5*velocity*duration*(1.-t[TICKS>=first])**2
    # saddle supplies a reference command. Larger pressure can change
    # the supporting node, so no exact reaction is assumed here.
    goal = saddle(d, -3., pressure)['q_command_deg'][1]
    effort = _ramp(TICKS, 1150+shift, 1181+shift)
    path[:, 3] += (np.deg2rad(goal)/5. - path[:, 3])*effort
    return validate(path)


def start(d, q, xy, target):
    if d <= 225.:
        return upright(d, q, xy, target, lock=True)
    if d <= 232.5:
        return relay(d,q,xy,target['q_deg'],depth=189.,side=46.,reopen=1.)
    return relay(d,q,xy,target['q_deg'],depth=189.,side=49.,reopen=1.)


def factory(target):
    def study(d, a, b, k, w, q, sol):
        original = start(d, q, sol['xy_mm'], target)
        out = dict(original=original)
        for duration in (60., 125.):
            for angle in (0., 2., 4.):
                for pressure in (.6, 1., 1.5, 2., 2.5, 3.5, 4.5):
                    key = f'prop_{duration:g}_{angle:g}_{pressure:g}'
                    out[key] = support(original,d,angle=angle,pressure=pressure,duration=duration)
        return out
    return study
