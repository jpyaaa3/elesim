"""Separate the first static contact and loaded carry at a changing gravity angle."""
from .wide_lift_seat import saddle
from .wide_lift_acquire import approach, tangent
from .wide_lift_wrap import pregrip
from .blend import TICKS, validate
from .extension_transfer import _ramp
import numpy as np


def turn(d,q,xy,load=9,stop=-5,force=.22,*,reserve=True,wait=0,rate=235,slide=0,lead=False):
    """Rotate a supported object, relaxing the clamp onto a proximal pocket.

    The independent slide uses at most the forward travel still available
    at the selected contact. Delay the release to keep both jaws engaged
    while most of the weight is still directed along the cylinder axis.
    """
    target_y = pregrip(d, -25., 8.)['linear_reference_solver_y_mm']
    stroke = float(np.clip(target_y-xy[1],0.,60.)) if reserve else 0.
    touch = tangent(d, tuple(q), tuple(xy), stroke, 0.)
    pressed = tangent(d, tuple(q), tuple(xy), stroke, load)
    path = approach(touch, pressed, lead=lead)
    endpoint = saddle(d, stop, force)['q_command_deg']
    start = 796
    end = start + rate
    path[:,0] += stroke / 1000 * _ramp(TICKS, start+slide, end+slide)
    path[:,1] += np.pi/2 * _ramp(TICKS, start, end)
    path[:,2:] += _ramp(TICKS, start+wait, end+15)[:,None]*(np.deg2rad(endpoint)/5 - path[-1,2:])
    return validate(path)


def study(d,a,b,k,w,q,sol):
    out={}
    for load in [7,13]:
        for stop in [-3,-5,-9]:
            for reserve in [False,True]:
                for wait in (0,70,130):
                    label=f"turn_{load}_{-stop}_{int(reserve)}_{wait}"
                    try:
                        out[label]=turn(d,q,sol['xy_mm'],load,stop,reserve=reserve,wait=wait)
                    except ValueError as exc:
                        out[label]=str(exc)
    return out
