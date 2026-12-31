"""Diagnose a late shear failure after a moving catch.

Separate completing the gravity rotation, taking away squeeze, and seating
the object. Test both sides of equilibrium at precisely the same acquisition.
"""
import numpy as np
from .blend import validate, TICKS
from .extension_transfer import _ramp
from .wide_nudge import paddled
from .wide_lift_seat import saddle


def seat(path,d,angle,press,begin=910,end=1020,*,fade=0.):
    target=np.deg2rad(saddle(d,float(angle),.18)['q_command_deg'])/5
    target[1] -= np.deg2rad(press)/5
    result=path.copy()
    result[:,2:]+=_ramp(TICKS,begin,end)[:,None]*(target-path[-1,2:])
    result[:,3]+=np.deg2rad(fade)/5*_ramp(TICKS,end,end+310)
    return validate(result)


def study(d,a,b,k,w,q,sol):
    out={}
    for bias,extra in [(2.,13.),(5.,13.),(-2.,9.)]:
        source=paddled(d,q,sol['xy_mm'],angle=6.,stride=40.,bias=bias,extra=extra)
        for angle in (-5.,-12.,-3.):
            for press in (-2.,1.,3.,6.):
                label=f'seat_{bias:g}_{angle:g}_{press:g}'
                out[label]=seat(source,d,angle,press,begin=875,end=982)
    return out
