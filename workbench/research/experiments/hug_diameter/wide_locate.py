"""Separate target depth for the closure from stroke available for the roll.

The far vertices start ahead of the lifting pocket. Opening the gripper for
the given depth can draw them in. Aim at the pocket instead, maintaining
different slide reserves so a near disk is not caught prematurely.
"""
import numpy as np

from .wide_nudge import paddled
from .wide_settle import seat
from .wide_lift_wrap import pregrip


def locate(d,q,xy,*,depth=0.,width=5.,press=13.,support=1.,end=-5.,advance=6.,stride=40.):
    y0=pregrip(d,-25.,8.)['linear_reference_solver_y_mm']
    # y0 is the upright release pocket. A stroke of zero cannot slide
    # the centre backwards. Keep the estimate present through the ramp.
    y=min(xy[1],y0+depth-stride*.15)
    path=paddled(d,q,(xy[0],y),angle=advance,stride=stride,bias=width,extra=press)
    return seat(path,d,end,support,875,982)


def study(d,a,b,k,w,q,sol):
    out={}
    for depth in (-18.,0.,12.):
        for width in (2.,5.,8.,11.):
            for press in (10.,13.,15.):
                key=f'depth_{depth:g}_{width:g}_{press:g}'
                try:
                    out[key]=locate(d,q,sol['xy_mm'],depth=depth,width=width,press=press)
                except ValueError as err:
                    out[key]=str(err)
    return out
