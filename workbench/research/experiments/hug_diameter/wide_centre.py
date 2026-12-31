"""Shed axial eccentricity while the cylinder is still on an incline.

The free-body wedge starts lower. The axial moment after the loaded roll
can then tip a cylinder off the finite bars. Retain the tested acquisition
and reduce or shift the squeeze while gravity still has an axial component.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_nudge import paddled
from .wide_settle import seat
from .wide_lift_ease import brake


def centre(d,q,xy,*,width=2.,press=13.,support=0.,decay=0,sag=0.,delay=0.,when=858):
    src=paddled(d,q,xy,angle=6.,stride=40.,bias=width,extra=press)
    if support:
        src=seat(src,d,-5.,support,begin=875,end=982)
    if decay:
        src=brake(src,decay)
    if sag:
        src[:,3]+=np.deg2rad(sag)/5.*(_ramp(TICKS,when,when+45)-_ramp(TICKS,when+80,when+137))
    # Hold the complete trajectory in an inclined position, not only roll.
    if delay:
        clock=np.interp(TICKS,[0,when+51,when+51+delay,TICKS[-1]],[0,when+51,when+51,TICKS[-1]-delay])
        for i in range(4):
            src[:,i]=np.interp(clock,TICKS,src[:,i])
    return validate(src)


def study(d,a,b,k,w,q,sol):
    out={}
    for when,delay,decay in [(858,0,0),(858,0,85),(858,95,0),(820,95,0),(820,0,0)]:
        for sag in (-3.,0.,2.,4.,7.,10.):
            if not sag and when==820 and not delay:
                continue
            name=f'centre_{when}_{delay}_{decay}_{sag:g}'
            out[name]=centre(d,q,sol['xy_mm'],when=when,sag=sag,delay=delay,decay=decay)
    for width in (2.,5.):
        for support in (1.,-1.,2.):
            out[f'center_{width:g}_{support:g}']=centre(d,q,sol['xy_mm'],width=width,support=support)
    return out
