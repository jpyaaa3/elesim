"""Gravity centring, with approach depth capped at the upright closure.

A brief dip in commanded normal pressure while the cylinder is inclined
lets gravity move its centre axially onto the finite width of the proximal
links. Close again while the cylinder is moving so it settles before hold.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_nudge import paddled
from .wide_lift_wrap import pregrip


def drift(path,relief,when=858,span=80):
    scaled=path.copy()
    scaled[:,3]+=np.deg2rad(relief)/5.*(_ramp(TICKS,when,when+45)-_ramp(TICKS,when+span,when+span+57))
    return validate(scaled)


def arc(d,q,xy,*,width=2.,extra=13.,cap=0.,angle=6.):
    y=pregrip(d,-25.,8.)['linear_reference_solver_y_mm']
    target=(xy[0],min(xy[1],y+cap-6.))
    return paddled(d,q,target,angle=angle,stride=40.,bias=width,extra=extra)


def study(d,a,b,k,w,q,sol):
    out={}
    for width,extra,cap in [(2.,13.,60.),(2.,13.,0.),(2.,13.,17.),(5.,13.,0.),(5.,15.,0.),(8.,13.,0.)]:
        source=arc(d,q,sol['xy_mm'],width=width,extra=extra,cap=cap)
        for rel in (1.,1.5,2.,2.5,3.):
            name=f'dip_{width:g}_{extra:g}_{cap:g}_{rel:g}'
            out[name]=drift(source,rel)
    source=arc(d,q,sol['xy_mm'])
    for onset in (838,875):
        for rel in (1.5,2.,2.5):
            name=f'when_{onset}_{rel:g}'
            out[name]=drift(source,rel,onset)
    return out
