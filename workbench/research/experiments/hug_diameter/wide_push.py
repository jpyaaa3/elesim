"""Isolate horizontal reach from closure and preload at the upper limit.

In the old pocket search an extra millimetre of retracted travel also
moved the intended contact a millimetre deeper in arm coordinates. Here
the upright contact and both angle clocks remain unchanged. Translate
the approach back and then advance the arm in the support transfer.
"""
import numpy as np

from .wide_funnel import trajectory
from .wide_sweep import pieces
from .blend import validate


# Original upper-range approach (fn0-250 #3), fast lift (#0) and
# D235 relay reference (fn0-235 #49).
from .wide_align import COEFFICIENTS
from .wide_relay import REFERENCE
UPPER = (*COEFFICIENTS[81],49.,200.)
FAST = (*COEFFICIENTS[85],52.5,176.26)


def drive(source,distance,start):
    """Schedule only the rail, in mm. Contact laws and final pose do not change."""
    if not 0. <= distance <= 56. or not 540. < start < 800.:
        raise ValueError('Outside rail translation design')
    result=source.copy()
    result[:,0]=.001*pieces((0,-120),(240,-120),(540,-distance),
                            (start,-distance),(start+max(40.,distance*2.3),0.))
    return validate(result)


def study(d,a,b,k,w,q,sol):
    out={}
    for name,reference in [('upper',UPPER),('fast',FAST),('relay',REFERENCE)]:
        base=trajectory(d,q,reference)
        out[name]=base
        for travel in (10.,20.,30.,40.,50.):
            for start in (620.,650.,680.):
                out[f'{name}_{travel:g}_{start:g}']=drive(base,travel,start)
    return out
