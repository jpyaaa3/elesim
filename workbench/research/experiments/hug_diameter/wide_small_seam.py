"""Distinguish run-out of clock from late jaw seating at the D62.5 switch."""
from .wide_small_refined import _tip, seat
from .wide_small_edge import shift
from .wide_small_rule import _press


def study(d,a,b,k,w,q,sol):
    out={}
    if d < 62.5:
        path=_tip(d,a,sol['xy_mm'][1])
        for amount in (-2., -1., 1., 2., 3.):
            out[f'load_{amount:g}']=seat(path,amount)
    press=_press(d,a,k,w)[1]
    for t in (0,30,65):
        for early in (False,True):
            key=f'press_{t}_{int(early)}'
            out[key]=shift(press,t,release=early)
    return out


def steer(d,a,b,k,w,q,sol):
    """Move the first contact relative to the wedge, before the t915 impact."""
    from .wide_small_refined import steer_tip
    path=_tip(d,a,sol['xy_mm'][1])
    approaches={}
    for bend in (-1.,-.5,.5,1.):
        for preload in (-2.,1.,2.):
            key=f'lead_{bend:g}_{preload:g}'
            approaches[key]=steer_tip(path,bend,preload)
    return approaches
