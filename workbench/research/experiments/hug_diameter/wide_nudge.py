"""Correct lateral deficit mechanically during the empty roll.

At the widest orientation, a 35 by 44 mm half-section sweeps 56.22 mm.
Use a controlled proximal contact rather than the earlier accidental
impact. No sensor or ground truth is supplied during the episode.
"""
import numpy as np
from .blend import validate
from .wide_sweep import pieces, SCALE
from .wide_lift_pulse import pulse


def paddled(d,q,xy,*,angle=0.,stride=0.,bias=0.,extra=10.,opening=0.,delay=-10.):
    x,y=xy
    h=np.hypot(35.,44.)
    # The travel of the arm during a gentle corner push can carry a
    # fraction of the forward stroke. Compare no translation and half.
    lateral=max(-x,d/2+h+(.5-max(50,y-119.5)/150)*angle*.25)
    app=[-lateral-bias,y+stride*.15]
    cmd=pulse(d,q,app,extra,delay,opening,0.)
    old=cmd/SCALE
    stroke=-old[600,0]
    old[:556,0]=pieces((0,-120),(305,-stroke-stride),(330,-stroke-stride),
                       (461,-stroke),(540,-stroke))[:556]
    # Approach at the chosen angle *before* the widest section sweeps
    # the centreline and reverse the bend slowly after that point.
    old[:466,2]=pieces((0,-170),(282,angle),(465,angle))[:466]
    end=old[630,2]
    old[466:631,2]=pieces((0,angle),(465,angle),(630,end))[466:631]
    return validate(old*SCALE)


def study(d,a,b,k,w,q,sol):
    xy=sol['xy_mm']
    out={}
    for angle in (-8.,0.,6.):
        for stride in (0.,40.):
            for bias in (-4.,2.):
                for extra in (9.,13.):
                    key=f'pad_{angle:g}_{stride:g}_{bias:g}_{extra:g}'
                    try:
                        out[key]=paddled(d,q,xy,angle=angle,stride=stride,bias=bias,extra=extra)
                    except ValueError as exc:
                        out[key]=str(exc)
    for extra in (6.,9.,12.):
        out[f'normal_{extra:g}']=pulse(d,q,xy,extra,-10.,0.,0.)
    return out
