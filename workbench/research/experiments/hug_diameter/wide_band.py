"""Sever the dependence of roll-start curvature on the radial offset.

A change from -45 to -51 total degrees at t765 changed both the location
of the first contact and the upper opening required for gravitational
centring. The measured depth selects the slide reserve. A single lateral
aim (radius plus offset) sets the pregrip, as an open-loop capture pocket.
"""
import numpy as np

from .wide_tilt import recapture


def band(d,q,xy,*,side,relief,release,catch,duration,extra=15.):
    target=(-.5*d-side,xy[1])
    return recapture(d,q,target,relief,release=release,catch=catch,
                     duration=duration,rest=0.,width=0.,extra=extra)


def study(d,a,b,k,w,q,sol):
    out={}
    pivot=np.interp(d,[175.,180.,185.],[4.45,3.4,2.65])
    for side in (61.5,63.,64.,65.):
        for start,catch,length in [(858,924,22),(858,918,18),(875,935,22)]:
            for level in (pivot-.25,pivot,pivot+.25):
                key=f'band_{side:g}_{start}_{catch}_{level:g}'
                out[key]=band(d,q,sol['xy_mm'],side=side,relief=level,release=start,
                              catch=catch,duration=length)[0]
    return out
