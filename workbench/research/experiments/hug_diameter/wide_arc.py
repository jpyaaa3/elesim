"""Resolve the crossing of the axial-slip threshold between D200 and D215.

The nominal D205 late failures land outside the support on the negative
side. Compare a little more relief and a later release at the same elbow
aim. The signed angle changes the distal *command*, never a physics state.
"""
from .wide_tilt import recapture


def study(d,a,b,k,w,q,sol):
    out={}
    for width,when,levels in [(5.,858,(1.35,1.55,1.6,1.65,1.7)),
                              (5.,875,(1.6,1.8,2.)),(2.,858,(1.45,1.6))]:
        for level in levels:
            path,_=recapture(d,q,sol['xy_mm'],level,release=when,catch=when+80,
                             duration=57,rest=0.,width=width,extra=15. if width==5. else 13.)
            out[f'arc_{width:g}_{when:g}_{level:g}']=path
    return out
