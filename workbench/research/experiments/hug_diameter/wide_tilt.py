"""Temporarily release near static slip, recapture before the axial escape.

The timing below is in ticks. The moving contact has its own deflection
and the tilt lags the command by about ten ticks. Closing too early loses
the small shift the free torso needs. Closing too late lets the centre
pass the other side of the proximal contacts or strike the housing.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_seated import seated


def recapture(d,q,xy,amount,*,release=858,catch=925,duration=22,rest=0.,width=5.,extra=15.):
    base,offset=seated(d,q,xy,width=width,extra=extra,relief=0.)
    shape=_ramp(TICKS,release,release+45)-_ramp(TICKS,catch,catch+duration)
    base[:,3]+=np.deg2rad(amount*shape+rest*_ramp(TICKS,940,1000))/5.
    return validate(base),offset


def study(d,a,b,k,w,q,sol):
    out={}
    # Distal pressure around t914 drops by about 3.2 N per degree of
    # commanded opening in D175. D200 needs roughly 2 degrees instead.
    pivot=float(np.interp(d,[175,180,185,190,200],[4.45,3.55,2.7,2.,1.75]))
    for amount in np.round(pivot+np.array([-.2,-.1,0.,.1,.2]),4):
        for when,length in [(918,18),(924,22),(930,24),(936,22)]:
            for rest in (0.,1.5):
                name=f'hold_{amount:g}_{when}_{length}_{rest:g}'
                out[name]=recapture(d,q,sol['xy_mm'],amount,catch=when,duration=length,rest=rest)[0]
    return out
