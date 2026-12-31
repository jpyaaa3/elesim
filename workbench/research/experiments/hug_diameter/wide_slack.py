"""Match the release and braking slopes across the D175 pressure transition."""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_seated import seated


def transfer(d,q,xy,amount,*,width=5.,extra=15.,when=858,catch=0.):
    path,offset=seated(d,q,xy,width=width,extra=extra,relief=amount,when=when)
    if catch:
        path[:,3]-=np.deg2rad(catch)/5.*_ramp(TICKS,962,1050)
    return validate(path),offset


def study(d,a,b,k,w,q,sol):
    if d<180:
        low=4. if d>170 else 5.
        levels=low+np.arange(-.25,2.,.25)
    elif d<190:
        levels=np.arange(1.6,4.9,.4)
    else:
        levels=np.arange(1.3,2.2,.1)
    out={}
    for width,extra,when,catch in [(5.,15.,858,0.),(5.,15.,875,0.),
                                  (5.,15.,858,.5),(2.,13.,858,0.)]:
        for level in levels:
            name=f'shift_{width:g}_{extra:g}_{when}_{catch:g}_{level:g}'
            out[name]=transfer(d,q,sol['xy_mm'],round(float(level),5),width=width,
                               extra=extra,when=when,catch=catch)[0]
    return out
