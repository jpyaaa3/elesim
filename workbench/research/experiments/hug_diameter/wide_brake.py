"""Slow the last arc of roll according to the axial overhang moment.

There is no extra time at the deadline. Replace the short trapezoid stop
with a longer interval of constant angular deceleration while following
the same reference posture on the way to the final seat.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_cross import upright
from .wide_relay import relay


def decelerate(path, duration, pressure=0., *, release=True):
    """Retain the closing motion before braking and preserve the settled grip."""
    r=path[:,1].copy()
    slope=np.diff(r)
    i=1150
    speed=slope[i]
    end=i-r[i]/speed
    first=end-duration/2.
    last=first+duration
    if not (60.<=duration<=160. and 1090.<first<1190. and
            0.<speed<=.01 and abs(r[-1])<1.e-10 and 0<=pressure<=3.):
        raise ValueError('Expected an upright transfer and loaded roll')
    t=np.clip((TICKS-first)/duration,0.,1.)
    window=(TICKS>=first)&(TICKS<=last)
    out=path.copy()
    r_end=int(np.flatnonzero(abs(r[1100:])<1.e-10)[0])+1100
    if release:
        old=np.arange(1100,r_end+1)
        # Recover the reference opening at equal roll. Keep the original
        # relaxation interval, shifting it right only by the extra stop time.
        for j in (2,3):
            out[window,j]=np.interp(-speed*duration/2.*(1.-t[window])**2,r[old],path[old,j])
            after=TICKS>last
            out[after,j]=np.interp(TICKS[after]-last+r_end,TICKS,path[:,j])
    out[TICKS>=first,1]=-speed*duration/2.*(1.-t[TICKS>=first])**2
    # Keep the jaw engaged while the rotational inertia is opposed by
    # contact, then release after the roll has stopped.
    out[:,3]-=np.deg2rad(pressure)/5.*(_ramp(TICKS,first-12.,first+20.)-
                                      _ramp(TICKS,last,last+55.))
    return validate(out)


def factory(target):
    def study(d,a,b,k,w,q,sol):
        out={}
        for name in ('aim','common'):
            try:
                if d<=225:
                    base=upright(d,q,sol['xy_mm'],target,lock=name=='common')
                else:
                    depth=189. if d==230 else 196.
                    base=relay(d,q,sol['xy_mm'],target['q_deg'],depth=depth,
                               side=46. if name=='aim' else 52.,reopen=1.)
                out[name]=base
                for n in (65.,100.,135.):
                    for pressure in (0.,.45,1.25):
                        for linked in (False,True):
                            tag=f'{name}_{n:g}_{pressure:g}_{int(linked)}'
                            out[tag]=decelerate(base,n,pressure,release=linked)
            except ValueError as error:
                if 'tangent' not in str(error) and 'upright' not in str(error):
                    raise
                out[name]=str(error)
        return out
    return study
