"""Same D215 handoff across two initial base heights.

Free and fixed require different unloading times at 215 mm. Keep the
aggressive early jaw pulse that avoids the plate at both heights, then
independently constrain the sliding interval and the remaining pressure.
"""
from .wide_tilt import recapture


def study(d,a,b,k,w,q,sol):
    out={}
    for width,extra in [(1.,12.),(1.,11.5),(2.,13.)]:
        for correction in (-.6,0.,.4,.7,1.,1.25,1.5):
            for when,duration in [(938,57),(921,22)]:
                if when==921 and correction==0.:
                    continue
                key=f'level_{width:g}_{extra:g}_{correction:g}_{when}'
                out[key]=recapture(d,q,sol['xy_mm'],correction,catch=when,
                                   duration=duration,width=width,extra=extra)[0]
    return out
