"""Continue lateral aim and roll clamp through the D215 early contact switch."""
from .wide_seated import seated


def study(d,a,b,k,w,q,sol):
    out={}
    # D215 at 2 mm seats in the free scene. At 5 mm the free cylinder moves
    # towards the body at tick 838, before any release. Sample between the
    # two contacts as well as slightly shallower grips with less clamp.
    for width in (0.,1.,2.,2.5,3.,3.5,4.):
        for pressure in (11.,12.,13.):
            for release in (1.,1.4):
                name=f'place_{width:g}_{pressure:g}_{release:g}'
                out[name]=seated(d,q,sol['xy_mm'],width=width,extra=pressure,relief=release)[0]
    return out
