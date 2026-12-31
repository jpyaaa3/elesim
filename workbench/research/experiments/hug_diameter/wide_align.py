"""Steer the near and distal contacts to a common, deeper acquisition.

The experiments at D225 revealed a supported acquisition at the near vertex
and systematic under-rotation of the inner link farther out. Vary *where*
closure occurs rather than just pressing harder at the original point.
"""
import numpy as np

from .wide_residual import command

# Parameters of two distinct catches trained at D225 (ce1, trials 85,15,81).
COEFFICIENTS = {
    85: [-9.21269,13.95151,13.,86.97201,139.92925,-5.899,11.52384,12.862,
         200.71178,-3.,.53856,-7.94065,-9.43109,.51013],
    15: [-7.61085,9.95864,17.39979,75.31735,219.82752,-9.91252,1.12727,0.,
         217.43146,-3.,.54738,26.76584,-8.70576,.57628],
    81: [-6.38476,12.72886,27.95269,72.58768,193.64497,-5.69199,-3.74318,.48823,
         225.49511,-7.46616,.08,-19.91766,-12.,-1.05864],
}


def anchored(d,q,xy,source,*,lateral=52.5,depth=176.26,mix=1.):
    target=np.array([-d/2-lateral,depth])
    planned=np.asarray(xy)+mix*(target-np.asarray(xy))
    return command(d,q,planned,np.array(COEFFICIENTS[source]))


def study(d,a,b,k,w,q,sol):
    out={}
    for source in COEFFICIENTS:
        for side in (49.,52.5,56.):
            for depth in (168.,176.26,188.,200.):
                key=f'align_{source}_{side:g}_{depth:g}'
                try:
                    out[key]=anchored(d,q,sol['xy_mm'],source,lateral=side,depth=depth)
                except ValueError as err:
                    out[key]=str(err)
    return out
