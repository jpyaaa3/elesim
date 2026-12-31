"""Try to rescue a single near-complete rotation, not the best mean lift.

At D240, candidate 89 hit the housing at t844 (511 mm peak clearance
on point 21). The other points struck the plate near t687. Keep the
early catch intact but open the elbow earlier to gain forward clearance
before the jaw unloads. Also try the less aggressive D235 catch, which
does not require moving to a common XY target first.
"""
import numpy as np

from .wide_funnel import trajectory


NEAR = (-9.21269,13.95151,13.,86.97201,131.41372,-9.189,11.52384,12.862,
        206.02935,-3.01116,.642,-7.94065,-9.43109,.43456,52.5,168.)
HIGH = (-6.65637,15.6616,13.,92.82133,166.36656,-8.93879,10.81705,10.5276,
        197.2287,-3.55139,.7801,-29.08537,-10.74166,.56499,50.17404,167.01927)


def profile(alpha, advance, pressure):
    p = np.array(HIGH)*alpha + np.array(NEAR)*(1.-alpha)
    p[4] -= advance  # opening span in ticks
    p[5] += pressure  # q4 release in degrees
    return p


def study(d,a,b,k,w,q,sol):
    out = {}
    for alpha in (0., .25, .5, .75, 1.):
        for advance in (0., 8., 16., 24., 32.):
            for pressure in (-1., 0., 1., 2.):
                name = f'arc_{alpha:g}_{advance:g}_{pressure:g}'
                out[name] = trajectory(d, q, profile(alpha, advance, pressure))
    return out


def bridge(d,a,b,k,w,q,sol):
    """Full triangle check of the D238 clearance arc."""
    return {'arc_0.25_24_0':trajectory(d,q,profile(.25,24.,0.))}


def settle_window(d,a,b,k,w,q,sol):
    """The D190 failures occur after the rod has lifted past 525 mm.
    Compare the duration and depth of release, keeping the approach fixed.
    """
    from .wide_seated import seated
    return {f'seat_{t}_{angle:g}':seated(d,q,sol['xy_mm'],relief=angle,when=t)[0]
            for t in (858,867,875) for angle in (1.65,1.7,1.75,1.8)}


def reach_limit(d,a,b,k,w,q,sol):
    """D190 #36,40 cross 49° at stroke start, unlike #31,37,43.
    Cap the lateral aiming point before computing the loaded tangent.
    This changes no true cylinder position, and respects the corner sweep.
    """
    from .wide_seated import seated
    x,y=sol['xy_mm']
    return {f'cap_{r:g}':seated(d,q,(max(x,-d/2-r),y),relief=1.8,when=875)[0]
            for r in (58.,59.,60.,60.5,60.75)}
