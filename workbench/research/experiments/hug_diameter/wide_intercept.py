"""Bring the near contact forward at the outer edge of the D150 transfer.

D170 #23 struck the plate before first near contact, regardless of
occupancy during hold. Compare an earlier proximal bend with releasing
the far jaw during the closing interval. Keep the loaded pose identical.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift import candidates


def intercept(base, proximal_deg, distal_deg, preload=3.):
    out=base.copy()
    stage=_ramp(TICKS,540,680)-_ramp(TICKS,720,825)
    out[:,2]-=np.deg2rad(proximal_deg)/5.*stage
    out[:,3]+=np.deg2rad(distal_deg*stage-preload*_ramp(TICKS,755,937))/5.
    return validate(out)


def study(d,a,b,k,w,q,sol):
    base=candidates(d,b,k,w,q)['base']
    return {f'pair_{elbow:g}_{jaw:g}':intercept(base,elbow,jaw)
            for elbow,jaw in [(0,1),(0,2),(0,4),(.5,0),(1,0),(2,0),(1,1),(1,2),(2,3),(3,5)]}


def adjustments(d, xy):
    amount = min(1., max(0., (d-165.)/5.))
    preload = 3.*amount
    if d > 170.:
        from .wide_lift_wrap import pregrip
        ref = pregrip(d, -25., 8.)["linear_reference_solver_y_mm"]
        # Beyond rail travel the jaw carries the extra displacement.
        preload += min(d-170., 1.) * (3. if xy[1] > ref else 2.)
    return dict(roll=-amount, preload=preload)


def adjust(base,roll,preload=3.):
    """Move the first node7 sweep before the later two-sided closure."""
    out=intercept(base,0.,0.,preload=preload)
    out[:,1]+=np.deg2rad(roll)*(_ramp(TICKS,55,127)-_ramp(TICKS,192,326))
    return validate(out)


def early(d,a,b,k,w,q,sol):
    base=candidates(d,b,k,w,q)['base']
    return {f'lead_{angle:g}':adjust(base,angle)
            for angle in (-3.,-1.,-.5,-.25,.25,.5,1.,2.,3.,5.)}


def overlap(d, a, b, k, w, q, sol):
    """Compare the D150 intercept and the new lateral support at the seam."""
    from .wide_rules import seat_config
    from .wide_medium import pocket, settle
    side = seat_config(d, sol['xy_mm'])['radial_offset_mm']
    upright = pocket(d, q, sol['xy_mm'], side)
    path = candidates(d, b, k, w, q)['base']
    out = {f'seat_{relief:g}': settle(upright, relief)
           for relief in (1.55, 1.65, 1.75, 1.85, 1.95)}
    out.update({f'late_{preload:g}': adjust(path, -1., preload=preload)
                for preload in (2., 3., 4., 5., 6.)})
    return out
