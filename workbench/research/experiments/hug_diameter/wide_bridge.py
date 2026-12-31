"""Find the loaded support transition by transporting the D150 lift and
comparing it with an early deliberate placement into the two-node seat."""
import numpy as np

from .blend import validate
from .wide_nudge import paddled
from .wide_lift import candidates
from .extension_transfer import _ramp


def study(d,a,b,k,w,q,sol):
    out = {}
    if d <= 175:
        # Increase preload at the same opening and assess whether the
        # last ten mm of relative drift is specific to the gravity moment.
        via = candidates(d,b,k,w,q)['base']
        for extra in (-3., 3., 6.):
            probe = via.copy()
            probe[:,3] -= np.deg2rad(extra)/5.*_ramp(np.arange(len(probe)),755,937)
            out[f'tight_{extra:g}'] = validate(probe)
        for mix in (.25,.5,.75):
            out[f'blend_{mix:g}'] = validate((1.-mix)*b+mix*via)
    for angle,bias,extra in ((6.,2.,13.),(0.,2.,13.),(6.,2.,9.),(6.,5.,13.),
                              (6.,5.,9.),(6.,-2.,13.),(6.,-2.,9.)):
        if d<=175 and bias not in (2.,5.):
            continue
        label = f'pad_{angle:g}_{bias:g}_{extra:g}'
        try:
            out[label] = paddled(d,q,sol['xy_mm'],angle=angle,stride=40.,bias=bias,extra=extra)
        except ValueError as err:
            out[label] = str(err)
    return out
