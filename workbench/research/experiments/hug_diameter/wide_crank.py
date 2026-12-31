"""Move the final support outward when a shallow saddle creeps inward.

On D175 the apparent bearing coordinate fell from 151 to 139 mm before
loss of the distal reaction. Opening q3 restores the lost 12 mm in the
static corner model. Change the distal angle by the amount required for
a second, compressive normal too. This is an endpoint design, not an
assertion that every intermediate contact will follow the static model.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_seat import saddle
from .wide_seated import seated


def extend(path,d,finish,effort,onset):
    goal=saddle(d,finish,effort)
    if min(goal['proximal_N'])<0:
        raise ValueError('Unilateral support lost')
    residual=np.deg2rad(goal['q_command_deg'])/5.-path[-1,2:]
    out=path.copy()
    out[:,2:]+=_ramp(TICKS,onset,onset+88)[:,None]*residual
    return validate(out)


def study(d,a,b,k,w,q,sol):
    out={}
    for width,extra,amount in ((2.,13.,0.),(5.,15.,0.),(5.,15.,np.interp(d,[175.,180.,185.],[3.75,2.8,2.1]))):
        base,_=seated(d,q,sol['xy_mm'],width=width,extra=extra,relief=amount,when=875)
        for finish in (0.,3.,6.):
            for effort in (.45,.72):
                for onset in (903,965):
                    name=f'arc_{width:g}_{amount:g}_{finish:g}_{effort:g}_{onset}'
                    out[name]=extend(base,d,finish,effort,onset)
    return out
