"""Compare a translation of the upright disk with carrying it in place.

The deeper approach uses the same offline cup and jaw angles as CE1 #85.
Keep the face pressed until the final regrasp. Compare passive grip to a
brief unloading window and a firmer distal seat for the tilted cylinder.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_coast import drift
from .wide_lift_lerp import transfer
from .wide_lift_seat import saddle
from .wide_align import anchored
from .wide_locate import locate


def shoulder(path, d, effort=1.15):
    """Keep the gripper loaded once the falling torque has passed its peak."""
    copy=path.copy()
    goal=saddle(d,-3.,effort)['q_command_deg'][1]
    correction=np.deg2rad(goal)/5.-path[-1,3]
    copy[:,3]+=correction*_ramp(TICKS,1170,1300)
    return validate(copy)


def upright(d,q,xy,target, *, lock=False,opening=.35,side=52.5,depth=176.26):
    stand=target['solutions'][0]['xy_mm'] if not lock else [-d/2-side,depth]
    return transfer(d,q,xy,target['q_deg'],stand,pressure=3.,duration=200,bow=0.,opening=opening)


def factory(target):
    def study(d,a,b,k,w,q,sol):
        xy=sol['xy_mm']
        out={}
        for name,kwargs in [('aim',{}),('common',dict(lock=True)),('closed',dict(opening=0.))]:
            try:
                start=upright(d,q,xy,target,**kwargs)
                out[name]=start
                out[name+'_seat']=shoulder(start,d)
                for amt in (1.,2.,3.):
                    out[f'{name}_dip_{amt:g}']=drift(start,amt,when=1160)
            except ValueError as e:
                out.setdefault(name,str(e))
        for i in (81,85):
            try:
                start=anchored(d,q,xy,i)
                out[f'free_{i}']=start
                out[f'free_{i}_dip']=drift(start,2.,when=795)
            except ValueError as e:
                out[f'free_{i}']=str(e)
        for width in (5.,8.):
            try:
                start=locate(d,q,xy,width=width)
                out[f'load_{width:g}']=start
                for amt in (1.,2.):
                    out[f'load_{width:g}_dip{amt:g}']=drift(start,amt)
            except ValueError as e:
                out[f'load_{width:g}']=str(e)
        return out
    return study
