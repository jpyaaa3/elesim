"""Translate to an intermediate upright support, then use the wider catch.

D235 capture development individual 49 from fn0 lifted the interior points at
depths of 187 and 199 mm, but swept both extreme depths into the housing.
Separate the pre-positioning depth from the roll reference depth. The latter
is commanded: displacement due to friction is left entirely to physics.
"""
import numpy as np
from .blend import validate
from .wide_lift_lerp import transfer
from .wide_funnel import trajectory


REFERENCE = (-9.21269,13.95151,13.,86.97201,137.30898,-9.81043,11.52384,12.862,
             201.8243,-3.,.63794,-7.94065,-9.43109,.40041,52.5,168.)


def relay(d,q,xy,seed,*,depth=194.,side=48.,reopen=.35,aim=168.,mid=-9.81043):
    params=np.array(REFERENCE)
    params[5]=mid
    params[-1]=aim
    catch=trajectory(d,seed,params)
    # Join while roll and rail are still stationary. The residual at maximal
    # compression lets the initial estimate influence the grasp directly.
    centre=(-d/2.-side,depth)
    path=transfer(d,q,xy,seed,centre,pressure=3.,duration=200,bow=0.,opening=0.)
    join=1000
    old=path[965,2:].copy()
    cap=old+reopen*(catch[643,2:]-old)
    path[965:join,2:]=np.linspace(old,cap,35,endpoint=False)
    path[join:]=catch[643:643+len(path)-join]
    # Arrive at the common stroke with the hands still touching the object.
    # Recover continuously even where a deeper centre requires a more
    # negative incoming q3. Allow no jump at either endpoint of the join.
    max_step=np.deg2rad(.81)/5.
    for t in range(join,join+70):
        goal=path[t,2:]
        if t<join+38:
            goal=np.minimum(goal,cap)
        path[t,2:]=np.clip(goal,path[t-1,2:]-max_step,path[t-1,2:]+max_step)
    return validate(path)


def factory(target):
    def study(d,a,b,k,w,q,sol):
        out=dict(raw=trajectory(d,q,REFERENCE))
        seed=target['q_deg']
        for depth in (182.,189.,196.,203.):
            for side in (46.,49.,52.):
                for opening in (.15,.55,1.):
                    try:
                        path=relay(d,q,sol['xy_mm'],seed,depth=depth,side=side,reopen=opening)
                    except ValueError as exc:
                        path=str(exc)
                    out[f'relay_{depth:g}_{side:g}_{opening:g}']=path
        return out
    return study
