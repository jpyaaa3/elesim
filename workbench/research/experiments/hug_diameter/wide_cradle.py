"""Two loaded postures with a slide reserve for the upright acquisition.

A developed prior taught the timing, but this family only consumes pose and
diameter; no learned commands. The measured xy fixes linear alignment. A
flat arm can pass the object on the ZED-safe side while the rail retracts.
"""
from .wide_lift_seat import saddle
from .wide_lift_wrap import pregrip
from .wide_sweep import pieces, SCALE
from .blend import validate
import numpy as np


def cradle(d,xy,angle=-25,load=8,stop=-5,tension=.30,*,advance=0,shift=0,
           start=780,rate=225,blend=0,lead=0,step=0,position=2,phase=0):
    first=pregrip(d,angle,load,position)
    rest=saddle(d,stop,tension,position)
    a,b=first['q_command_deg']
    c,e=rest['q_command_deg']
    reserve=np.clip(first['linear_reference_solver_y_mm']-xy[1]+shift,0.,60.)
    begin=start+advance
    path=np.empty((2001,4))
    path[:,0]=pieces((0,-120),(285,-reserve),(begin,-reserve),(begin+max(150,rate),0))
    path[:,1]=pieces((0,0),(285,0),(495,-90),(start,-90),(start+rate,0))
    # Keep the cylinder outside the bent distal segment's sweep. Begin
    # closing the jaw while the proximal link is still nearly tangential.
    for i,left,v,target,delay in [(2,-170,a,c,lead),(3,170,b,e,0)]:
        v1 = 0 if i==2 else -62
        near = v+step if i==2 else v+15
        close = 728+delay
        path[:,i]=pieces((0,left),(285,0),(485,v1),(654+delay,near),(close,v),
                         (start+blend,v),(start+rate+phase,target))
    return validate(path*SCALE)


def study(d,a,b,k,w,q,sol):
    xy=sol['xy_mm']
    out={}
    for angle in [-15,-25,-35]:
        for load in (7,14):
            for end in ((-10,.4),(-7.5,.4),(-5,.28),(-3,.15)):
                for adv in (-90,20):
                    name=f'cradle_{-angle}_{load}_{-end[0]}_{adv}'
                    out[name]=cradle(d,xy,angle,load,*end,advance=adv,step=8)
    return out
