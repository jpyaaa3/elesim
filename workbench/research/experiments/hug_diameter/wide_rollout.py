"""Control the speed at which a moving catch opens into an axial support.

Synchronous closure reduces the floor shear compared with an already
settled, slipping grasp. Reach the final q4 along the same path as the
D225 moving catch, but start feeding the proximal contact out earlier.
"""
import numpy as np
from .blend import validate, TICKS
from .extension_transfer import _ramp
from .wide_lift_acquire import tangent, approach
from .wide_lift_seat import saddle
from .wide_sweep import pieces,SCALE


def feed(d,q,xy,*,push=-4.,clamp=14.,finish=100,delay=0.,sag=0.,reserve=6.,cap=-5.):
    wrap=tangent(d,tuple(q),tuple(xy),reserve,0.)
    u,v=wrap['q_command_deg']
    a,b=saddle(d,cap,.18)['q_command_deg']
    result=approach(wrap,wrap)/SCALE
    result[:,0]=pieces((0,-120),(240,-120),(540,-reserve),
                       (652,-reserve),(652+max(68.,reserve*2.3),0.))
    result[:,1]=pieces((0,0),(325,0),(525,-90),(664,-90),(874,0))
    # A deeper proximal bend rotates the distal normal towards +x, but
    # the tip must stay behind the object or it simply pushes it away.
    result[:,2]=pieces((0,-170),(360,50),(470,50),(643,u+13),
                       (676,u+push),(688+delay,u+push),(688+delay+finish,a))
    result[:,3]=pieces((0,170),(360,-38),(639,v+11),(683,v-clamp),
                       (710,v-clamp),(878,b))
    result[:,3]+=sag*(_ramp(TICKS,689,750)-_ramp(TICKS,759,884))
    return validate(result*SCALE)


def study(d,a,b,k,w,q,sol):
    out={}
    for push in (-4.,-10.):
        for clamp in (11.,16.,21.):
            for finish in (112,176):
                for sag in (-4.,0.,4.):
                    name=f'feed_{push:g}_{clamp:g}_{finish}_{sag:g}'
                    try:
                        out[name]=feed(d,q,sol['xy_mm'],push=push,clamp=clamp,finish=finish,sag=sag)
                    except ValueError as error:
                        out[name]=str(error)
    return out
