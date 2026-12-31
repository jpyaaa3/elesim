"""Acquire the object while the arm is already rotating.

Close with the corner which will carry the cylinder, instead of switching
edges after acquisition.  Time the advancing stroke to the retreat of the
jaw and the proximal link.  Controls: phase of first touch, which support
moves first, closure demand, and initial extension.
"""
import numpy as np
from .wide_lift_acquire import approach, tangent
from .wide_lift_seat import saddle
from .blend import validate
from .wide_sweep import pieces, SCALE


def swing(d,q,xy,*,phase=30,load=10,prox=0,reserve=28,final=-5,force=.18,delay=0):
    release=664
    start=release-phase
    end=start+210
    wrap=tangent(d,tuple(q),tuple(xy),float(reserve),0.)
    u,v=wrap['q_command_deg']
    close=approach(wrap,wrap)/SCALE
    a,b=saddle(d,final,force)['q_command_deg']
    close[:,0] = pieces((0,-120),(240,-120),(540,-reserve),
                        (release-12,-reserve),(release-12+max(68,reserve*2.3),0.))
    # Tilt the tool before closing, beginning in empty space with the
    # opposite face well away. End at zero with an unchanged position hold.
    close[:,1] = pieces((0,0),(325,0),(525,-90),(start,-90),(end,0))
    # Approximate outer corner advance by a 12° open q3 offset. Squeeze
    # around the endpoint of the swing and unload to the predicted seat.
    close[:,2] = pieces((0,-170),(360,50),(470,50),(release-18,u+13),
                        (release+12,u+prox),(release+34+delay,u+prox),(end+4,a))
    close[:,3] = pieces((0,170),(360,-38),(release-18,v+11),
                        (release+19,v-load),(release+46+delay,v-load),(end+4,b))
    return validate(close*SCALE)


def study(d,a,b,k,w,q,sol):
    out={}
    for lead in (0,22,41,62):
        for opening in (-4,10):
            for extra in (6,14):
                for stroke in (6,30):
                    key=f'swing_{lead}_{opening}_{extra}_{stroke}'
                    try:
                        out[key]=swing(d,q,sol['xy_mm'],phase=lead,load=extra,prox=opening,reserve=stroke)
                    except ValueError as exc:
                        out[key]=str(exc)
    return out
