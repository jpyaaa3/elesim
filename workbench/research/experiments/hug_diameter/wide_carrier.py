"""Retarget a learned lifting phase, guarding the approach from early strokes.

The D150 policy completes distal closure well into the lifting phase.
Time the transfer of load from the moving jaw to the proximal seat by the
roll angle. Vary arrival of the jaws and initial support node separately.
"""
import numpy as np
from .wide_lift_seat import saddle
from .wide_sweep import pieces, SCALE
from .blend import TICKS,validate
from .extension_transfer import _ramp


def carry(d, q, xy, b, *, reserve=10, ease=0, extra=0., timing=0, pivot=0., pressure=0.):
    # D150 roll command. Turn the empty arm first, joining its return at -90.
    path = b.copy()/SCALE
    path[:,0]=pieces((0,-120),(240,-120),(540,-reserve),(706,-reserve),(790,0))
    roll = path[:,1]
    i = int(600 + np.argmin(roll[600:748]))
    roll[:i+1] = pieces((0,0),(325,0),(525,roll[i]),(i,roll[i]))[:i+1]
    u,v=q
    # Near the base, a bend at the nominal solver contact is too deep if
    # some extension is still available. Move the proximal target along
    # the constant lateral-coordinate locus before touching the barrel.
    x,y=xy
    a=35+d/2
    z = np.rad2deg(10*np.arctan(50*(-x-a)/(a*a-x*x-(y+reserve-119.5)**2)))
    u1 = u + ease*(z-u) + pivot
    v1 = v - (u1-u)*.35
    stop=-5
    end3,end4=saddle(d,stop,.3)['q_command_deg']
    # In a successful D200 trajectory, the closing phase ends with q3 about
    # -25° and q4 at the final seat angle; q3 opens during the last 60°.
    t = 700+timing
    finish = 810+timing
    grip3 = np.clip(-.5*(d-200)*.08 - 25 + .2*(u1+40),-36,-16)
    path[:,2]=pieces((0,-170),(360,50),(468,50),(t,u1),
                     (finish,grip3),(1018,stop))
    path[:,3]=pieces((0,170),(360,-38),(t,v1-extra),
                     (finish,end4-pressure),(1018,end4))
    return validate(path*SCALE)


def study(d,a,b,k,w,q,sol):
    out={}
    for reserve in (0,22):
        for extra in (-3,3):
            for timing in (-25,10,40):
                for pivot in (-7,5):
                    for pressure in (0,6):
                        label=f'carry_{reserve}_{extra}_{timing}_{pivot}_{pressure}'
                        try:
                            out[label]=carry(d,q,sol['xy_mm'],b,reserve=reserve,ease=.75,
                                             extra=extra,timing=timing,pivot=pivot,pressure=pressure)
                        except ValueError as exc:
                            out[label]=str(exc)
    return out
