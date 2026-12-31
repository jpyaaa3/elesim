"""Contact-first control experiments with a synchronized geometric approach.

Angles below are total degrees; the replay is at the manifest rate, and
commands use the same calibrated linear coordinate as the saved anchors.
"""
import numpy as np
from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_balance import edges, relax
from .wide_lift import candidates, postures

SCALE=np.array([.001,np.pi/180,np.pi/900,np.pi/900])


def pieces(*knots):
    t,p=zip(*knots,strict=True)
    if t[0]!=0 or min(np.diff(t))<=0:
        raise ValueError('Expected ordered position knots')
    return p[0]+np.diff(p)@np.stack([_ramp(TICKS,l,r) for l,r in zip(t,t[1:])])


def approach(q, final, *, gap=0, early=0, offset=0, reserve=0, rate=215, follow=0, hold_q=None):
    """Unfold at roll zero, turn and close at the specified pair of contacts.

    Engage the distal bend during roll only after clearing Home. Finish the
    proximal bend at the same time or a little later than the distal bend.
    """
    a,b=q
    c,e=final
    out=np.empty((len(TICKS),4))
    out[:,0]=pieces((0,-120),(280,-10),(515,-reserve),(701,-reserve),(782,0))
    start=715+early
    out[:,1]=pieces((0,0),(280,0),(501,-90),(start,-90),(start+rate,0))
    # Approach the contact from the open side on both axes.
    out[:,2]=pieces((0,-170),(280,0),(474,0),(710,np.clip(a+offset,c-67,c+67)),(802,c),
                    (start+rate,c if hold_q is None else hold_q[0]),(start+rate+550,(c if hold_q is None else hold_q[0])+follow))
    out[:,3]=pieces((0,170),(280,0),(485,-59),(710,b+gap),(802,e),
                    (start+rate,e if hold_q is None else hold_q[1]))
    return validate(out*SCALE)


def study(d,a,b,k,w,q,sol):
    """Vary the support angle and preload during the hold independently."""
    if d < 100:
        out={}
        for angle in (-73,-77,-79,-82,-85):
            for early in (-92,-40,5,55):
                out[f'grasp_{-angle}_{early}']=approach(q,(angle,-180),early=early)
                out[f'slide_{-angle}_{early}']=approach(q,(angle,-180),early=early,reserve=12,gap=9)
        return out
    src=candidates(d,b,k,w,q)['push_slide']
    base, start, end=postures(float(d),k)
    out={}
    for angle in (-16,-12,-10,-7,-4):
        # Continue the short proximal saddle by correcting the terminal
        # gripper reach with cylinder radius, independently of the approach.
        for delta in (-4,0,2,5):
            distal=-149.6+.32*(d-175)+delta
            terminal=(angle,distal)
            key=f'{-angle}_{delta}'
            out['bend_'+key]=relax(src,terminal)
            try:
                out['level_'+key]=approach(q,(start[0],start[1]-7.5),hold_q=terminal,reserve=10)
            except ValueError as exc:
                out['level_'+key]=str(exc)
    return out
