"""Temporarily unload near the friction transition in a shallow saddle."""
import numpy as np

from .wide_coast import arc, drift


def seated(d,q,xy,*,width=5.,extra=15.,relief=1.5,when=858,cap=0.):
    # A near-tangent switch at the end of a finite face can make the
    # root solver stall with the nominal yaw-free lateral aim. Retry on
    # neighbouring *commanded targets*. The true position is unchanged.
    for offset in (0.,.05,-.05,.20,-.20,.5,-.5):
        try:
            path=arc(d,q,xy,width=width+offset,extra=extra,cap=cap)
        except ValueError as exc:
            if 'No converged upright closure' not in str(exc):
                raise
        else:
            return drift(path,relief,when=when),offset
    raise ValueError('No neighbouring upright contact solution')


def slide_distance(beta,rate,mu=.5):
    """Ideal lower support, unloaded upper jaw, constant roll. SI, degrees."""
    if not (0. <= beta < 90. and rate>0. and mu>=0.):
        raise ValueError('Expected positive roll rate and downhill tilt')
    delta=max(0., np.deg2rad(beta)-np.arctan(mu))
    return 2.*9.81*np.hypot(1.,mu)*(np.sin(delta)-delta*np.cos(delta))/np.deg2rad(rate)**2
