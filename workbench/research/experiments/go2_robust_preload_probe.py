"""One-tick simulation-only test of the second swing's diagonal preload."""
import numpy as np


def command(finish,landing,sign):
    if sign not in (-1,1):
        raise ValueError('expected a signed preload probe')
    # LandingLoads has already checked the first moving tick. A rejected
    # transition clears finish.leg, so the pulse cannot authorize liftoff.
    if (finish.fault or finish.leg is None or finish.step!=1 or len(finish.done)!=1
            or finish.done[0]!=3-finish.leg):
        return landing
    toe=finish.done[0]
    # At step one the swing easing is 0.5 and the reduction is 55% of that.
    restore=.275*np.asarray(finish.preload[toe],float)
    gain=min(1.,.009/max(1.e-12,abs(restore).max()))
    target=landing.copy().reshape(4,3)
    target[toe]+=sign*gain*restore
    return target.ravel()
