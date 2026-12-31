"""Public release experiment. Change the CTS reference, never the operator command."""
import numpy as np


def engage(last,rpy,velocity):
    x,y,w=last
    lateral=velocity[:2]@[-np.sin(rpy[2]),np.cos(rpy[2])]
    return bool(not x and y*w>0. and np.sign(y)*rpy[0]<-.06 and y*lateral>0.)


def reference(last,age,mode):
    if mode not in ('lateral','yaw','both') or age<0:
        raise ValueError('invalid deceleration')
    u=max(0.,1.-age/24.)
    return last*np.array([u,u if mode=='yaw' else u*u,u if mode=='lateral' else u*u])
