"""A single bounded pressure correction on the first receiving toe after a veto."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_repair_finish import _reaction_torque
    from .go2_robust_control import LEG_ORDER
else:
    from go2_repair_finish import _reaction_torque
    from go2_robust_control import LEG_ORDER


def pulse(log,k,rpy,q,kp):
    """The approved lift, retry and contact criteria are wholly external."""
    delta=np.zeros(12)
    for row in log:
        start,_,_,_,step,mask,_,approved=map(int,row[:8])
        if start>k:
            break
        if step!=1 or approved or mask.bit_count()!=1:
            continue
        age=k-start
        if age>=6:
            break
        toe=mask.bit_length()-1
        if toe not in range(4):
            raise ValueError('bad support mask')
        # A declining reading can still be a large impact. Limit this added
        # preload even if the expected load has dropped all the way to zero.
        weight=(.33,.67,1.,1.,.67,.33)[age]
        force=np.zeros((4,3))
        force[toe,2]=-9.
        body=Rotation.from_euler('xyz',rpy).inv().apply(force)
        correction=_reaction_torque(np.asarray(q,dtype=float)[LEG_ORDER].reshape(4,3),body).ravel()/kp
        delta=weight*np.clip(correction,-.018,.018)
        break
    return delta
