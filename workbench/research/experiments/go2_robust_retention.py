"""Estimate the lost vertical preload when a diagonal partner starts swinging."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_repair_finish import _reaction_torque
    from .go2_robust_control import LEG_ORDER
else:
    from go2_repair_finish import _reaction_torque
    from go2_robust_control import LEG_ORDER


def vertical(q,rpy,preload,kp):
    """Equivalent foot-on-ground load from static PD deflection, not an F/T reading."""
    rot=Rotation.from_euler('xyz',rpy)
    joints=np.asarray(q)[LEG_ORDER].reshape(4,3)
    jt=np.stack([_reaction_torque(joints,np.tile(u,(4,1))) for u in np.eye(3)],axis=-1)
    if np.linalg.svd(jt,compute_uv=False).min()<.01:
        return np.zeros(4)
    force=np.linalg.solve(jt,(kp*preload)[...,None])[...,0]
    return np.maximum(-rot.apply(force)[:,2],0.)


def margin(q,rpy,preload,kp,decision):
    k,stamp,prior,leg,step,mask,fresh,approved=map(int,decision[:8])
    if step!=1 or not approved or not fresh or mask!=1<<(3-leg):
        return None
    toe=3-leg
    before,now=decision[8:10]
    if not 0<=k-stamp<=2 or prior>=stamp or min(before,now)<=5.:
        raise ValueError('invalid bearing samples')
    # Ease(1/2)=0.5 on the first nonzero command, then the full reduction.
    load=vertical(q,rpy,preload,kp)[toe]
    retention=min(1.,now/before)
    future=now*retention**((k+1-stamp)/(stamp-prior))
    return float(load),float(future),float(future-.275*load-5.)
