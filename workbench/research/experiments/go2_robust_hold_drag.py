"""Research-only horizontal velocity feedback after the fourth loaded contact."""
import numpy as np

if __package__:
    from .go2_robust_control import LEG_ORDER, JOINT_ORDER
    from .go2_repair_finish import _reaction_torque
else:
    from go2_robust_control import LEG_ORDER, JOINT_ORDER
    from go2_repair_finish import _reaction_torque


def forces(loads, arms, velocity):
    """Foot-on-ground force with zero net moment at the nominal Stand base."""
    if not (np.isfinite(loads).all() and np.isfinite(arms).all() and np.isfinite(velocity).all()):
        raise ValueError('nonfinite contact observation')
    speed=np.linalg.norm(velocity)
    if min(loads)<=12. or speed<=.012:
        return np.zeros((4,3))
    force=np.r_[120.*(1.-.012/speed)*velocity,0.]
    weights=loads-5.
    share=weights/weights.sum()
    center=share@arms
    r=arms-center
    gram=(r.T*share)@r
    inertia=np.trace(gram)*np.eye(3)-gram
    if np.linalg.eigvalsh(inertia)[0]<1.e-4:
        return np.zeros((4,3))
    couple=np.linalg.solve(inertia,-np.cross(center,force))
    f=share[:,None]*(force+np.cross(couple,r))
    ratio=.08*weights/np.maximum(1.e-12,np.linalg.norm(f,axis=1))
    return min(1.,ratio.min())*f


def basis(sample, reference, age):
    """Use delivered velocity and relative feet only, never true base position."""
    if age<0 or age>=30:
        return np.zeros(12)
    pose=sample.rot[0]
    feet=sample.feet[0]
    origin=feet.mean(axis=0)-pose.inv().apply(reference.mean(axis=0))
    f=forces(sample.loads[0].astype(float),feet-origin,sample.world_velocity[0,:2].astype(float))
    q=sample.q[0,LEG_ORDER].reshape(4,3)
    raw=_reaction_torque(q,pose.apply(f)).ravel()[JOINT_ORDER]/90.
    return raw*min(1.,(30-age)/10.,.006/max(1.e-12,abs(raw).max()))
