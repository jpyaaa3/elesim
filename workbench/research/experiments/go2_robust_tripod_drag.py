"""Public test of lateral drag with and without vertical counterforces."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_swing_brake import SwingBrake, JOINT_ORDER, _reaction_torque
    from .go2_robust_rear_damping import _arms_and_jacobian
else:
    from go2_robust_swing_brake import SwingBrake, JOINT_ORDER, _reaction_torque
    from go2_robust_rear_damping import _arms_and_jacobian


def pair(q,rpy,side,floor,speed,position):
    """Scale both controls by the same worst-case force and joint limits."""
    front,rear,third=(1,2,0) if side>0 else (0,3,1)
    support=[front,rear,third]
    if speed<=.05 or min(floor[support])<=5.:
        return None
    pose=Rotation.from_euler('xyz',[rpy[0],rpy[1],0.])
    arms=pose.apply(_arms_and_jacobian(q)[0])[support]
    x,y,z=arms.T
    if not x[0]>0>x[1]:
        return None
    matrix=np.stack((np.ones(3),y,-x))
    if np.linalg.cond(matrix)>40.:
        return None
    fy=side*min(20.*(speed-.05),5.)*np.array([-x[1],x[0],0.])/(x[0]-x[1])
    # At negative foot height the horizontal force creates -z*Fy about X.
    fz=np.linalg.solve(matrix,[0.,z@fy,0.])
    f=np.zeros((4,3))
    f[support,1]=fy
    f[support,2]=fz
    scale=min(1.,np.min(.06*(floor[support]-5.)/np.maximum(1.e-12,np.linalg.norm(f[support],axis=1))))
    def offset(force):
        tau=_reaction_torque(q.T,pose.inv().apply(force))
        return tau.ravel()[JOINT_ORDER]/(90. if position else 20.)
    balanced=offset(f)
    f[:,2]=0.
    plain=offset(f)
    # Up to .005 rad permits immediate loss of permission or a sign change.
    scale=min(scale,.005/max(abs(plain).max(),abs(balanced).max(),1.e-12))
    return plain*scale,balanced*scale


class TripodDrag(SwingBrake):
    def _support(self,k,sample,command,phase,position):
        # Preserve the original first-swing timeline and fresh diagonal checks.
        if super()._support(k,sample,command,phase,position) is None:
            return None
        stamp=self.actor.clocks[k][1]
        loads=sample.loads[0].astype(float)
        old=self.feedback[-1][12:16]
        floor=np.minimum(old,loads+(k-stamp)*np.minimum(0.,loads-old))
        yaw=sample.rpy[0,2]
        speed=self.side*(sample.world_velocity[0,:2]@[-np.sin(yaw),np.cos(yaw)])
        offsets=pair(sample.q[0].astype(float).reshape(3,4),sample.rpy[0],self.side,
                     floor,speed,position)
        if offsets is None:
            return None
        if self.sign not in (0,1):
            raise ValueError('unknown tripod mode')
        return offsets[self.sign]
