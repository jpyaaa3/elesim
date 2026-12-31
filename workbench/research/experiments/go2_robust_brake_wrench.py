"""Alternative basis for the existing binary deceleration action, offline only."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_settle_shear import body_feet, LEG_ORDER, JOINT_ORDER, _reaction_torque
    from .go2_robust_context import ContextPolicy, SCALE
else:
    from go2_robust_settle_shear import body_feet, LEG_ORDER, JOINT_ORDER, _reaction_torque
    from go2_robust_context import ContextPolicy, SCALE


def support(loads, prior, age, interval):
    if not (0<=age<=2 and 1<=interval<=3):
        return np.zeros(4)
    # The same request will be held for two 10 ms steps.
    estimate=loads+(age+1)*np.minimum((loads-prior)/interval,0.)
    return np.maximum(np.minimum(prior,estimate)-7.,0.)


def distribute(arms,w,demand):
    """Retain requested force and reduce its moment about the body origin."""
    if np.count_nonzero(w)<2:
        return np.zeros((4,3))
    share=w/w.sum()
    center=share@arms
    trusted=w*w/(w@w)
    r=arms-trusted@arms
    # Only change normal force. A horizontal couple can apply a large
    # tangential load to a foot just about to lift off.
    lever=np.column_stack((r[:,1],-r[:,0]))
    moment=-np.cross(center,demand)[:2]
    coeff=np.linalg.solve((lever.T*trusted)@lever+.05**2*np.eye(2),moment)
    force=share[:,None]*demand
    force[:,2]+=trusted*(lever@coeff)
    limit=.03*w[w>0]/np.maximum(np.linalg.norm(force[w>0],axis=1),1.e-12)
    return force*min(1.,limit.min())


def request(q,rpy,velocity,w):
    rotation=Rotation.from_euler('xyz',rpy)
    arms=rotation.apply(body_feet(q))
    yaw=Rotation.from_euler('z',rpy[2])
    demand=yaw.apply(np.r_[np.clip(4.*yaw.inv().apply(velocity)[:2],-2.,2.),0.])*SCALE[3]
    f=distribute(arms,w,demand)
    delta=_reaction_torque(q,rotation.inv().apply(f)).ravel()[JOINT_ORDER]/20.
    scale=min(1.,.009/max(abs(delta).max(),1.e-12))
    return delta*scale,f*scale,arms,demand


class WrenchPolicy(ContextPolicy):
    def reset(self):
        super().reset()
        self.prior_load=None

    def step(self,k,s,u,phase,reference):
        update=super().step(k,s,u,phase,reference)
        stamp=self.clocks[-1][1]
        loads=s.loads[0].astype(float)
        prior=self.prior_load
        if prior is None or stamp!=prior[0]:
            self.prior_load=stamp,loads
        if phase!='decel' or update is None or not update.any():
            return update
        if prior is None:
            return np.zeros_like(update)
        w=support(loads,prior[1],k-stamp,stamp-prior[0])
        q=s.q[0,LEG_ORDER].astype(float).reshape(4,3)
        return request(q,s.rpy[0],s.world_velocity[0],w)[0]
