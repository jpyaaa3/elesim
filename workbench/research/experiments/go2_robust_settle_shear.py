"""Offline candidate for center-of-body translation after all four landings."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_repair_finish import _reaction_torque
    from .go2_robust_control import LEG_ORDER, JOINT_ORDER
else:
    from go2_repair_finish import _reaction_torque
    from go2_robust_control import LEG_ORDER, JOINT_ORDER


def body_feet(q):
    hip, thigh, calf = q.T
    side = .0955*np.array([1.,-1.,1.,-1.])
    depth = .213*(np.cos(thigh)+np.cos(thigh+calf))
    reach = -.213*(np.sin(thigh)+np.sin(thigh+calf))
    return np.column_stack((reach + [.1934,.1934,-.1934,-.1934],
                            side*np.cos(hip)+depth*np.sin(hip)+[.0465,-.0465,.0465,-.0465],
                            side*np.sin(hip)-depth*np.cos(hip)))


def translation(current, prior):
    """Return a world-frame force on the ground and a joint-order proposal.

    Only use current and previous delivered samples. Forces cancel the moment
    about the measured trunk origin, not about an inferred payload center.
    """
    zero = np.zeros((4, 3)), np.zeros(12)
    if prior is None:
        return zero
    w = np.minimum(current[12:16], prior[12:16])-7.
    velocity = current[6:8]
    speed = np.linalg.norm(velocity)
    if w.min() <= 0 or speed <= .08 or velocity @ prior[6:8] <= 0:
        return zero
    # Allocate in proportion to available normal load. A zero-sum couple
    # cancels the pitch/roll due to the vertical trunk-to-floor lever arm.
    rotation = Rotation.from_euler('xyz', current[3:6])
    q = current[16:28][LEG_ORDER].reshape(4, 3)
    feet = rotation.apply(body_feet(q))
    arms = feet-np.average(feet, axis=0, weights=w)
    gram = (arms.T*w)@arms
    inertia = np.trace(gram)*np.eye(3)-gram
    if np.linalg.eigvalsh(inertia)[0] < 1.e-5:
        return zero
    request = np.r_[velocity, 0.] * min(80.*(speed-.08), 12.)/speed
    forces = w[:, None]*request/w.sum()
    moment = np.cross(feet, forces).sum(axis=0)
    forces -= w[:, None]*np.cross(np.linalg.solve(inertia, moment), arms)
    delta = _reaction_torque(q, rotation.inv().apply(forces)).ravel()[JOINT_ORDER]/90.
    scale = min(1., (.06*w/np.maximum(np.linalg.norm(forces,axis=1),1.e-10)).min(),
                .01/max(abs(delta).max(),1.e-10))
    return scale*forces, scale*delta


def proposal(feedback, phases, clocks, k):
    if k < 2 or k%2 or phases[k]!='settle' or phases[k-1]!='settle':
        return np.zeros((4,3)),np.zeros(12)
    for j in range(k-1,max(-1,k-4),-1):
        if phases[j]!='settle':
            break
        if clocks[j][1]<clocks[k][1] and clocks[j][3]<clocks[k][3]:
            return translation(feedback[k],feedback[j])
    return np.zeros((4,3)),np.zeros(12)


class SettleProbe:
    """Probe only after 120 ms of unresolved four-foot settlement."""
    def __init__(self):
        self.ticks = 0
        self.delta = np.zeros(12)
        self.log = []

    def step(self,k,phase,obs,phases,clocks,base):
        self.ticks = self.ticks+1 if phase=='settle' else 0
        if not self.ticks:
            self.delta.fill(0.)
        elif k%2==0:
            self.delta.fill(0.)
            if self.ticks>12:
                _,change = proposal(obs,phases,clocks,k)
                self.delta = change[LEG_ORDER]
        if not self.delta.any():
            return base
        self.log.append(np.r_[k,self.delta,base])
        return base+self.delta
