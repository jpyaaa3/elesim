"""Candidate landing torque basis computed from two delivered load samples."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_settle_shear import body_feet
    from .go2_repair_finish import _reaction_torque
    from .go2_robust_control import LEG_ORDER, JOINT_ORDER
else:
    from go2_robust_settle_shear import body_feet
    from go2_repair_finish import _reaction_torque
    from go2_robust_control import LEG_ORDER, JOINT_ORDER


def couple(k, phase, current, previous, stamp, prior_stamp, *, horizontal=False):
    """Request a restoring moment without net vertical force. Return None outside support."""
    if phase not in ('transfer','place_FL','place_FR','place_RL','place_RR'):
        return None
    if not 0 <= k-stamp <= 2 or stamp != prior_stamp+1:
        return None
    if (current.shape!=(52,) or previous.shape!=(52,) or
            not np.isfinite(current).all() or not np.isfinite(previous).all()):
        raise ValueError('invalid measured support')
    now,old = current[12:16], previous[12:16]
    floor = np.minimum(old,now+(k-stamp)*np.minimum(0.,now-old))
    weights = np.maximum(floor-5.,0.)
    if phase!='transfer':
        weights[('FL','FR','RL','RR').index(phase[-2:])] = 0.
    active = weights>0.
    if active.sum()<2:
        return None
    rpy = current[3:6]
    # Map world-vertical pushes into roll/pitch moments in yaw-aligned axes.
    # The weighted centroid makes the stance couple independent of translation.
    feet = current[40:].reshape(4,3)
    local = Rotation.from_euler('z',-rpy[2]).apply(feet-np.average(feet,axis=0,weights=weights))
    arms = np.column_stack((local[:,1],-local[:,0]))
    # Damped projection remains defined with only two supporting feet.
    demand = 20.*rpy[:2]+current[9:11]*[2.,3.5]
    if np.max(abs(demand)) < 1.e-8:
        return None
    if horizontal:
        return constrained(current,weights,demand)
    gram = (arms.T*weights)@arms
    force = weights*(arms@np.linalg.solve(gram+.001*np.eye(2),demand))
    ground = np.zeros((4,3))
    ground[:,2] = force
    body = Rotation.from_euler('xyz',rpy).inv().apply(ground)
    q = current[16:28][LEG_ORDER].reshape(4,3)
    delta = _reaction_torque(q,body).ravel()[JOINT_ORDER]/90.
    scale = min(1., np.min(.12*weights[active]/np.maximum(abs(force[active]),1.e-12)),
                .005/max(abs(delta).max(),1.e-12))
    return delta*scale,force*scale,(force@arms)*scale,demand


def constrained(obs, weights, demand):
    """Minimize tilt torque error with zero vertical resultant and zero yaw torque.

    All moments are about the trunk origin. A second projection is needed
    when the minimum-norm solution would accelerate the measured translation.
    """
    q = obs[16:28][LEG_ORDER].reshape(4,3)
    rotation = Rotation.from_euler('xyz',[*obs[3:5],0.])
    velocity = Rotation.from_euler('z',-obs[5]).apply(obs[6:9])
    r = rotation.apply(body_feet(q))
    moment = np.cross(np.repeat(r,3,axis=0), np.tile(np.eye(3),(4,1))).T
    metric = np.repeat(weights,3)
    vertical = np.tile([0.,0.,1.],4)
    work = np.tile([*velocity[:2],0.],4)

    def project(constraints):
        c = np.asarray(constraints)
        gram = (c*metric)@c.T
        right = (moment[:2]*metric).T
        # Singular geometry cannot justify a guessed additional force.
        projected = right-(metric[:,None]*c.T)@np.linalg.solve(gram,c@right)
        return projected@np.linalg.solve(moment[:2]@projected+.001*np.eye(2),demand)

    try:
        f = project([vertical,moment[2]])
        if work@f < -1.e-10:
            f = project([vertical,moment[2],work/np.linalg.norm(velocity[:2])])
    except np.linalg.LinAlgError:
        return None
    if (not np.isfinite(f).all() or abs(vertical@f)>1.e-8 or abs(moment[2]@f)>1.e-8
            or work@f < -1.e-8 or demand@(moment[:2]@f)<-1.e-9):
        return None
    force = f.reshape(4,3)
    delta = _reaction_torque(q,rotation.inv().apply(force)).ravel()[JOINT_ORDER]/90.
    active = weights>0
    cost = np.hypot(np.linalg.norm(force[active,:2],axis=1)/.06,force[active,2]/.12)
    scale = min(1.,np.min(weights[active]/np.maximum(cost,1.e-12)),
                .005/max(abs(delta).max(),1.e-12))
    return delta*scale,force*scale,(moment[:2]@f)*scale,demand


def request(k,phase,obs,previous,stamp,prior_stamp):
    """Public authority probe. Do not replace the three-foot landing basis."""
    if np.max(abs(obs[3:5]))<=.06:
        return None
    if phase.startswith('place_'):
        toe = ('FL','FR','RL','RR').index(phase[-2:])
        if (np.delete(obs[12:16],toe)>5.).all():
            return None
    result = couple(k,phase,obs,previous,stamp,prior_stamp,horizontal=True)
    if result is None:
        return None
    delta,force,moment,_ = result
    if np.max(abs(delta))<1.e-9:
        return None
    return delta[LEG_ORDER],force,moment
