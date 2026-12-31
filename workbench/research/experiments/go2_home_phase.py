"""Research-only W/S retiming of the horizontal rotation in Stand targets.

No independent yaw torque, contact scheduling, new motor write or retiming
of the gait clock. Keep the RFixed landing wrapper inside the projection.
"""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_compound_regression import JOINT
    from .go2_repair_home import RepairRegression
    from .go2_repair_home_landing import footprint_angle
else:
    from go2_compound_regression import JOINT
    from go2_repair_home import RepairRegression
    from go2_repair_home_landing import footprint_angle


SIDE = np.array([1.,-1.,1.,-1.])
FRONT = np.array([1.,1.,-1.,-1.])
UPPER = .213
LOWER = np.hypot(.213,.002)
TOE = np.arctan2(.002,.213)
DT = .01
# A full retreat to zero on any contact loss must fit in one physical tick.
STEP = .005
WINDOW = {'W':(20,84),'S':(45,75)}
LOG_WIDTH = 32


def wrap(angle):
    return np.arctan2(np.sin(angle),np.cos(angle))


def feet_of(q):
    """Measured foot centers, with 2 mm offset from the distal link origin."""
    hip,thigh,calf = np.asarray(q).reshape(3,4)
    beta = thigh+calf+TOE
    depth = UPPER*np.cos(thigh)+LOWER*np.cos(beta)
    x = .1934*FRONT-UPPER*np.sin(thigh)-LOWER*np.sin(beta)
    y = .0465*SIDE+.0955*SIDE*np.cos(hip)+depth*np.sin(hip)
    z = .0955*SIDE*np.sin(hip)-depth*np.cos(hip)
    return np.stack((x,y,z),axis=1)


def joints_of(feet):
    """Invert the same measured points. Never project an unreachable point."""
    x,y,z = feet.T
    x = x-.1934*FRONT
    y = y-.0465*SIDE
    square = y*y+z*z-.0955**2
    cosine = (x*x+square-UPPER**2-LOWER**2)/(2.*UPPER*LOWER)
    if (square<=0.).any() or (abs(cosine)>=1.).any():
        return None
    depth = np.sqrt(square)
    hip = np.arctan2(y,-z)-np.arctan2(.0955*SIDE,depth)
    flex = -np.arccos(cosine)
    thigh = np.arctan2(-x,depth)-np.arctan2(LOWER*np.sin(flex),UPPER+LOWER*np.cos(flex))
    return np.r_[hip,thigh,flex-TOE]


def turn(feet,rot,theta):
    """Rotate about the world vertical through the target centroid."""
    world = feet@rot.T
    xy = world[:,:2]
    center = xy.mean(0)
    c,s = np.cos(theta),np.sin(theta)
    xy[:] = center+(xy-center)@np.array([[c,s],[-s,c]])
    return joints_of(world@rot)


def phase_time(slope, yaw, rate, tick, window):
    """Fit a causal time lead to the next short support interval.

    On planted supports a positive foot rotation opposes positive body yaw.
    Project onto the existing angular velocity, with no authority on a flat
    segment. A negative shift interpolates, a positive one extrapolates.
    """
    start,end = window
    fraction = min(1.,max(0.,min(tick-start,end-tick)/5.))
    taper = fraction**2*(3.-2.*fraction)
    offset = slope*(yaw+.035*rate)/(slope*slope+.20**2)
    return taper*np.clip(offset,-DT,DT)


def feasible_turn(goal,previous,rot,q,dq,ref,bounds,theta):
    """Reduce one common angle. Jointwise clipping would distort the footprint."""
    zero = np.zeros(12)
    lo,hi = bounds
    kp,kd = ref['kp'],ref['kd']
    low = np.maximum(lo,q+(np.clip(23.5*(-1.-dq/30.),-23.5,0.)+kd*dq)/kp)
    high = np.minimum(hi,q+(np.clip(23.5*(1.-dq/30.),0.,23.5)+kd*dq)/kp)
    if np.any(goal<=low) or np.any(goal>=high):
        return zero,0.
    lower = np.maximum.reduce([low-goal,previous-STEP,np.full(12,-STEP)])
    upper = np.minimum.reduce([high-goal,previous+STEP,np.full(12,STEP)])
    feet = feet_of(goal)
    for _ in range(4):
        if abs(theta)<1.e-9:
            break
        candidate = turn(feet,rot,theta)
        if candidate is None:
            theta *= .5
            continue
        delta = candidate-goal
        if (delta>=lower).all() and (delta<=upper).all():
            return delta,theta
        room = np.where(delta>0.,upper,-lower)
        theta *= .98*min(1.,np.min(room/np.maximum(abs(delta),1.e-14)))
    return zero,0.


class PhaseTrajectory:
    """Read one already selected Stand trajectory, then return a bounded target."""
    def __init__(self,base,key,ref,bounds):
        self.base = base
        self.start = base.start
        self.window = WINDOW[key]
        if round(100*self.start)!=self.window[0]:
            raise ValueError('Unexpected RFixed position handoff')
        self.ref = ref
        self.bounds = np.asarray(bounds)[:,JOINT]
        self.previous = None
        self.delta = np.zeros(12)
        self.records = []

    def goals(self,*args):
        goal,active,hold = self.base.goals(*args)
        age,q,dq,_,_,load,body,heading = args[:8]
        tick = round(float(age[0])*100)
        if tick>self.window[1]:
            return goal,active,hold
        rot = Rotation.from_quat(body[0,[4,5,6,3]]).as_matrix()
        error = wrap(np.arctan2(rot[1,0],rot[0,0])-heading[0])
        current = feet_of(goal[0])
        slope = rate = requested = actual = 0.
        update = np.zeros(12)
        supports = int((load[0]>5.).sum())
        if self.previous is not None:
            old_tick,old_error,old_feet = self.previous
            if tick!=old_tick+1:
                raise ValueError('Interrupted position history')
            # Use the same measured rotation on both samples so the measured
            # body turn cannot itself create a spurious target velocity.
            slope = footprint_angle((old_feet@rot.T)[:,:2],(current@rot.T)[:,:2])/DT
            rate = wrap(error-old_error)/DT
            if active[0] and not hold[0] and supports>=2 and (load[0]<=1.).any():
                requested = phase_time(slope,error,rate,tick,self.window)
                update,actual = feasible_turn(goal[0],self.delta,rot,q[0],dq[0],
                                              self.ref,self.bounds,requested*slope)
        self.previous = tick,error,current
        self.delta = update
        self.records.append(np.r_[tick,error,rate,slope,requested,actual,supports,hold[0],
                                  goal[0],update])
        return (goal+update if update.any() else goal),active,hold


class PhaseRegression(RepairRegression):
    def __init__(self,case,gait):
        if (case.get('r_phase') is not True or case['key'] not in WINDOW or
                case['path']!='RFixed' or not case.get('repair_home') or
                any(case.get(k) for k in ('r_precision','r_landing','r_last_contact',
                                          'r_shear','r_research_arm','r_research_samples'))):
            raise ValueError('Expected the sole phase intervention on RFixed W or S')
        super().__init__(case,gait)
        self.phase_trajectory = None

    def step(self,k,s):
        result = super().step(k,s)
        if k-self.case['n']==WINDOW[self.key][0]:
            # The original controller already issued its first position
            # command. Preserve the selected row and W rear receipt object.
            p = self.gait.policy
            self.phase_trajectory = PhaseTrajectory(p.stand,self.key,self.gait.ref,p.bounds)
            p.stand = self.phase_trajectory
        return result

    def export(self):
        records = self.phase_trajectory.records if self.phase_trajectory else []
        return {**super().export(),'r_phase_log':np.asarray(records).reshape(-1,LOG_WIDTH)}
