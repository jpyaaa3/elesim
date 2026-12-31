"""Single interventions for the recorded RFixed precision-stop failures.

Forward motion carries the existing 100 Hz contact anchors across the change
of actuator mode. Reverse motion redistributes horizontal demand between
bearing legs at the measured state, including the second 10 ms of a CTS hold.
The original actuator write, safety monitor and Stand transaction are retained.
"""
import numpy as np

if __package__:
    from .go2_repair_home import RepairRegression
    from .go2_repair_home_landing import leg_jacobians
    from .go2_compound_regression import JOINT,LEG
else:
    from go2_repair_home import RepairRegression
    from go2_repair_home_landing import leg_jacobians
    from go2_compound_regression import JOINT,LEG


class FootContacts:
    def __init__(self):
        self.loaded = np.zeros(4,bool)
        self.origin = np.zeros((4,2))
        self.previous = np.zeros((4,2))

    def observe(self,s):
        feet = s.feet[0,:,:2]
        loaded = s.loads[0]>1.
        renew = ~(loaded & self.loaded)
        self.origin[renew] = feet[renew]
        self.previous[renew] = feet[renew]
        self.loaded = loaded
        self.travel = feet-self.origin
        self.predicted = self.travel+2.*(feet-self.previous)
        self.previous[:] = feet

    def forward_handoff(self,stand):
        """Carry only existing horizontal anchors. Never alter observed poses."""
        trajectory = getattr(stand,'trajectory',stand)
        mask = self.loaded & trajectory.contact[0]
        trajectory.anchor[0,mask,:2] = self.origin[mask]


def internal_forces(feet,weight,desired):
    """Eliminate translation and yaw using the measured pressure centroid."""
    # Contact loads arrive as float32. Rounding the pressure shares before
    # removing translation leaves a net force and a world-origin yaw moment.
    feet = np.asarray(feet,dtype=np.float64)
    weight = np.asarray(weight,dtype=np.float64)
    desired = np.asarray(desired,dtype=np.float64)
    if (weight>0.).sum()<2:
        return np.zeros((4,2))
    share = weight/weight.sum()
    arms = feet-share@feet
    tangent = arms[:,::-1]*[-1.,1.]
    inertia = share@np.square(arms).sum(1)
    if inertia<1.e-6:
        return np.zeros((4,2))
    applied = desired*(weight>0.)[:,None]
    residual = applied-share[:,None]*applied.sum(0)
    spin = (residual*tangent).sum()/inertia
    return residual-share[:,None]*spin*tangent


def redistribute(s,policy,goal,predicted):
    """Return joint and world-foot increments with a common feasible scale.

    Inverse J^T is a conservative equivalent-effort check, not a sensor for
    contact shear. Do not borrow capacity from a leg at a motor limit, from
    an unloaded toe, or from an already over-budget equivalent effort.
    """
    none = np.zeros(12),np.zeros((4,2))
    load = s.loads[0]
    risk = np.maximum(0.,1.-.006/np.maximum(np.linalg.norm(predicted,axis=1),1.e-8))
    if not np.any((load>5.) & (risk>0.)):
        return none
    q,dq = s.q[0],s.dq[0]
    lo,hi = np.asarray(policy.bounds)[:,JOINT]
    torque = policy.kp*(goal-q)-policy.kd*dq
    lower = np.clip(23.5*(-1.-dq/30.),-23.5,0.)
    upper = np.clip(23.5*(1.-dq/30.),0.,23.5)
    available = ((torque>lower)&(torque<upper)&(goal>lo)&(goal<hi)).reshape(3,4).all(0)
    jac = leg_jacobians(q)
    available &= np.abs(np.linalg.det(jac))>1.e-5
    if (available&(load>5.)).sum()<2:
        return none
    # World-axis differential Jacobian at measured q, before the motor write.
    rot = s.rot.inv().as_matrix()[0]
    jt = (rot@jac).transpose(0,2,1)
    equivalent = np.zeros((4,3))
    current = torque.reshape(3,4).T
    equivalent[available] = np.linalg.solve(jt[available],current[available,:,None])[...,0]
    cap = load*np.asarray(policy.stop.shear_caps)
    available &= np.linalg.norm(equivalent[:,:2],axis=1)<cap
    weight = np.maximum(load-5.,0.)*available
    # Use the existing stop spring. Apply only the excess that would consume
    # the shared 6 mm travel reserve during the next two physics intervals.
    desired = -float(policy.stop.settings[0,0])*predicted*risk[:,None]
    force = internal_forces(s.feet[0,:,:2],weight,desired)
    changed = np.linalg.norm(force,axis=1)>1.e-9
    if not changed.any() or (force*predicted*risk[:,None]).sum()>=0.:
        return none
    # Find the positive intersection of each ray with the actuator-equivalent
    # tangential disk. A common scale retains zero net force and yaw moment.
    force_norm = np.linalg.norm(force[changed],axis=1)
    old = equivalent[changed,:2]
    projection = (old*force[changed]).sum(1)/force_norm
    spare = np.maximum(0.,cap[changed]**2-np.square(old).sum(1))
    radius = np.sqrt(projection**2+spare)-projection
    scale = min(1.,float((np.minimum(.20*weight[changed],radius)/force_norm).min()))
    tau = (jt[:,:,:2]@force[:,:,None])[:,:,0].T.ravel()
    limits = np.where(tau>0.,np.minimum(upper-torque,policy.kp*(hi-goal)),
                      np.minimum(torque-lower,policy.kp*(goal-lo)))
    active = abs(tau)>1.e-10
    if not active.any():
        return none
    room = np.minimum(limits,.04*policy.kp)
    scale = min(scale,float((room[active]/abs(tau[active])).min()))
    if scale<=0.:
        return none
    return tau*scale/policy.kp,force*scale


class PrecisionRegression(RepairRegression):
    """Research-only branch for a pair of W/S cases registered by the caller."""
    def __init__(self,case,gait):
        if (case.get('r_precision') is not True or case['key'] not in ('W','S') or
                not case.get('repair_home') or case.get('r_research_arm') or
                any(case.get(k) for k in ('r_shear','r_landing','r_last_contact'))):
            raise ValueError('Expected the unmodified W/S RFixed control path')
        super().__init__(case,gait)
        self.contacts = FootContacts()
        self.precision = []
        self.nominal = None

    def step(self,k,s):
        age = k-self.case['n']
        if age<0:
            return super().step(k,s)
        p = self.gait.policy
        handoff = round(100*float(p.finish['start']))
        if age>handoff:
            return super().step(k,s)
        self.contacts.observe(s)
        row = np.r_[age,0.,self.contacts.travel.ravel(),np.zeros(8+12)]
        self.precision.append(row)
        if self.key=='W':
            super().step(k,s)
            if age==handoff:
                self.contacts.forward_handoff(p.stand)
                row[1] = 1.
            return
        if self.nominal is not None:
            # A 50 Hz target lives for two physics ticks. Recompute the
            # interval's correction from that target, never compound it.
            p.goal = self.nominal
            self.nominal = None
        if age==handoff:
            return super().step(k,s)

        def change(goal):
            delta,forces = redistribute(s,p,goal[0],self.contacts.predicted)
            if not delta.any():
                return None
            self.nominal = goal.copy()
            row[1] = 2.
            row[10:18] = forces.ravel()
            row[18:] = delta
            return delta

        if k%2:
            delta = change(p.goal)
            if delta is not None:
                p.goal = p.goal+delta
            return super().step(k,s)

        from elesim_sim.robot.go2.home_gait.straight_tracking import REF
        original = p.track
        def tracking(*args):
            action = original(*args)
            delta = change((REF+.25*action)[:,JOINT])
            return action if delta is None else action+4.*delta[LEG]
        p.track = tracking
        try:
            return super().step(k,s)
        finally:
            p.track = original

    def export(self):
        return {**super().export(),'r_precision_log':np.asarray(self.precision).reshape(-1,30)}
