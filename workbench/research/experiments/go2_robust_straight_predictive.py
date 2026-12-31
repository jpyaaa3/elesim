"""Instantaneous contact and body allocation at a Home brake motor write.

One 12-column damped inverse per delivered 20 ms observation. There is no
rollout, solver object, iteration, phase lookup or trajectory search. A single
set of joint offsets simultaneously serves the current footprint and wrench.
"""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_straight import _Writer, JOINT, LEG, RepairRegression, leg_jacobians
    from .go2_robust_straight_tangent import pad_measurement
else:
    from go2_robust_straight import _Writer, JOINT, LEG, RepairRegression, leg_jacobians
    from go2_robust_straight_tangent import pad_measurement


STEP = .00995
SHEAR_RESERVE = .70
WRENCH = np.array([5., 5., 8., .9])
NOMINAL_MASS = 19.8
AXIS_FIELDS = ('native', 'kp', 'kd', 'nominal_Nm', 'margin_Nm', 'margin_rad',
               'requested_rad', 'held_rad', 'applied_rad', 'applied_Nm', 'output')


def limit_length(vector, maximum):
    return vector * np.minimum(1., np.asarray(maximum)/np.maximum(
        1.e-12, np.linalg.norm(vector,axis=-1)))[...,None]


def pressure_map(jac):
    """Damped mapping from motor torque to the force pushing a foot."""
    return np.linalg.solve(jac@jac.transpose(0,2,1)+.001*np.eye(3), jac)


def rising_support(load, feet, vz):
    """Forefoot compression while the incoming hind foot is still aloft.

    Use only observed normal loads and body motion. An unloaded rear by
    itself is not a reason to take pressure off the front. Stop unloading
    as soon as the total measured support falls below nominal weight.
    """
    load = np.maximum(load, 0.)
    total = float(load.sum())
    rise = vz + .02*(total/NOMINAL_MASS - 9.81)
    clearance = feet[2:, 2].max() - feet[:, 2].min()
    if (total <= 9.81*NOMINAL_MASS or load[:2].sum() < .65*total
            or clearance <= .055 or rise <= .02):
        return rise, np.zeros(4)
    share = np.maximum(load-5., 0.)
    # A 100 ms decay on the excess speed, without demanding a pull on
    # the floor. The 100 Hz writer independently checks actual authority.
    amount = min(18., NOMINAL_MASS*(rise-.02)/.10)
    return rise, share*(amount/share.sum())


def limit_pressure(request, room):
    """Preserve the direction of a leg's vertical J^T torque when limited."""
    ratio = np.divide(room, np.abs(request), out=np.ones_like(request), where=request != 0.)
    scale = np.clip(ratio.reshape(3,4).min(axis=0), 0., 1.)
    return request*np.tile(scale, 3)


def outgoing_shear(load, ground, along):
    """Identify propulsive rear shear while a single diagonal still supports.

    The floor's contact vector is deliberately absent. Only an observed
    support and a compressive nominal motor demand count as available grip.
    In particular, a swing motor pulling upwards is not a loaded brake.
    """
    pair = np.flatnonzero(load > 1.)
    if len(pair) != 2 or pair.sum() != 3 or np.any(load[pair] <= 5.):
        return None
    rear = pair[1]
    if np.any(ground[pair, 2] <= 5.) or ground[rear, :2] @ along <= 0.:
        return None
    pressure = min(load[rear], ground[rear, 2])
    excess = np.abs(ground[rear, :2]).sum() - SHEAR_RESERVE * pressure
    return (rear, excess, ground[rear, 2] < load[rear]) if excess > 0. else None


def shear_release(foot, ground, lever, push, kp, margin):
    """Reduce one active friction face with zero estimated added yaw.

    The control variables are fractions of *available* motor headroom.
    Project the gradient off the total yaw row before scaling the whole
    pair. An unavailable calf thus removes one column, not the entire leg.
    """
    rear, excess, compressing = foot
    face = np.r_[np.sign(ground[rear, :2]), -SHEAR_RESERVE if compressing else 0.]
    effect = -push * (kp * margin)[LEG].reshape(4, 1, 3)
    effect[~np.isin(np.arange(4), [3-rear, rear])] = 0.
    yaw = (lever[:, 0, None]*effect[:, 1] - lever[:, 1, None]*effect[:, 0]).ravel()
    slope = np.zeros((4, 3))
    slope[rear] = face @ effect[rear]
    slope = slope.ravel()
    direction = slope - yaw * ((slope @ yaw) / max(yaw @ yaw, 1.e-18))
    if direction @ slope <= 1.e-12:
        return np.zeros(12)
    fraction = -direction * min(1./abs(direction).max(), excess/(direction @ slope))
    return margin * np.clip(fraction[JOINT], -1., 1.)


def preload_demand(load, feet, velocity, ground, axis, initial_speed, speed):
    """Virtual damper between the fast incoming pair and the loaded pair.

    Only move braking forward when the current support's estimated reaction
    falls short of the release deceleration. The incoming pair must be
    airborne, clear of the floor and moving faster than the body.
    """
    planted = load > 1.
    pair = np.flatnonzero(planted)
    if (initial_speed <= 0. or speed <= 0. or len(pair) != 2 or pair.sum() != 3
            or load[planted].min() <= 5. or ground[planted, 2].min() <= 5.
            or feet[~planted, 2].min()-feet[planted, 2].max() <= .010):
        return 0.
    relative = (velocity[~planted, :2] @ axis).min() - speed
    shortfall = NOMINAL_MASS*initial_speed/.96 + ground[planted, :2].sum(axis=0) @ axis
    return max(0., min(2., 1.25*relative, shortfall))


def preload_pair(demand, planted, axis, lever, jac, push, kp, margin):
    """Spread the same damping demand across stance and incoming swing.

    Ground forces are estimated only on the stance pair. On the airborne
    pair take just the thigh component of horizontal J^T damping. Both sides
    leave the calf untouched, preserving the leg extension at the command.
    """
    request = np.zeros(12)
    if not demand:
        return request
    room = margin[LEG].reshape(4, 3).copy()
    room[~planted] = 0.
    room[:, 2] = 0.
    effect = -push * (room * kp[LEG].reshape(4, 3))[:, None, :]
    along = (axis @ effect[:, :2]).ravel()
    yaw = (lever[:, 0, None]*effect[:, 1] - lever[:, 1, None]*effect[:, 0]).ravel()
    direction = along - yaw * ((along @ yaw) / max(yaw @ yaw, 1.e-18))
    available = direction @ along
    if available <= 1.e-12:
        return request
    fractions = -direction * min(1./abs(direction).max(), demand/available)
    request = (room.ravel()*np.clip(fractions, -1., 1.))[JOINT]
    # The swing shin can already be at a velocity-dependent torque limit.
    # No knee extension is needed to dissipate forward angular motion.
    thighs = 4 + np.flatnonzero(~planted)
    swing = -.5 * demand * (jac[~planted, :2, 1] @ axis) / kp[thighs]
    request[thighs] = swing * (STEP / max(STEP, abs(swing).max()))
    return request


def distribute(jac, push, kp, margin, support, wrench, displacement, priority):
    """A single fixed-size normal equation, all terms in world coordinates.

    A supporting foot moves the body opposite its own force. For a free foot
    the same motor increment instead moves the foot through its Jacobian.
    The input margin scales the columns before the inverse, so a saturated
    motor cannot absorb the correction allocated to other joints.
    """
    # In work coordinates every leg owns the three contiguous columns of
    # its block. The native policy stores the same joints by motor type.
    room = margin[LEG].reshape(4,3)
    forces = push * (kp*margin)[LEG].reshape(4,1,3)
    reaction = -forces * support[:,None,None]
    translation = reaction.transpose(1,0,2).reshape(3,12)
    yaw = (priority[:,0,None] * reaction[:,1,:] - priority[:,1,None] * reaction[:,0,:]).ravel()
    body = np.vstack((translation,yaw)) / WRENCH[:,None]
    # 0.16 mm/N models a short contact displacement. On an unloaded leg use
    # the geometric displacement instead, with a looser 3 mm normalization.
    local = np.where(support[:,None,None], .00016*forces, jac*room[:,None,:])
    scale = np.where(support, .0008, .003)
    weighted = local/scale[:,None,None]
    mapping = np.einsum('fij,fg->figj', weighted, np.eye(4)).reshape(12,12)
    a = np.vstack((body,mapping))
    b = np.r_[wrench/WRENCH, (displacement/scale[:,None]).ravel()]
    fractions = np.linalg.solve(a.T@a+.14*np.eye(12),a.T@b)
    clipped = np.clip(fractions,-1.,1.)
    return (clipped*room.ravel())[JOINT], (body@clipped)*WRENCH


class Predictive:
    def __init__(self, gain, heading, s, ref):
        self.rebound = self.shear = self.preload = False
        if isinstance(gain, dict):
            if set(gain) != {'mode', 'gain'} or gain['mode'] not in ('rebound', 'shear', 'preload'):
                raise ValueError('unknown straight correction')
            self.rebound = gain['mode'] == 'rebound'
            self.shear = gain['mode'] == 'shear'
            self.preload = gain['mode'] == 'preload'
            gain = gain['gain']
        if type(gain) is not int or gain not in (-1,0,1):
            raise ValueError('signed matrix test requires -1, 0, or +1')
        self.gain, self.heading = gain, float(heading)
        self.axis = np.array([np.cos(heading),np.sin(heading)])
        self.start = s.pos[0,:2].astype(float)
        self.v0 = s.world_velocity[0,:2] @ self.axis
        self.destination = self.start + .48*self.v0*self.axis
        self.offset = Rotation.from_euler('xyz', [*ref['rpy'][:2],heading]).apply(ref['feet'])
        self.z = float(ref['body'][2])
        self.last = s.feet[0].astype(float)
        self.anchor = self.last.copy()
        self.support = s.loads[0]>1.
        self.floor = self.last[:,2].min()
        self.held = np.zeros(12)
        self.ticks, self.axes, self.pads = [], [], []

    def preload_request(self, feet, velocity, lever, jac, push, ground, kp, margin, demand):
        self.mode = self.support.copy()
        self.request = preload_pair(demand, self.mode, self.axis, lever, jac, push, kp, margin)
        reaction = -(push @ (kp*self.request)[LEG].reshape(4, 3, 1))[..., 0]
        reaction[~self.mode] = 0.
        yaw = np.cross(lever, reaction).sum(axis=0)[2]
        self.body = np.r_[self.start, self.destination, np.zeros(4), -demand*self.axis,
                          0., 0., reaction.sum(axis=0), yaw]
        self.facts = np.column_stack((self.support, self.anchor[:, :2], velocity, -ground,
                                      feet[:, :2]-self.anchor[:, :2], np.full(4, demand), reaction))

    def shear_request(self, feet, velocity, lever, push, ground, kp, margin, foot):
        self.mode = self.support.copy()
        excess = np.zeros(4)
        self.request = np.zeros(12)
        if foot is not None:
            excess[foot[0]] = foot[1]
            self.request = shear_release(foot, ground, lever, push, kp, margin)
        reaction = -(push @ (kp*self.request)[LEG].reshape(4, 3, 1))[..., 0]
        yaw = np.cross(lever, reaction).sum(axis=0)[2]
        self.body = np.r_[self.start, self.destination, np.zeros(8), reaction.sum(axis=0), yaw]
        self.facts = np.column_stack((self.support, self.anchor[:, :2], velocity, -ground,
                                      feet[:, :2]-self.anchor[:, :2], excess, reaction))

    def rebound_request(self, feet, velocity, jac, push, tau, kp, rise, relief):
        # A positive upward toe force reduces the upward ground reaction.
        # A single limit per leg avoids introducing a tangential demand by
        # independently clipping only the hip, thigh or knee.
        request = (relief[:, None]*jac[:, 2]).T.ravel()/kp
        self.request = limit_pressure(request, np.full(12, STEP))
        self.mode = self.support.copy()
        allocated = -(push@(kp*self.request)[LEG].reshape(4,3,1))[..., 0]
        self.body = np.r_[self.start, self.destination, 0., 0., rise, 0.,
                          0., 0., -relief.sum(), 0., allocated.sum(axis=0), 0.]
        nominal = (push@tau[LEG].reshape(4,3,1))[..., 0]
        self.facts = np.column_stack((self.support, self.anchor[:, :2], velocity, nominal,
                                      feet[:, :2]-self.anchor[:, :2], relief, np.zeros((4,3))))

    def update(self, s, feet, velocity, load, jac, push, tau, kp, margin):
        xy = s.pos[0,:2]
        v = s.world_velocity[0]
        along = v[:2]@self.axis
        # Algebraic capture point at the release deceleration v0/.96.
        # This uses the current measured speed, not a future trajectory.
        speed = max(.15,abs(self.v0))
        stopping = .48 * along * min(1.3,abs(along)/speed)
        capture = xy + stopping*self.axis + .10*(v[:2]-along*self.axis)
        error = self.destination-capture
        yaw = s.rpy[0,2]-self.heading
        rate = s.rot.inv().apply(s.omega)[0,2]
        next_yaw = np.arctan2(np.sin(yaw+.02*rate),np.cos(yaw+.02*rate))
        rise = v[2]+3.*(s.pos[0,2]+.02*v[2]-self.z)
        wrench = np.r_[limit_length(100.*error, 10.), np.clip(-55.*rise,-12.,6.),
                       np.clip(-24.*next_yaw-1.6*rate,-2.5,2.5)]
        # The impulse and the swing target are expressed relative to the
        # same allowable center. Only measured load selects the response map.
        center = self.destination - self.axis*np.clip(error@self.axis,-.04,.04)
        reference = np.column_stack((center+self.offset[:,:2], np.full(4,self.floor)))
        nominal = (push @ tau[LEG].reshape(4,3,1))[...,0]
        projected = feet + .02*limit_length(velocity,.8)
        drift = feet[:,:2]-self.anchor[:,:2]
        excursion = drift + .02*limit_length(velocity[:,:2],.2)
        excursion += .00016*limit_length(nominal[:,:2],40.)
        norm = np.linalg.norm(excursion,axis=1)
        risk = np.clip((norm-.005)/.004,0.,1.)
        risk *= np.clip((np.linalg.norm(drift,axis=1)-.002)/.003,0.,1.)
        deficit = np.column_stack((-limit_length(excursion,.0016)*risk[:,None],np.zeros(4)))
        progress = np.clip((xy-self.start)@self.axis*np.sign(self.v0)/(.48*speed),0.,1.)
        swing = reference-projected
        swing[:,2] = np.minimum(0.,swing[:,2]+.02)
        free = progress**2*limit_length(swing*.18,.005)
        goal = np.where(self.support[:,None],deficit,free)
        # At an ambiguous contact no additional torque is committed.
        allowed = np.tile((load>5.) | (load<=1.),3)
        request, allocated = distribute(jac,push,kp,margin*allowed,self.support,
                                        wrench,goal,feet[:,:2]-xy)
        self.request = request
        self.mode = self.support.copy()
        self.body = np.r_[capture, self.destination, next_yaw, rate, rise, progress, wrench, allocated]
        self.facts = np.column_stack((self.support, self.anchor[:,:2], velocity,
                                      nominal, drift, risk, goal))

    def command(self, age, s, gait, original, position):
        if age != len(self.ticks):
            raise ValueError('missing or repeated Home motor write')
        policy = gait.policy
        kp, kd = ((gait.ref['kp'],gait.ref['kd']) if position else (policy.kp,policy.kd))
        kp, kd = (np.broadcast_to(np.asarray(x,dtype=float),(12,)) for x in (kp,kd))
        q, dq = s.q[0].astype(float), s.dq[0].astype(float)
        raw = np.asarray(original,dtype=float).reshape(12)[JOINT]
        tau = kp*(raw-q)-kd*dq if position else raw
        base = raw if position else q+(tau+kd*dq)/kp
        low = np.clip(23.5*(-1.-dq/30.),-23.5,0.)
        high = np.clip(23.5*(1.-dq/30.),0.,23.5)
        room = np.minimum(high-tau,tau-low)
        bounds = policy.bounds[:,JOINT]
        angle = np.minimum(bounds[1]-base,base-bounds[0])
        if not np.isfinite([q,dq,raw,room,angle]).all() or room.min() < -2.e-5:
            raise ValueError('invalid native torque')
        margin = np.clip(np.minimum(room/kp,angle)-1.e-6,0.,STEP)
        load, feet = s.loads[0].astype(float), s.feet[0].astype(float)
        grounded = load>1.
        renewed = grounded & ~self.support
        self.anchor[renewed | ~grounded] = feet[renewed | ~grounded]
        self.support = grounded
        if (load>5.).any():
            self.floor = np.median(feet[load>5.,2])
        velocity = (feet-self.last)*100.
        self.last = feet
        jac = s.rot.inv()[0].as_matrix()@leg_jacobians(q)
        push = pressure_map(jac)
        if self.rebound:
            rise, relief = rising_support(load, feet, s.world_velocity[0, 2])
            if not position or self.v0 <= 0.:
                relief.fill(0.)
        if self.shear or self.preload:
            ground = -(push @ tau[LEG].reshape(4, 3, 1))[..., 0]
        if self.preload:
            demand = (preload_demand(load, feet, velocity, ground, self.axis,
                                     self.v0, s.world_velocity[0, :2] @ self.axis)
                      if not position else 0.)
        if self.shear:
            foot = (outgoing_shear(load, ground, self.axis)
                    if not position and self.v0 > 0. else None)
        if age%2==0:
            if self.rebound:
                self.rebound_request(feet,velocity,jac,push,tau,kp,rise,relief)
            elif self.preload:
                self.preload_request(feet, velocity, feet-s.pos[0], jac, push, ground,
                                     kp, margin, demand)
            elif self.shear:
                self.shear_request(feet, velocity, feet-s.pos[0], push, ground, kp, margin, foot)
            else:
                self.update(s,feet,velocity,load,jac,push,tau,kp,margin)
            # The native handover requires zero residual. This envelope is
            # common to every direction and does not select another policy.
            target = self.gain*np.clip((.96-age*.01)/.10,0.,1.)*self.request
            if (self.shear or self.preload) and abs(target-self.held).max() > STEP:
                # Withdraw the whole pair before a reversal. Per-axis slew
                # clipping would break the projected zero-yaw direction.
                target = np.zeros(12)
            self.held += np.clip(target-self.held,-STEP,STEP)
        if self.rebound:
            # Saturation only blocks torque further in the saturated
            # direction. Never increase a pre-existing target violation.
            room = np.where(self.held > 0., high-tau, np.where(self.held < 0., tau-low, room))
            allowed = np.clip(np.minimum(room/kp, angle)-1.e-6, 0., STEP)
            delta = limit_pressure(self.held, allowed)
            delta *= np.tile(relief > 0., 3)
        elif self.shear or self.preload:
            # Recheck the original pair on every write. A touchdown or a
            # mode change must cancel both sides, even between proposals.
            if self.preload:
                # A saturated swing thigh can still shed torque. Use only
                # *inward* authority there and keep both angle bounds.
                room = np.where(self.held > 0., high-tau, np.where(self.held < 0., tau-low, room))
                margin = np.clip(np.minimum(room/kp, angle)-1.e-6, 0., STEP)
            eligible = demand > 0. if self.preload else foot is not None
            if not eligible or not np.array_equal(self.mode, grounded):
                delta = np.zeros(12)
            else:
                proposal = self.held
                if self.preload:
                    # The toe can move forward from the knee alone while
                    # the thigh still rotates backwards. Withhold both
                    # swing offsets until each damper removes motor work.
                    # The negative comparator uses the same eligibility.
                    free = np.tile(~grounded, 3)
                    if (self.gain*proposal[free]*dq[free] > 0.).any():
                        proposal = np.where(free, 0., proposal)
                limit = np.divide(margin, abs(proposal), out=np.ones(12), where=proposal != 0.)
                delta = proposal * min(1., limit.min())
        else:
            delta = np.clip(self.held,-margin,margin)
        same_contact = (self.mode==grounded) & ((load>5.) | ~grounded)
        delta *= np.tile(same_contact,3)
        estimated = (push@(delta*kp)[LEG].reshape(4,3,1))[...,0]
        ratio = .12*np.maximum(0.,load-5.)/np.maximum(np.linalg.norm(estimated,axis=1),1.e-10)
        scale = np.where(grounded,np.minimum(1.,ratio),1.)
        delta *= scale.min() if self.shear or self.preload else np.tile(scale,3)
        sent = raw + (delta if position else kp*delta)
        self.ticks.append(np.r_[age,float(position),load,self.body])
        self.pads.append(self.facts.copy())
        self.axes.append(np.stack((raw,kp,kd,tau,room,angle,self.request,
                                   self.held.copy(),delta,kp*delta,sent)))
        return sent[LEG].reshape(np.shape(original)) if delta.any() else original

    def export(self):
        return dict(r_pred_tick=np.asarray(self.ticks).reshape(-1,22),
                    r_pred_leg=np.asarray(self.pads).reshape(-1,4,15),
                    r_pred_axis=np.asarray(self.axes).reshape(-1,len(AXIS_FIELDS),12),
                    r_pred_channels=np.asarray(AXIS_FIELDS))


class PredictiveRegression(RepairRegression):
    def __init__(self, case, gait):
        super().__init__(case,gait)
        if (self.key not in ('W','S') or case['path']!='RFixed'
                or any(k in case for k in ('r_robust_landing','r_robust_straight',
                                           'r_robust_tangent','r_phase','r_precision','r_airtime'))):
            raise ValueError('expected original RFixed W/S')
        self.feedback = None
        self.measured = []

    def step(self,k,s):
        if k == self.case['n']:
            self.feedback = Predictive(self.case['r_robust_predictive'],self.gait.heading[0],s,self.gait.ref)
        if self.feedback is None:
            return super().step(k,s)
        writer = _Writer(self.gait,s,self.feedback,k-self.case['n'])
        self.gait.robot = writer
        try:
            return super().step(k,s)
        finally:
            self.gait.robot = writer.robot

    def capture_contacts(self,k):
        """Audit immediately after capture_loads, before another arm command."""
        if self.feedback is None:
            return
        if k-self.case['n']!=len(self.measured):
            raise ValueError('misaligned post-step contact audit')
        raw = self.robot.get_contacts(with_entity=self.gait.floor,is_padded=True)
        self.measured.append(pad_measurement(raw, [f.idx for f in self.gait.feet]))

    def export(self):
        return {**super().export(), **(self.feedback.export() if self.feedback else {}),
                'r_pred_contact':np.asarray(self.measured).reshape(-1,4,7)}
