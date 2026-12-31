"""Offline variations of LoadedFinish, preserving the measured stand gate.

The CTS ramp is sampled at 50 Hz. This servo starts at the original 24th
physical tick after release, gets the actual outgoing torque, and runs at
100 Hz. Execution, owner selection and deadlines belong to the caller.
"""
import numpy as np

from elesim_sim.robot.go2.home_gait.equations import LEFT, LEG_ORDER

if __package__:
    from .go2_compound_finish import LoadedFinish, _ease
else:
    from go2_compound_finish import LoadedFinish, _ease


def _tripod_margin(triangle, point):
    """Minimum signed distance from the point to the three supporting edges."""
    edges = np.roll(triangle, -1, axis=0) - triangle
    normal = np.column_stack((-edges[:, 1], edges[:, 0]))
    lengths = np.linalg.norm(normal, axis=1)
    area = normal[0] @ (triangle[2] - triangle[0])
    if lengths.min() < .001 or abs(area) < 1.e-5:
        return -np.inf
    return np.min(np.sign(area) * np.sum(normal * (point-triangle), axis=1) / lengths)


def _reaction_torque(q, force):
    """Go2 leg J transpose times force exerted on the ground in body axes."""
    hip, thigh, calf = q.T
    fx, fy, fz = force.T
    depth = .213*(np.cos(thigh)+np.cos(thigh+calf))
    reach = -.213*(np.sin(thigh)+np.sin(thigh+calf))
    side = .0955*LEFT
    c, s = np.cos(hip), np.sin(hip)
    return np.column_stack(((depth*c-side*s)*fy+(side*c+depth*s)*fz,
                            -depth*fx+reach*(s*fy-c*fz),
                            -.213*np.cos(thigh+calf)*fx-.213*np.sin(thigh+calf)*(s*fy-c*fz)))


class RepairFinish(LoadedFinish):
    """Rear-support-aware transfer and a consistent landing reference.

    ramp       early reduction of the velocity request only
    landing    change the destination reference during unloaded swing only
    guard      landing, tripod choice, and load-weighted velocity damping
    transfer   guard plus ramp
    """

    front_capture = False
    retry_front = False
    reserve_reach = False

    def __init__(self, ref, stand, variant='transfer'):
        self.power = 3.
        self.swing_speed = None
        self.landing_gain = 0.
        self.short_swing = False
        self.catch_limit = 0
        self.catch_ticks = 0
        self.roll_guard = False
        self.swing_window = 0
        self.damp = 0.
        self.landing_age = -1
        self.verify_departure = False
        self.pair_unloaded = False
        self.departing = None
        self.release_offset = 0
        if isinstance(variant,dict):
            self.power = float(variant.get('power',3.))
            self.swing_speed = variant.get('speed')
            self.landing_gain = float(variant.get('landing_gain',0.))
            self.short_swing = bool(variant.get('short_swing',False))
            self.catch_limit = int(variant.get('catch_limit',0))
            self.roll_guard = bool(variant.get('roll_guard',False))
            self.swing_window = int(variant.get('swing_window',0))
            self.damp = float(variant.get('damp',0.))
            if not 0. <= self.damp <= 2.25:
                raise ValueError('Unbounded rotational damping')
            self.verify_departure = bool(variant.get('verify_departure',False))
            if not 0 <= self.swing_window <= 6:
                raise ValueError('Bound the initial unloading window')
            if not 0 <= self.catch_limit <= 16:
                raise ValueError('Unbounded capture wait')
            if not 0. <= self.landing_gain <= .7:
                raise ValueError('Out of bounds touchdown correction')
            if not 1. <= self.power <= 6. or (self.swing_speed is not None and not 1. <= self.swing_speed <= 3.):
                raise ValueError('Invalid brake shape')
            variant = variant.get('mode','transfer')
        if variant not in ('ramp', 'landing', 'guard', 'transfer'):
            raise ValueError(f'Unknown brake variant {variant!r}')
        super().__init__(ref, stand)
        self.variant = variant
        self.launch_limit = self.swing_window
        self.guarded = variant in ('guard', 'transfer')
        self.capture_wait = 0
        self.held_transfers = 0
        self.reordered = 0

    def prepare_release(self, s):
        """Identify the outgoing diagonal before its forefoot has lifted."""
        if not self.swing_window or (not self.verify_departure and s.loads[0].min() <= 5.):
            return
        yaw = s.rpy[0,2]
        forward = np.array([np.cos(yaw),np.sin(yaw)])
        if s.world_velocity[0,:2] @ forward < .50:
            return
        reach = (s.feet[0,:,:2]-s.pos[0,:2]) @ forward
        dx = reach-self.ref['feet'][:,0]
        fore = int(np.argmin(dx[:2]))
        hind = 3-fore
        other = [fore^1,hind^1]
        if (s.loads[0,fore] > 5. and min(s.loads[0,other]) > 5. and
                max(dx[fore],dx[hind]) < 0 and min(dx[other]) > 0 and
                s.loads[0,other].sum() >= .4*s.loads.sum()):
            self.launch_limit = self.swing_window
            if self.reserve_reach:
                # A planted toe loses forward reach faster on the outside
                # of a turn. Reserve the ten ticks of a forward swing before
                # spending any of that reach on a full-speed launch.
                stance = fore ^ 1
                side = np.array([-forward[1], forward[0]])
                y = (s.feet[0,stance,:2]-s.pos[0,:2]) @ side
                yaw_rate = s.rot[0].inv().apply(s.omega[0])[2]
                closing = s.world_velocity[0,:2] @ forward - yaw_rate*y
                if closing > 0.:
                    spare = int(np.floor(100.*dx[stance]/closing))-10
                    self.launch_limit = max(0, min(self.swing_window, spare))
            if self.launch_limit:
                self.departing = [fore,hind]

    def observe_release(self, age, s):
        if self.departing is None:
            return
        # Finish the last CTS launch of the trailing diagonal. Handoff
        # is still at 240 ms and the stance controller owns the same budget.
        self.release_offset = min(age,self.launch_limit)
        free = s.loads[0,self.departing].max() <= 5.
        confirmed = free and (self.pair_unloaded or not self.verify_departure)
        self.pair_unloaded = free
        if age >= self.launch_limit or confirmed:
            self.departing = None

    def ramp_factor(self, elapsed_ticks):
        if self.release_offset:
            duration = 24-self.release_offset
            x = np.clip((elapsed_ticks-self.release_offset)/duration,0.,1.)
            return (1.-x)**max(1., self.power*duration/24.)
        remaining = 1. - np.clip(elapsed_ticks/24., 0., 1.)
        # Preserve the release command, then leave more of the same 240 ms
        # for CTS to brake before the first 90/6 position-servo catch.
        return remaining**self.power if self.variant in ('transfer', 'ramp') else remaining

    def command(self, s, tau):
        # With both forefeet behind their neutral locations, rolling the
        # remaining velocity over the initial tripod can unload both hind
        # feet. Let the closed-loop zero command finish its active catch.
        # No extra simulation or braking time is added to the deadline.
        if self.age < 0 and self.catch_ticks < self.catch_limit:
            yaw = s.rpy[0,2]
            forward = np.array([np.cos(yaw),np.sin(yaw)])
            reach = (s.feet[0,:2,:2]-s.pos[0,:2]) @ forward
            speed = s.world_velocity[0,:2] @ forward
            short = reach.max() < self.ref['feet'][:2,0].mean()
            if short and (speed > .18 or (self.catch_ticks and speed > .10)):
                self.catch_ticks += 1
                return None
        goal = super().command(s,tau)
        if not self.damp or goal is None or len(self.done)<3 or self.fault:
            return goal
        # When the last toe lands quietly the passive preload can still
        # accelerate the body out of Stand. Dissipate rotation with a pure
        # couple, leaving the translational braking force unchanged.
        if self.landing_age < 0:
            if (s.loads[0].min()<=5. or np.linalg.norm(s.omega[0])>.12
                    or np.linalg.norm(s.world_velocity[0])>.025):
                return goal
            self.landing_age=0
        self.landing_age+=1
        if self.landing_age>=36 or s.loads[0].min()<=5.:
            return goal
        decay = 1.-_ease((self.landing_age-16)/20.)
        arms = s.rot[0].apply(s.feet[0]-s.feet[0].mean(0))
        couple = arms.T@arms
        inertia = np.trace(couple)*np.eye(3)-couple
        rate = np.linalg.solve(inertia+.0001*np.eye(3),self.damp*s.omega[0]*[12.,18.,22.])
        forces = np.cross(rate,arms)
        forces *= min(1.,float(np.min(.14*(s.loads[0]-5.) /
                            np.maximum(1.e-6,np.linalg.norm(forces,axis=1)))))
        delta = _reaction_torque(s.q[0,LEG_ORDER].reshape(4,3),forces)/self.kp
        return goal + decay*delta.ravel()*min(1.,.015/max(1.e-6,abs(delta).max()))

    def _support(self, s, leg):
        ids = np.arange(4) != leg
        loads = s.loads[0, ids]
        if not np.all(loads > 5.):
            return -np.inf
        triangle = s.feet[0, ids, :2]
        cop = (loads/loads.sum()) @ triangle
        pressure = _tripod_margin(triangle, cop)
        # A short dynamic catch need not be a static stand. Compare the
        # estimated midpoint COM with the patch reachable under a bounded
        # lateral reaction. 0.25 is a design allowance for that force ratio.
        yaw = self.attitude[2]
        center = s.pos[0, :2] + .010*np.array([np.cos(yaw), np.sin(yaw)])
        half_time = .005*(self.front_ticks if leg < 2 else 12)
        future = center + half_time*s.world_velocity[0, :2]
        height = s.pos[0, 2] - np.mean(s.feet[0, ids, 2])
        dynamic = _tripod_margin(triangle, future) + .25*height
        # Do not lift a hind foot while settling a fast forefoot impact.
        # The other hind foot must already carry weight through the catch.
        if leg >= 2 and self.done and self.done[-1] < 2:
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            speed = s.world_velocity[0, :2] @ forward
            if speed > .20 and s.loads[0, leg ^ 1] < .10*loads.sum():
                return -np.inf
        return min(pressure-.008, dynamic)

    def _advance(self, s):
        self._transfer(s)
        if self.leg is not None and self.step == 0 and self.short_swing:
            travel = np.linalg.norm(self.targets[self.leg,:2]-self.lift[:2])
            self.swing_ticks = min(self.swing_ticks, max(8, int(np.ceil(100.*travel/1.05))))
        if self.leg is not None and self.step == 0 and self.swing_speed:
            # A toe more than 15 cm behind its target cannot cover the same
            # span as a near toe in the short swing without dragging it.
            travel = np.linalg.norm(self.targets[self.leg,:2]-self.lift[:2])
            ticks = int(np.ceil(100.*travel/self.swing_speed))
            self.swing_ticks = max(self.swing_ticks,min(17,ticks))
            if self.roll_guard and self.leg < 2:
                self.swing_ticks = self._roll_window(s)

    def _roll_window(self,s):
        """Shorten only the extra time allowed for a long forefoot swing."""
        sign = 1 if self.leg == 1 else -1
        roll,_,yaw = s.rpy[0]
        side = np.array([-np.sin(yaw),np.cos(yaw)])
        speed = side @ s.world_velocity[0,:2]
        height = max(.15,s.pos[0,2]-s.feet[0,:,2].min())
        # A falling side and a trunk moving toward it both consume margin.
        rate = max(0.,sign*s.omega[0,0])+max(0.,-sign*speed/height)
        if rate <= 0.:
            return self.swing_ticks
        seconds = (np.deg2rad(10.)-sign*roll)/rate
        # Keep two ticks for the PD response and two load observations.
        available = int(np.floor(seconds*100))-4
        return min(self.swing_ticks,max(self.front_ticks,available))

    def _swing(self, s, tick, dt):
        target = super()._swing(s,tick,dt)
        leg = self.leg
        if not self.landing_gain or s.loads[0,leg] > 5.:
            return target
        # Limit horizontal lead to 12 mm while unloaded. Use this tick's
        # tracking error for both samples so velocity feedforward is continuous.
        u = self.step/self.swing_ticks
        desired = self.lift + _ease((u-.15)/.68)*(self.targets[leg]-self.lift)
        error = desired[:2]-s.feet[0,leg,:2]
        lead = min(self.landing_gain, .012/max(np.linalg.norm(error),1.e-9))
        return target+s.rot[0].apply(np.r_[error*lead,0.])

    def _transfer(self, s):
        super()._advance(s)
        if self.leg is None:
            return
        if self.step == self.swing_ticks//2 and self.variant != 'ramp':
            # At half swing both commands come from the Cartesian trajectory.
            # Select the destination before its touchdown blend, not after
            # the two bearing samples. The latter still gate the next lift.
            self.anchors[self.leg] = self.targets[self.leg]
        if not self.guarded or self.step:
            return
        # A short front footprint may lose the option to lift either
        # forefoot once the trunk rolls over the rear-first tripod.
        first = self.front_capture and not self.done and self.leg >= 2
        second = self.retry_front and len(self.done) == 1 and self.done[0] >= 2
        if first or second:
            yaw = self.attitude[2]
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            reach = (s.feet[0,:2,:2] - s.pos[0,:2]) @ forward
            if reach.max() < self.ref["feet"][:2,0].mean() and forward @ s.world_velocity[0,:2] > .10:
                if self.leg < 2 and self._support(s, self.leg) >= 0.:
                    return
                for i in np.argsort(reach):
                    if self._support(s, i) >= 0.:
                        self._redirect(s, int(i))
                        return
                # A transient unload during the first hind landing can
                # otherwise commit the opposite hind leg to a full swing.
                # Recheck on new physics samples within the original clock.
                if second and self.capture_wait < 4:
                    self.capture_wait += 1
                    self.held_transfers += 1
                    self.leg = None
                    self.phase = 'transfer'
                    return
        if self._support(s, self.leg) >= 0.:
            return
        choices = [(self._support(s, i), i) for i in range(4)
                   if i not in self.done and i != self.leg]
        margin, leg = max(choices, default=(-np.inf, None))
        if margin < 0.:
            self.held_transfers += 1
            self.leg = None
            self.phase = 'transfer'
            return
        self._redirect(s, leg)

    def _redirect(self, s, leg):
        self.reordered += 1
        self.leg = leg
        self.lift = s.feet[0, leg].copy()
        self.swing_ticks = self.front_ticks if leg < 2 else 12
        self.phase = 'place_' + ('FL', 'FR', 'RL', 'RR')[leg]

    def _place(self, s):
        goal = super()._place(s)
        if not self.guarded or self.age == 0:
            return goal
        # Brake the residual trunk velocity at the measured traction points.
        # Use a partial derivative correction so the existing position servo
        # still supplies the equilibrium preload and attitude stiffness.
        available = np.maximum(0., s.loads[0]-5.)
        if self.leg is not None:
            available[self.leg] = 0.
        share = available/max(available.sum(), 1.)
        requested = 105.*s.world_velocity[0, :2]
        magnitude = np.minimum(.25*available, np.linalg.norm(requested)*share)
        force = np.zeros((4, 3))
        force[:, :2] = magnitude[:, None] * requested/max(np.linalg.norm(requested), 1.e-8)
        joints = s.q[0, LEG_ORDER].reshape(4, 3)
        correction = _reaction_torque(joints, s.rot[0].apply(force))/self.kp
        correction *= .06/np.maximum(.06, abs(correction).max(axis=1, keepdims=True))
        return goal + _ease(self.age/6.)*correction
