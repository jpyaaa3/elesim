"""Closed-loop correction of the last Home contacts before native Stand.

The recorded trajectory remains in charge of lift order, support preload,
joint limits, Stand timing and the no-hop interlock on the front pair.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def leg_jacobians(q):
    """Foot position derivatives in body coordinates, one matrix per leg."""
    hip, thigh, calf = q.reshape(3, 4)
    beta = thigh + calf
    sn, cs = np.sin(hip), np.cos(hip)
    depth = .213 * (np.cos(thigh) + np.cos(beta))
    x = -.213 * (np.sin(thigh) + np.sin(beta))
    upper = .0955 * np.array([1., -1., 1., -1.])
    result = np.zeros((4, 3, 3))
    result[:, 1, 0] = depth*cs - upper*sn
    result[:, 2, 0] = depth*sn + upper*cs
    result[:, 0, 1] = -depth
    result[:, 1, 1] = sn*x
    result[:, 2, 1] = -cs*x
    result[:, 0, 2] = -.213*np.cos(beta)
    result[:, 1, 2] = -.213*sn*np.sin(beta)
    result[:, 2, 2] = .213*cs*np.sin(beta)
    return result


def pressure_reactions(feet, load, moment, translation):
    """Restore heading about the center of pressure using only loaded legs."""
    pressure = np.maximum(load-1., 0.)
    share = pressure / max(pressure.sum(), 1.)
    arms = feet - (share @ feet)
    inertia = (share * np.square(arms).sum(1)).sum()
    tangent = arms[:, ::-1]*[-1, 1]
    reaction = share[:, None]*(translation + tangent*(moment/max(.012, inertia)))
    scale = np.minimum(1., .20*pressure / np.maximum(.01, np.linalg.norm(reaction, axis=1)))
    return reaction * scale[:, None]


def _ramp(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3-2*x)


def footprint_angle(reference, measured):
    """Least-squares planar rotation independent of footprint translation."""
    ref = reference - reference.mean(-2, keepdims=True)
    live = measured - measured.mean(-2, keepdims=True)
    tangent = ref[..., ::-1] * [-1., 1.]
    return np.arctan2((tangent * live).sum((-2, -1)), (ref * live).sum((-2, -1)))


def close_footprint(reference, measured, center, landed, free):
    """Give flying feet the missing yaw contribution of the planted feet.

    The support map is solved in the world frame. Do not turn an already
    loaded toe toward the reference. A flyer's change is bounded to 25 mm
    before applying the separate joint angle, rate and torque limits.
    """
    if not landed.any() or not free.any():
        return center, np.zeros_like(reference)
    observed_center = (measured[landed] - reference[landed]).mean(axis=0)
    center = center + np.clip(observed_center-center, -.025, .025)
    tangent = (reference - reference.mean(0))[:, ::-1] * [-1., 1.]
    residual = ((measured-reference-center)[landed]*tangent[landed]).sum()
    inertia = np.square(tangent[free]).sum()
    correction = np.zeros_like(reference)
    correction[free] = -tangent[free]*(residual/max(inertia, .012))
    length = np.linalg.norm(correction, axis=1, keepdims=True)
    correction *= np.minimum(1., .025/np.maximum(length, 1.e-9))
    return center, correction


class LoadTransfer:
    """Modify only horizontal placement and torque during the loaded approach."""
    def __init__(self, trajectory, settings, signature_error):
        self.trajectory = trajectory
        self.start = trajectory.start
        self.placement, self.yaw_gain, self.drive = settings[:3]
        self.closure = settings[3] if len(settings) == 4 else None
        self.lifted = np.zeros(4, bool)
        self.bearing = np.zeros(4, int)
        if not np.isfinite(settings).all() or np.min(settings) < 0:
            raise ValueError("nonnegative finite landing settings required")
        # Suppress correction in the interpolation noise around a recorded
        # state. Use the same measured q, 80 ms*dq signature as the library.
        self.strength = _ramp((signature_error-.001)/.06)
        self.previous = None
        self.correction = np.zeros(12)
        self.history = []

    def goals(self, age, q, dq, demand, feet, load, body, heading, previous_load):
        base = self.trajectory
        goal, active, hold = base.goals(age, q, dq, demand, feet, load, body, heading, previous_load)
        t = float(age[0])
        if self.previous is None:
            reference = base.ref["rpy"].copy()
            reference[2] = heading[0]
            self.offsets = Rotation.from_euler("xyz", reference).apply(base.ref["feet"])[:, :2]
            self.axis = np.array([np.cos(heading[0]), np.sin(heading[0])])
        if not active[0] or hold[0] or not self.strength:
            return goal, active, hold

        # Aim the rising foot from the measured frame at a *world* footprint.
        # Use observed travel to choose its center inside the distance budget.
        rot = Rotation.from_quat(body[0, [4, 5, 6, 3]]).as_matrix()
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        rate = 0.
        velocity = np.zeros((4, 2))
        if self.previous is not None:
            old_yaw, old_feet = self.previous
            rate = np.arctan2(np.sin(yaw-old_yaw), np.cos(yaw-old_yaw))/.01
            velocity = (feet[0, :, :2]-old_feet)/.01
        self.previous = yaw, feet[0, :, :2].copy()
        remaining = max(0., self.start+base.native_age-t)
        fade = _ramp((t-max(self.start, .40))/.15)*_ramp(remaining/.13)
        drive_fade = fade if self.closure is None else _ramp((t-self.start)/.10)*_ramp(remaining/.14)
        free = load[0] <= 1.
        if t >= .40:
            self.lifted |= free
            self.bearing = np.where(free, 0, self.bearing+1)
        if not drive_fade and not self.correction.any():
            return goal, active, hold
        speed = body[0, 7:9]
        if self.closure is None:
            center = body[0, :2] + speed*min(.19, .45*remaining)
            gap = (base.endpoint[0]-center) @ self.axis
            center += self.axis*(gap - np.clip(gap, -.036, .036))
            aim = center+self.offsets
            need = ((base.endpoint[0]-body[0, :2]) / max(.16, remaining) - speed) @ self.axis
        else:
            # The 0.48*v release reference is the area under a 0.96 s
            # constant-deceleration ramp. Prevent a predicted short stop
            # while the support legs can still change the braking impulse.
            horizon = max(0., .96-t)
            center = body[0, :2] + .5*horizon*speed
            missing = base.direction*((base.endpoint[0]-center) @ self.axis)
            need = base.direction*max(0., missing-.020)/max(.22, horizon)
            settled = self.lifted & (self.bearing >= 2)
            center, trim = close_footprint(self.offsets, feet[0, :, :2], center, settled, free)
            aim = center+self.offsets+self.closure*trim
        error = aim - feet[0, :, :2] - .025*np.clip(velocity, -.9, .9)
        jac = leg_jacobians(q[0])
        local = np.clip(error, -.04, .04) @ rot[:2]
        # Damped differential IK, used for a flying foot only.
        inverse = np.linalg.solve(jac @ jac.transpose(0, 2, 1) + .002*np.eye(3), local[..., None])
        swing = (jac.transpose(0, 2, 1) @ inverse)[..., 0] * self.placement
        # For a *loaded* foot use ground reactions. This does not write
        # forces on the body or change contact friction or the Stand gains.
        angle = np.arctan2(np.sin(yaw-heading[0]), np.cos(yaw-heading[0]))
        moment = np.clip(-self.yaw_gain*(angle+.04*rate), -6., 6.)
        drive = self.axis*np.clip(self.drive*need, -14., 14.)
        reaction = pressure_reactions(feet[0, :, :2], load[0], moment, drive)
        torque = np.einsum("fij,fi->fj", jac, -reaction @ rot[:2])
        stance = torque.T.ravel()/base.ref["kp"]
        delta = np.where(np.tile(free, 3), swing.T.ravel(), stance)
        envelope = np.where(np.tile(free, 3), fade, drive_fade)
        target = self.strength * envelope * np.clip(delta, -.04, .04)
        self.correction += np.clip(target-self.correction, -.005, .005)
        self.history.append(np.r_[t, self.correction, center, free])
        return goal+self.correction[None], active, hold


def capture_horizon(current, velocity, loads, forward, deceleration):
    """Shorten the catch by excess stopping distance at the transition.

    The previous brake predicted trunk travel from a fixed capture horizon
    even when the first support pair had not absorbed its expected share.
    """
    speed = float(np.linalg.norm(velocity[:2]))
    if not forward and loads[:2].max() > 1.:
        return current
    expected = .46 if forward else .64
    excess = max(0., speed*speed - expected*expected)/(2.*deceleration)
    if not forward:
        # Scale a hind-only catch by the available *paired* rear load.
        excess *= 2*loads[2:].min()/max(1., loads.sum())
    return max(.015, current-excess/max(.01, speed))


def share_landing(angular, direction, excess, free, limit=.016):
    """Pay rotation first, then translate the free pair by a common distance.

    The allowable translation is the intersection of two circles of radius
    limit with the braking axis. Clipping each foot independently would turn
    the pair and reintroduce angular preload as the body settles.
    """
    correction = np.zeros_like(angular)
    r = angular[free].copy()
    r *= min(1., limit/max(1.e-8,np.linalg.norm(r,axis=1).max()))
    dot = r @ direction
    cap = dot+np.sqrt(np.maximum(0.,limit**2-(r*r).sum(1)+dot**2))
    distance = np.clip(excess,0.,max(0.,cap.min()))
    correction[free] = r-distance*direction
    return correction


class DiagonalTransfer:
    """Use measured load handoff and separate yaw lock from native Stand."""
    def __init__(self, brake, settings):
        self.brake = brake
        self.deceleration, self.yaw_scale = settings[:2]
        self.check_axle = bool(len(settings) > 2 and settings[2])
        self.delay = settings[3] if len(settings) >= 4 else 0.
        self.recenter = settings[4] if len(settings) >= 5 else 0.
        self.angular_first = bool(len(settings) >= 6 and settings[5])
        self.confirm = 0
        self.offset = None
        if len(settings) > 6 or not 0. <= self.delay <= .02 or not 0. <= self.recenter <= 1.:
            raise ValueError("support delay compensation cannot exceed one controller tick")
        self.fore_only = False
        if self.deceleration <= 0 or not 0 <= self.yaw_scale <= 1:
            raise ValueError("invalid braking settings")
        self.forward = brake.goal[0, 0] > 0
        self.sign = np.sign(brake.goal[0, 1])
        self.stiffness = brake.load_params[0, 2]
        self.catch = round(100*brake.params[0, 0])
        self.history = []
        self.exchange = None
        self.yaw_ready = False

    def align(self, tick, sample):
        """Use the measured first diagonal to place its airborne counterpart."""
        brake = self.brake
        first = brake.first[0]
        ids = np.arange(4) if self.sign > 0. else np.array([1,0,3,2])
        load = sample.loads[0, ids]
        if self.offset is None:
            received = (load[first] > 10.).all() and (load[~first] <= 1.).all()
            self.confirm = self.confirm+1 if received else 0
            if self.confirm < 2:
                return
            feet = sample.feet[0, ids, :2]*[1., self.sign]
            c, s = np.cos(brake.heading_at_stop[0]), np.sin(brake.heading_at_stop[0])
            local = (feet-brake.endpoint[0, :2]) @ [[c,-s],[s,c]]
            raw = brake.ref['feet'][:, :2]
            expected = .5*(raw+raw[[1,0,3,2]]*[1.,-1.])
            rotation = footprint_angle(expected[first],local[first])
            tangent = expected[:, ::-1]*[-1., 1.]
            direction = brake.goal[0]*[1.,self.sign]
            direction = direction/np.linalg.norm(direction)
            excess = (local[first]-expected[first]).mean(0)@direction - self.rollout
            # Split the translation and angle error between the current
            # flight and the release towards the native loaded stance.
            if self.angular_first:
                self.offset = share_landing(-rotation*tangent, direction, self.recenter*excess, ~first)
            else:
                shift = -self.recenter*(max(0.,excess)*direction + rotation*tangent)
                norm = np.linalg.norm(shift,axis=1,keepdims=True)
                self.offset = shift*np.minimum(1., .016/np.maximum(norm,1.e-8))
                self.offset[first] = 0.
            self.begin = tick
            self.original = brake.impulse.geometry[0,:,:2].copy()
        # Geometry is in 8 mm units. Only a free foot can still change its
        # target. Retain its already-issued offset past contact.
        free = load <= 1.
        brake.impulse.geometry[0,free,:2] = (self.original[free] +
            _ramp((tick+1-self.begin)/.06*.01)*self.offset[free]/.008)

    def before(self, tick, sample):
        loads = sample.loads[0]
        imbalance = self.sign * (loads @ [1., -1., -1., 1.])
        if tick == self.catch:
            current = self.brake.params[0, 1]
            self.brake.params[0, 1] = capture_horizon(
                current, sample.world_velocity[0], loads, self.forward, self.deceleration)
            # A brief rebound after impact can invert the diagonal chosen by
            # the last solve alone. Use both solves if the new pair bore more
            # impulse and the final support split is ambiguous (40 to 60%).
            first = self.history[0][1]
            previous = self.history[-1][1]
            ambiguous = abs(imbalance) <= .2*loads.sum()
            if self.check_axle:
                # When only the forefeet or only the hindfeet bear load,
                # the instantaneous imbalance has no diagonal support pair.
                pairs = (loads > 1.).reshape(2, 2).sum(1)
                ambiguous |= bool(pairs.min() == 0 and pairs.max() == 2)
                # With no hind pressure the first receipt can lag by a 50 Hz
                # control tick. Do not add another tick of ballistic travel.
                self.fore_only = self.forward and self.delay > 0 and tuple(pairs) == (2, 0)
                if self.fore_only:
                    # At a 0.4g braking demand the unresolved kinetic energy
                    # gives a lower bound on remaining stopping distance.
                    self.rollout = np.square(sample.world_velocity[0, :2]).sum()/(2.*.4*9.81)
                    self.brake.params[0, 1] = max(0., self.brake.params[0, 1]-self.delay)
            if (first*previous < 0 <= first*imbalance and
                    first*(previous+imbalance) < 0 and ambiguous):
                self.exchange = previous < 0
        if (self.recenter and self.fore_only and 30 <= tick <= 53
                and self.brake.impulse.geometry is not None):
            self.align(tick, sample)
        if (not self.forward or self.fore_only) and 75 <= tick <= 113:
            self.yaw_ready |= bool((loads > 1.).all())
            if self.yaw_ready:
                ease = _ramp((tick-75)/18.)
                self.brake.load_params[0, 2] = self.stiffness*(1.+(self.yaw_scale-1.)*ease)
        if tick <= 113:
            self.history.append([tick, imbalance, self.brake.params[0, 1],
                                 self.brake.load_params[0, 2], self.exchange is not None])

    def after(self, tick):
        if tick == self.catch and self.exchange is not None:
            # At u=0 both diagonals are exactly on their original anchors.
            # The updated order therefore takes effect before either moves.
            side = self.exchange
            self.brake.first[0] = [side, not side, not side, side]


class PlantedReturn:
    """Return to native Stand from the taller fore/aft CTS posture.

    First lower the torso around the actual footprint. Only then remove the
    horizontal offset. Anchors remain those at the original shift request.
    """
    def __init__(self, source, gait, timing):
        from elesim_sim.robot.go2.home_gait.equations import JOINT_ORDER, STAND_Q, leg_angles
        self.lower, self.end, scale = timing
        if not 0 < self.lower < self.end <= 1.19 or not 0. <= scale <= 1.5:
            raise ValueError("invalid return settings")
        self.feet = source.feet.copy()
        self.terminal = source.target.copy()
        self.stand = STAND_Q
        angles = gait.ref["rpy"].copy()
        angles[2] = gait.heading[0]
        rot = Rotation.from_euler("xyz", angles)
        ref = gait.ref["feet"]
        offset = self.feet[0, :, :2] - rot.apply(ref)[:, :2]
        offset -= offset.mean(axis=0)
        shift = rot.inv().apply(np.column_stack((offset, np.zeros(4))))
        delta = (leg_angles(ref+scale*shift)-leg_angles(ref)).reshape(12)[JOINT_ORDER]
        self.neutral = STAND_Q + np.clip(delta, -.09, .09)

    def advance(self, gait, s):
        from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
        drift = np.linalg.norm(s.feet[0, :, :2]-self.feet[0, :, :2], axis=1)
        if (s.loads[0] <= 1.).any() or (drift > .01).any():
            raise ValueError("planted return lost anchored support")
        age = gait.tick*.01-gait.stop
        u = _ramp(age/self.lower)
        v = _ramp((age-self.lower)/(self.end-self.lower))
        target = (1.-u)*self.terminal + u*((1.-v)*self.neutral+v*self.stand)
        if not np.isfinite(target).all():
            raise ValueError("nonfinite planted return")
        self.target = target.reshape(1, 12)
        goal = self.target[0, LEG_ORDER]
        gait.robot.control_dofs_position(goal, dofs_idx_local=gait.indices)
        if v == 1.:
            gait.loaded_stand_target = goal.copy()


def projected_shear(displacement, velocity, feet, loads, gain):
    """Counter the next two ticks of sole travel without adding a yaw couple.

    Forces are world-frame commands on the feet. The nominal wrench allocator
    still applies the measured normal force and the original friction limits.
    """
    weight = np.maximum(loads-1., 0.)
    tangent = feet[:, ::-1]*[-1., 1.]
    expected = displacement+.020*velocity
    travel = np.maximum(1.e-8, np.linalg.norm(expected, axis=1))
    extra = np.minimum(.12*weight, gain*np.maximum(0., travel-.005))
    push = -expected*(extra/travel)[:, None]
    # Remove just the angular part with a pair of opposite forces about
    # the pressure centroid, then scale uniformly to preserve cancellation.
    if (weight > 0).sum() < 2:
        return np.zeros_like(push)
    share = weight/weight.sum()
    arms = tangent - share@tangent
    denom = (share[:, None] * arms**2).sum()
    if denom <= 1.e-6:
        return np.zeros_like(push)
    push -= (push*tangent).sum()/denom * share[:, None] * arms
    demand = np.linalg.norm(push, axis=1)
    bound = np.divide(.12*weight, demand, out=np.ones_like(demand), where=demand>0)
    return push * min(1., float(bound.min()), 7./max(.01, np.linalg.norm(push.sum(0))))


class BrakeShear:
    """100 Hz contact registration and 50 Hz update in the original allocator."""
    def __init__(self, policy, gain):
        if gain <= 0 or not np.isfinite(gain):
            raise ValueError("invalid shear gain")
        self.stop = policy.stop
        self.gain = gain
        self.history = []
        self.contact = np.zeros(4, bool)
        self.anchor = np.zeros((4, 2))
        self.previous = np.zeros((4, 2))
        self.base = self.stop.update
        self.stop.update = self.update

    def observe(self, tick, s):
        loaded = s.loads[0] > 1.
        self.feet = s.feet[0, :, :2].copy()
        self.loads = s.loads[0].copy()
        self.age = tick
        renewed = ~(loaded & self.contact)
        self.anchor[renewed] = self.feet[renewed]
        self.previous[renewed] = self.feet[renewed]
        self.velocity = (self.feet-self.previous)/.01
        self.previous = self.feet
        self.contact = loaded
        self.local = s.rot.as_matrix()[0, :2, :2]
        self.levers = self.feet-s.pos[0, :2]

    def update(self, *args):
        result = self.base(*args)
        if self.age < 45:
            push = projected_shear(self.feet-self.anchor, self.velocity, self.levers, self.loads, self.gain)
            self.stop.support_xy[0] += push @ self.local.T
            self.history.append(np.r_[self.age, push.ravel()])
        return result
