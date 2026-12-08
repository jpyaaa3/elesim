"""Single-foot preparation for an authorized flat-floor parking pivot (Sim)."""
import numpy as np

from ..foot_workspace import foot_angles_body, foot_position_body
from .equations import DT, LEG_ORDER, ease, support_effort


BODY_SWEEP_M = .030


class EntrySteps:
    def __init__(self, sample, targets, held, kp):
        self.origin = sample.pos[0].copy()
        self.rotation = sample.rot.inv()[0]
        self.original_targets = targets.copy()
        self.targets = targets.copy()
        self.anchors = sample.feet[0].copy()
        self.targets[:, 2] = self.anchors[:, 2]
        self.leg = None
        self.ticks = 0
        self.steps = 0
        self.preload = np.asarray(held).reshape(4, 3) - sample.q[0, LEG_ORDER].reshape(4, 3)
        self.body_shift = np.zeros(2)
        self.kp = kp
        self.commanded = np.asarray(held).reshape(4,3).copy()
        self.initial_load = sample.loads[0].copy()
        self.cop_offset = np.average(self.anchors[:,:2], axis=0, weights=self.initial_load) - self.origin[:2]

    def fit_targets(self, feet):
        # A common displacement of all four contacts can be absorbed by the
        # trunk; lifting each foot to undo that same displacement causes churn.
        nominal = self.original_targets[:,:2]
        xy = feet[:,:2]
        a = nominal-nominal.mean(axis=0)
        b = xy-xy.mean(axis=0)
        yaw = np.arctan2(np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0]),np.sum(a*b))
        yaw = np.clip(yaw, -.025, .025)
        c, sn = np.cos(yaw), np.sin(yaw)
        centered = (nominal-self.origin[:2]) @ np.array([[c,sn],[-sn,c]])
        shift = (xy-centered).mean(axis=0)-self.origin[:2]
        shift *= min(1., .012/max(np.linalg.norm(shift),1.e-9))
        self.targets[:,:2] = self.origin[:2] + centered + shift

    @staticmethod
    def tripod(xy, leg, cop, offsets=()):
        triangle = np.delete(xy, leg, axis=0)
        edges = np.roll(triangle, -1, axis=0) - triangle
        lengths = np.linalg.norm(edges, axis=1)
        if lengths.min() < .001:
            return -np.inf, np.zeros(2)
        normals = np.column_stack((-edges[:, 1], edges[:, 0])) / lengths[:, None]
        normals *= np.sign(normals[0] @ (triangle[2] - triangle[0]))
        distances = np.sum(normals * (cop - triangle), axis=1)
        normal = normals[np.argmin(distances)]
        travel = .022
        for delta in offsets:
            room = BODY_SWEEP_M**2 - delta @ delta
            if room < 0:
                return -np.inf, np.zeros(2)
            # Positive intersection along the support normal with the sweep sphere.
            parallel = delta[:2] @ normal
            travel = min(travel, np.sqrt(parallel**2 + room) - parallel)
        # Shifting towards the nearest edge's inward normal must also keep
        # the centre of pressure clear of the other two edges.
        slopes = normals @ normal
        for distance, slope in zip(distances, slopes):
            if slope < 0:
                travel = min(travel, (distance - .010) / -slope)
        shift = max(0., travel) * normal
        return float(np.min(distances + normals @ shift)), shift

    def select(self, s):
        xy = s.feet[0, :, :2]
        target = self.targets[:, :2]
        error = np.linalg.norm(target - xy, axis=1)
        self.cop_offset = np.average(xy, axis=0, weights=s.loads[0]) - s.pos[0, :2]
        cop = self.origin[:2] + self.cop_offset
        # Estimate trunk travel with the displacement of the four-foot centre
        # through touchdown. Reserve that travel as well as the measured
        # offset from the original 3-D sweep origin before shifting onto a
        # tripod. The live pose guard still measures the actual trunk.
        body_offset = s.pos[0] - self.origin

        def transfer(feet, leg, landing):
            # At touchdown the body command returns to origin. Carry the
            # current measured residual until a new sample replaces it.
            landed = body_offset.copy()
            landed[:2] += (landing - feet[leg]) / 4
            margin, shift = self.tripod(feet, leg, cop, (body_offset, landed))
            if margin < .010:
                return None
            after = feet.copy()
            after[leg] = landing
            return margin, shift, after

        # Only start routes that reach all remaining targets. A best partial
        # prefix can strand the MPC handoff after the first physical lift.
        def best_order(feet, remaining):
            if not remaining:
                return np.inf, None
            best, first = -np.inf, None
            for leg in sorted(remaining):
                step = transfer(feet, leg, target[leg])
                if step is None:
                    continue
                margin, shift, after = step
                later, _ = best_order(after, remaining - {leg})
                score = min(margin, later)
                if score > best:
                    best, first = score, (leg, shift)
            return best, first

        remaining = set(np.flatnonzero(error > .008))
        budget = 8 - self.steps
        choice = None
        if len(remaining) <= budget:
            _, choice = best_order(xy, remaining)
        landing = None
        if choice is None:
            best_bridge = None
            for leg in range(4):
                required = remaining | {leg}
                if 1 + len(required) > budget:
                    continue
                for other in sorted(remaining - {leg}):
                    for start in (xy[leg], target[leg]):
                        toward = xy[other] - start
                        length = np.linalg.norm(toward)
                        if length < .15:
                            continue
                        for travel in (.035, .060, .085, .110, .135):
                            point = start + (travel / length) * toward
                            step = transfer(xy, leg, point)
                            if step is None:
                                continue
                            margin, shift, after = step
                            later, _ = best_order(after, required)
                            if not np.isfinite(later):
                                continue
                            score = (min(margin, later), -np.linalg.norm(point - xy[leg]))
                            if best_bridge is None or score > best_bridge:
                                best_bridge = score
                                choice, landing = (leg, shift), point
        if choice is None:
            margins = [round(self.tripod(xy, leg, cop)[0] * 1000, 1) for leg in range(4)]
            raise ValueError(f'no complete pivot entry within support and body sweep: margins_mm={margins}, errors_mm={np.round(error*1000,1)}')
        leg, shift = choice
        self.preload = self.commanded - s.q[0,LEG_ORDER].reshape(4,3)
        self.initial_load = s.loads[0].copy()
        self.load_trim = np.zeros(4)
        self.leg = leg
        print(f'[home-entry] leg={leg} errors={np.round(error*1000,1)}',flush=True)
        self.anchors = s.feet[0].copy()
        self.start = xy[leg].copy()
        self.landing = self.targets[leg].copy()
        if landing is not None:
            self.landing[:2] = landing
            print(f'[home-entry] intermediate foot={leg} delta_mm={np.round((landing-self.start)*1000,1)}', flush=True)
        self.body_shift = shift
        self.ticks = 0
        self.touchdown_wait = 0
        self.steps += 1

    def command(self, s, lower, upper):
        feet = s.feet[0]
        if (np.linalg.norm(s.pos[0]-self.origin) > BODY_SWEEP_M or
                (self.rotation.inv()*s.rot.inv()[0]).magnitude() > .05):
            raise ValueError('entry step left certified body sweep')
        if self.leg is None:
            # Each step starts at measured four-foot Stand. Re-anchor the
            # footholds there; the total body sweep is still checked against
            # the single origin from before the first step.
            if not s.planted():
                raise ValueError('entry step needs settled four-foot support')
            if self.steps >= 4 and np.max(np.linalg.norm(feet[:, :2]-self.targets[:, :2],axis=1)) < .035:
                self.fit_targets(feet)
            # A small residual is finished by the loaded Stand servo.
            # Admission itself still uses all original measured tolerances.
            if np.max(np.linalg.norm(feet[:, :2]-self.targets[:, :2],axis=1)) <= .018:
                return None
            if self.steps >= 8:
                raise ValueError('entry step count exhausted')
            self.select(s)
        leg = self.leg
        support = np.arange(4) != leg
        if np.min(s.loads[0, support]) <= 5 or np.max(np.linalg.norm(
                feet[support]-self.anchors[support],axis=1)) > .01:
            raise ValueError(f'entry step lost tripod support: loads={s.loads[0,support]} slip={np.linalg.norm(feet[support]-self.anchors[support],axis=1)}')
        t = self.ticks * DT
        self.ticks += 1
        # Establish the trunk shift under four feet before transferring load.
        # The swing clock starts only after this planted preparation.
        shift_in = ease(t/.45)
        t = max(0.,t-.45)
        desired = self.anchors.copy()
        # Shift first. Lift vertically before translating the foot.
        shift = shift_in * (1-ease((t-.80)/.25))
        body = self.origin.copy()
        body[:2] += shift*self.body_shift
        if .25 <= t < .80:
            if .40 <= t < .65 and (s.loads[0,leg] > 5 or
                    feet[leg,2] < self.landing[2]+.008):
                raise ValueError('entry foot did not unload')
            desired[leg,2] += .025*ease((t-.25)/.15)*(1-ease((t-.65)/.15))
        desired[leg,:2] = self.start + ease((t-.40)/.25)*(self.landing[:2]-self.start)
        if t >= .80:
            if s.loads[0,leg] <= 5 or np.linalg.norm(feet[leg]-self.landing) > .01:
                if self.touchdown_wait >= 55:
                    raise ValueError(f'entry foot {leg} touchdown load={s.loads[0,leg]:.1f} N error={np.linalg.norm(feet[leg]-self.landing):.4f} m')
                if abs(t-.80)<1.e-8:
                    self.ticks -= 1
                self.touchdown_wait += 1
            desired[leg,2] -= min(.012,self.touchdown_wait*.0005)*(1-ease((t-.80)/.25))
        if t >= 1.05 and s.planted() and np.linalg.norm(feet[leg]-self.landing) <= .01:
            self.anchors[leg] = feet[leg]
            self.leg = None
        if t > 1.5:
            raise ValueError('entry step did not settle')
        # Relative FK correction preserves the contact-point convention and
        # uses measured joint angles for each IK solve.
        q = s.q[0,LEG_ORDER].reshape(4,3)
        local = self.rotation.inv().apply(desired-body) - s.rot.apply(feet-s.pos[0])
        # Unload the swinging leg before lifting. Balance the vertical force
        # and both horizontal-axis moments on the three supporting contacts.
        fraction = ease(t/.22) * (1-ease((t-.80)/.24))
        desired_cop = body[:2] + self.cop_offset
        matrix = np.vstack((self.anchors[support,:2].T, np.ones(3)))
        share = np.linalg.solve(matrix, np.r_[desired_cop, 1.])
        loads = np.zeros(4)
        loads[support] = share * self.initial_load.sum()
        delta_load = fraction * (loads-self.initial_load)
        # Correct trunk roll/pitch with a pure moment on the tripod.
        # A changing knee moment arm otherwise tips the base mid-swing.
        tilt = (self.rotation*s.rot[0]).as_rotvec()[:2]
        omega = s.rot.inv().apply(s.omega)[0,:2]
        moment = 160.*tilt - 12.*omega

        wanted = self.initial_load + delta_load
        self.load_trim += .015*(wanted-s.loads[0])
        self.load_trim = np.clip(self.load_trim,-14.,14.)
        delta_load += fraction*self.load_trim
        # Stabilize the floating trunk in world coordinates even during the
        # return to four-foot support. Distribute the feedback wrench over
        # the currently supporting feet, without commanding the swing foot.
        accel = 75.*(body-s.pos[0])-10.*s.world_velocity[0]
        yaw_error = (self.rotation*s.rot[0]).as_rotvec()[2]
        torque = np.r_[moment, 65.*yaw_error-6.*s.rot.inv().apply(s.omega)[0,2]]
        # support_effort enforces friction on a gravity-bearing wrench.
        weights = np.ones((1,4))
        weights[0,leg] = 1-fraction
        weight = np.array([self.initial_load.sum()])
        center = s.rot.apply(np.r_[self.cop_offset,0.])[0:1]
        gravity = np.array([[0.,0.,9.81]])
        args = (s.q,s.feet,s.pos,s.rot,weight,weights,center)
        stabilize = (support_effort(*args,gravity+accel,torque[None]) -
                     support_effort(*args,gravity,np.zeros((1,3))))[0,LEG_ORDER].reshape(4,3)
        stabilize *= shift_in
        result = []
        for i in range(4):
            if i == leg:
                swing = ease((t-.25)/.15)*(1-ease((t-.80)/.25))
                local[i] += swing*(s.rot.apply(desired[i]-s.pos[0])[0]
                                   - self.rotation.inv().apply(desired[i]-body))
            target = foot_angles_body(i, foot_position_body(i,q[i]) + local[i])
            if target is None:
                raise ValueError('entry step outside leg workspace')
            # Virtual work maps the change in upward floor reaction to motor torque.
            hip, thigh, calf = q[i]
            depth = .213*(np.cos(thigh)+np.cos(thigh+calf))
            reach = -.213*(np.sin(thigh)+np.sin(thigh+calf))
            dz = np.array([(.0955 if i%2==0 else -.0955)*np.cos(hip)+depth*np.sin(hip),
                           -reach*np.cos(hip), .213*np.sin(thigh+calf)*np.cos(hip)])
            offset = self.preload[i] + (stabilize[i]-dz*delta_load[i])/self.kp
            if i == leg:
                offset *= 1-swing
            result.append(target + offset)
        result = np.asarray(result)
        if not np.isfinite(result).all() or np.any(result<lower) or np.any(result>upper):
            raise ValueError('entry step exceeds joint limits')
        self.commanded = result
        return result.ravel()
