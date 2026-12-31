"""Measured, one-foot-at-a-time completion of the offline compound CTS brake.

Call once per 10 ms after the CTS ramp. All samples and torque inputs use the
HomeGait joint-major order. The returned position goal uses leg-major order.
No physical state writes, gait inference, solver or simulator ownership here.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, leg_angles


def _ease(x):
    x = min(1., max(0., x))
    return x*x*(3.-2.*x)


class LoadedFinish:
    """Register one footprint in world coordinates and land into that footprint."""

    swing_ticks = 12

    def __init__(self, ref, stand):
        self.stand = np.array(stand, dtype=float).reshape(4, 3)
        self.kp = ref['kp'][LEG_ORDER].reshape(4, 3)
        self.kd = ref['kd'][LEG_ORDER].reshape(4, 3)
        self.ref = ref
        self.zero = leg_angles(ref['feet'])
        self.preload = self.stand-ref['joints'][LEG_ORDER].reshape(4, 3)
        self.phase = 'catch'
        self.fault = ''
        self.age = -1
        self.leg = None
        self.done = []
        self.bearing = 0
        self.hold = False
        self.floor_weight = np.zeros(4)
        self.landing_loads = None

    def _capture_time(self):
        return np.sqrt(self.origin[2]/9.81)

    def _begin(self, s, tau):
        self.start = (s.q[0, LEG_ORDER].reshape(4, 3)
                      + (tau[LEG_ORDER]+self.ref['kd'][LEG_ORDER]*s.dq[0, LEG_ORDER]
                         ).reshape(4, 3)/self.kp)
        self.origin = s.pos[0].copy()
        self.attitude = s.rpy[0].copy()
        self.center = self.origin.copy()
        # Brake residual momentum over ~160 ms. Keeping the original yaw avoids
        # interpreting a skewed CTS footprint as a request for further turning.
        self.center[:2] += np.clip(.08*s.world_velocity[0, :2], -.025, .025)
        # Under forward momentum the loaded forefeet are the pivot. Advance
        # the footprint by the excess velocity times the inverted-pendulum
        # capture time, instead of landing behind the moving trunk.
        forward = np.array([np.cos(self.attitude[2]), np.sin(self.attitude[2])])
        excess = max(0., s.world_velocity[0, :2] @ forward - .10)
        self.center[:2] += forward*min(.03, excess*self._capture_time())
        self.front_ticks = 10 if excess > 0. else 12
        self.center[2] = self.ref['body'][2]
        self.level = np.r_[self.ref['rpy'][:2], self.attitude[2]]
        self.targets = self.center+Rotation.from_euler('xyz', self.level).apply(self.ref['feet'])
        self.anchors = s.feet[0].copy()
        self.anchors[:, 2] = self.targets[:, 2]

    def _advance(self, s):
        loads = s.loads[0]
        if self.leg is not None:
            i = self.leg
            self.step += 1
            # A timer alone cannot certify landing. Two readings reject a
            # single impact impulse before transferring support.
            loaded = self.step >= self.swing_ticks and loads[i] > 5.
            if self.landing_loads is None or self.landing_loads.fresh:
                self.bearing = self.bearing+1 if loaded else 0
            if self.bearing < 2:
                return
            self.done.append(i)
            self.anchors[i] = self.targets[i]
            self.leg = None
            self.bearing = 0
        if len(self.done) == 4:
            self.phase = 'settle'
            quiet = (np.max(abs(s.rpy[0, :2]-self.level[:2])) < .035
                     and np.linalg.norm(s.world_velocity[0]) < .10)
            if quiet and np.min(loads) > 5. and np.max(self.floor_weight) < .25:
                self.hold = True
                self.phase = 'hold'
            return
        self.phase = 'transfer'
        if self.age < 5:
            return
        candidates = [i for i in range(4) if i not in self.done
                      and np.all(loads[np.arange(4) != i] > 5.)]
        if not candidates:
            return
        # Move the already unloaded toe first. Thereafter prefer its diagonal
        # partner so the bearing pair can keep supporting the same moment.
        partner = 3-self.done[-1] if self.done else -1
        self.leg = partner if partner in candidates else min(candidates, key=loads.__getitem__)
        # A badly skewed support triangle can keep another foot suspended
        # even after nominal extension. Once the catch has landed, repair
        # the largest span before moving a toe that is already near home.
        span = np.linalg.norm(self.targets[:, :2]-s.feet[0, :, :2], axis=1)
        far = max(candidates, key=span.__getitem__)
        if self.done and span[far] > .10 and span[far] > span[self.leg]+.04:
            self.leg = far
        self.swing_ticks = self.front_ticks if self.leg < 2 else 12
        self.lift = s.feet[0, self.leg].copy()
        self.step = 0
        self.phase = 'place_' + ('FL', 'FR', 'RL', 'RR')[self.leg]

    def _stance(self, tick):
        h = _ease(tick/32.)
        body = self.origin+h*(self.center-self.origin)
        angles = self.attitude+h*(self.level-self.attitude)
        return Rotation.from_euler('xyz', angles).inv().apply(self.anchors-body)

    def _swing(self, s, tick, dt):
        u = tick/self.swing_ticks
        point = self.lift+_ease((u-.15)/.68)*(self.targets[self.leg]-self.lift)
        point[2] += .023*np.sin(np.pi*min(1., u))**2
        local = s.rot[0].apply(point-s.pos[0]-dt*s.world_velocity[0])
        return local-dt*np.cross(s.omega[0], local)

    def _place(self, s):
        now = self._stance(self.age)
        nxt = self._stance(self.age+1)
        preload = self.preload.copy()
        # The commanded level body and actual tilted body disagree about
        # the floor. Keep previously landed toes registered in world XY
        # when losing load and press down only as far as actual ground.
        free = np.clip((15.-s.loads[0])/10., 0., 1.)
        previous_weight = self.floor_weight
        self.floor_weight = np.maximum(free, self.floor_weight-.20)
        active = self.done.copy()
        if self.leg is not None and self.step >= self.swing_ticks-2:
            active.append(self.leg)
        if active:
            measured = s.rot[0].apply(self.targets-s.pos[0])
            delta = np.clip(measured-now, -.05, .05)
            delta[:, 2] = np.minimum(delta[:, 2], 0.)
            if getattr(self, 'pending_rear_contact', False):
                if __package__:
                    from .go2_gen2_landing_preload import pending_floor_weight, paired_floor_weight
                else:
                    from go2_gen2_landing_preload import pending_floor_weight, paired_floor_weight
                blend = paired_floor_weight if self.pending_rear_contact == "pair" else pending_floor_weight
                self.floor_weight = blend(self, previous_weight, self.floor_weight, delta)
            if getattr(self, "gen2_floor_reach", False):
                if __package__:
                    from .go2_gen2_floor_reach import floor_reach
                else:
                    from go2_gen2_floor_reach import floor_reach
                delta = floor_reach(self, s, now, measured, delta)
            adjust = self.floor_weight[active, None]*delta[active]
            if len(self.done) == 4 and self.phase == 'settle' and getattr(self, 'floor_return', None) is not None:
                adjust = self.floor_return.apply(s,adjust)
            now[active] += adjust
            nxt[active] += adjust
        if self.leg is not None:
            i = self.leg
            swing = _ease(self.step/2.)*_ease((self.swing_ticks-self.step)/2.)
            now[i] += swing*(self._swing(s, self.step, 0.)-now[i])
            nxt[i] += swing*(self._swing(s, self.step+1, .01)-nxt[i])
            # The PD deflection of a loaded leg is inappropriate in the air.
            # Increase the opposite diagonal's preload during the transfer.
            preload[i] *= 1.-swing
            preload[3-i] *= 1.-.55*swing
            preload[[i ^ 1, i ^ 2]] *= 1.+.62*swing
        q = leg_angles(now)
        rate = np.clip((leg_angles(nxt)-q)*100., -9., 9.)
        goal = self.stand+(q-self.zero)+(preload-self.preload)+self.kd/self.kp*rate
        return self.start+_ease(self.age/6.)*(goal-self.start)

    def command(self, s, tau):
        if self.age < 0:
            if np.count_nonzero(s.loads[0] > 5.) < 3:
                return None
            self._begin(s, tau)
        self.age += 1
        if self.hold:
            if np.min(s.loads) <= 5.:
                self.fault = 'unloaded_stand'
            return self.stand.ravel().copy()
        self._advance(s)
        if self.hold:
            return self.stand.ravel().copy()
        if (self.leg is not None and self.landing_loads is not None
                and not self.landing_loads.allow(self.done, self.leg, self.step)):
            # No swing has begun. Keep all four world anchors and the
            # normal floor correction, then choose again on a new sample.
            self.leg = None
            self.phase = 'transfer'
        return self._place(s).ravel()
