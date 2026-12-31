"""Move the incoming forefoot ahead in flight, keeping the W support checks."""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_foothold import (FootholdRegression, SIDE, feet_of, hip_radius,
                                      horizontal, joints_of, project)
else:
    from go2_robust_foothold import (FootholdRegression, SIDE, feet_of, hip_radius,
                                     horizontal, joints_of, project)


LEAD = {'short': .20, 'long': .24}
FIELDS = ('age', 'foot', 'contact', 'anchor_x', 'anchor_y', 'path_x', 'path_y',
          'feed_x', 'feed_y', 'base_x', 'base_y', 'base_z', 'hip_x', 'hip_y',
          'hip_z', 'radius', 'ik_x', 'ik_y', 'ik_z', 'blend', 'entry')


def limited(target, q, dq, kp, kd):
    lower = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
    upper = np.clip(23.5*(1.-dq/30.), 0., 23.5)
    torque = np.clip(kp*(target-q)-kd*dq, lower, upper)
    return q+(torque+kd*dq)/kp


class FrontLead:
    def __init__(self, role, bounds, kp, kd):
        self.duration = LEAD[role]
        self.bounds = bounds
        self.kp, self.kd = kp, kd
        self.contact = False
        self.ready = None
        self.previous_offset = np.zeros(3)
        self.log, self.commands = [], []

    def adjust(self, age, q, dq, feet, load, body, heading, native, front, approved):
        i = front
        r = Rotation.from_quat(body[[4, 5, 6, 3]]).as_matrix()
        hip = body[:3]+r@[.1934, .0465*SIDE[i], 0.]
        bounded = limited(native, q, dq, self.kp, self.kd)
        base = body[:3]+r@feet_of(bounded)[i]
        lag = self.kd[i]/self.kp[i]
        if not self.log:
            self.start = age
            self.prev = r
            self.origin = feet[i, :2].copy()
            self.velocity = (base[:2]-self.origin)/lag+body[7:9]
            axis = np.array([np.cos(heading), np.sin(heading)])
            # Leave the lateral landing line at the observed swing track.
            along = (hip[:2]-self.origin)@axis+self.duration*(axis@body[7:9])
            self.anchor = self.origin+along*axis
            self.radius = hip_radius(self.bounds[1, 8+i])
        if not self.contact and load[i] > 1.:
            self.contact = True
            self.anchor = feet[i, :2].copy()
        if self.contact:
            path, speed = self.anchor, np.zeros(2)
        else:
            path, speed = horizontal(age-self.start, self.origin, self.velocity, self.anchor)
        frame = body[7:9]+((r-self.prev)@feet_of(q)[i])[:2]*100
        self.prev = r
        feed = lag*(speed-frame)
        # Approval is still the original simultaneous two-foot observation.
        if self.ready is None and approved:
            self.ready = age
        u = 0. if self.ready is None else np.clip((age-self.ready)/.12, 0., 1.)
        blend = u*u*(3.-2.*u)
        # Blend out of the table over the existing two-step approach. Full
        # derivative feed at the beginning would advance the leg prematurely.
        v = np.clip((age-self.start)/.18, 0., 1.)
        entry = v*v*(3.-2.*v)
        command = native.copy()
        target = base
        if self.log and blend < 1.:
            xy = base[:2]+entry*(path+feed-base[:2]) if not self.contact else path+feed
            target = project(hip, np.r_[xy, base[2]], self.radius, self.contact)
            local = feet_of(q)
            local[i] = r.T@(target-body[:3])
            trial = joints_of(local)
            lo, hi = self.bounds[:, i::4]
            if trial is None or not np.all((trial[i::4] >= lo) & (trial[i::4] <= hi)):
                raise ValueError('front placement outside joint envelope')
            # Bound the forefoot correction even when the contact sample
            # resets the proposed footprint to a different world position.
            home = bounded[i::4]
            offset = (1.-blend)*(trial[i::4]-home)
            step = np.clip(offset-self.previous_offset, -.02, .02)
            residual = np.clip(self.previous_offset+step, -.22*(1.-u), .22*(1.-u))
            command[i::4] = np.clip(home+residual, lo, hi)
            actual = limited(command, q, dq, self.kp, self.kd)
            self.previous_offset = actual[i::4]-home
        self.log.append(np.r_[age, i, self.contact, self.anchor, path, feed,
                              base, hip, self.radius, target, blend, entry])
        self.commands.append(command)
        return command

    def export(self):
        return dict(r_front_fields=np.array(FIELDS), r_front=np.asarray(self.log),
                    r_front_goal=np.asarray(self.commands))


class FrontTrajectory:
    def __init__(self, trajectory, role):
        self.start = trajectory.start
        self.trajectory = trajectory
        floor = trajectory.floor.control
        self.lead = FrontLead(role, floor.bounds, floor.kp, floor.kd)

    def goals(self, *args):
        target, active, hold = self.trajectory.goals(*args)
        age, q, dq, _, feet, load, body, heading = args[:8]
        floor = self.trajectory.floor.control
        chosen = self.lead.adjust(age[0], q[0], dq[0], feet[0], load[0], body[0],
                                  heading[0], target[0], floor.front, floor.ready is not None)
        return chosen[None], active, hold


class FrontRegression(FootholdRegression):
    def __init__(self, case, gait):
        self.probe = case['r_robust_foothold']
        if self.probe != 'guard' and self.probe not in LEAD:
            raise ValueError('unknown W forefoot probe')
        super().__init__(dict(case, r_robust_foothold='guard'), gait)
        self.front = None

    def step(self, k, s):
        super().step(k, s)
        if self.probe != 'guard' and self.catch is not None and self.front is None:
            self.front = FrontTrajectory(self.catch, self.probe)
            self.gait.policy.stand = self.front

    def export(self):
        out = super().export()
        if self.front is not None:
            out.update(self.front.lead.export())
        return out
