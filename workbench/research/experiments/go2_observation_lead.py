"""Forecast one stale sensor interval in the policy and landing geometry only."""
from collections import deque
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation


class StampedSensor:
    """Timestamp the raw sample at arrival and carry it through the same FIFO."""
    def __init__(self, sensor):
        self.sensor = sensor
        self.stamps = deque(maxlen=sensor.history.maxlen)

    def observe(self, k, sample):
        delivered = self.sensor.observe(k, sample)
        self.stamps.append(k)
        return delivered

    @property
    def capture_tick(self):
        return self.stamps[0]

    @property
    def noise(self):
        return self.sensor.noise

    @property
    def tick(self):
        return self.sensor.tick

    @property
    def delay(self):
        return self.sensor.delay


def propagate(s):
    """Integrated body twist and joint velocity. Contacts and velocities stay measured."""
    turn = Rotation.from_rotvec(.01*s.omega)
    return replace(s, pos=s.pos+.01*s.world_velocity, rot=turn.inv()*s.rot,
                   q=s.q+np.clip(.01*s.dq, -.10, .10))


class LeadGeometry:
    """Override just the geometric placement. Keep support and release logic measured."""
    projection = None

    def _begin(self, s, tau):
        super()._begin(self.projection if self.projection is not None else s, tau)

    def _place(self, s):
        return super()._place(self.projection if self.projection is not None else s)


def placement_classes(loaded, repair):
    class LeadLoaded(LeadGeometry, loaded):
        pass

    class LeadRepair(LeadGeometry, repair):
        pass

    return LeadLoaded, LeadRepair


class ObservationLead:
    def __init__(self, mode):
        if mode not in ('landing', 'both', 'actor', 'brace'):
            raise ValueError('Unknown observation lead profile')
        self.actor = mode != 'landing'
        self.geometry = mode != 'actor'
        self.brace = mode == 'brace'
        self.support = []
        self.records = []

    def estimate(self, k, stamp, measured, release):
        if k != len(self.records) or not 0 <= k-stamp <= 2:
            raise ValueError('Unregistered sensor clock')
        advance = k-stamp == 2 and (self.actor or k >= release+24)
        s = propagate(measured) if advance else measured
        self.records.append(np.concatenate(([k,stamp,float(advance)],s.pos[0],s.rpy[0],s.q[0])))
        if self.brace:
            self.support.append([k, -1, measured.rpy[0, 0], measured.omega[0, 0], -1, 0.])
        return s

    def restore(self, finish, goal):
        """Restore part of a planted corner's preload when rolling toward it."""
        if not self.brace or finish.leg is None or finish.fault:
            return goal
        row = self.support[-1]
        toe = 3-finish.leg
        row[1], row[4] = finish.leg, toe
        # During swing the parent multiplies this preload by 1 - .55*swing.
        # Use the delivered roll, with half a swing of angular lead. Positive
        # roll lowers the right side. The parent's lift gate still owns timing.
        side = -1. if toe % 2 == 0 else 1.
        lean = side*(row[2]+.06*row[3])
        risk = np.clip((lean-.08)/.06, 0., 1.)
        # Three ticks to/from zero, including early or late ground contact.
        time = min(finish.step, finish.swing_ticks-finish.step)
        ramp = np.clip(time/3., 0., 1.)
        available = .55*finish.preload[toe]
        previous = self.support[-2] if len(self.support) > 1 else None
        prior = previous[5] if previous and previous[1] == finish.leg else 0.
        cap = min(.03, float(abs(available).max()))
        magnitude = min(ramp*cap, np.clip(risk*cap, prior-.01, prior+.01))
        if magnitude <= 0.:
            return goal
        row[5] = float(magnitude)
        output = goal.copy().reshape(4, 3)
        output[toe] += available*(magnitude/abs(available).max())
        return output.ravel()

    def export(self):
        data = {'lead_trace': np.asarray(self.records)}
        if self.brace:
            data['brace_trace'] = np.asarray(self.support)
        return data
