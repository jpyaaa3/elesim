"""Stabilize the final unloading support before a diagonal touches down.

The controller acts through the existing loaded position servo only. No
additional writes, body forces, changes to contact parameters or resets.
"""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_repair_home_landing import leg_jacobians
else:
    from go2_repair_home_landing import leg_jacobians


class LastContact:
    """Apply a bounded downward force to the only remaining loaded toe."""

    def __init__(self, limit, lanes):
        if not 0 <= limit <= 24:
            raise ValueError("limit is measured in N")
        self.limit = limit
        self.bearing = np.zeros((lanes,4), int)
        self.floor = np.full(lanes, np.nan)
        self.source = np.full(lanes, -1, int)
        self.active = np.zeros(lanes, bool)
        self.done = np.zeros(lanes, bool)
        self.force = np.zeros(lanes)
        self.history = []

    def effort(self, age, q, feet, load, body):
        m = len(q)
        idx = np.arange(m)
        loaded = load > 5.
        self.bearing = np.where(loaded, self.bearing+1, 0)
        primary = np.argmax(load, axis=1)
        begin = (~self.done & ~self.active & (loaded.sum(1) == 1)
                 & (self.bearing[idx, primary] >= 2) & (age >= .42) & (age < .65))
        self.source[begin] = primary[begin]
        self.floor[begin] = feet[idx, primary, 2][begin]
        self.active |= begin
        held = np.maximum(0,self.source)
        others = np.arange(4)[None] != held[:,None]
        received = ((self.bearing >= 2) & others & (load >= 10.)).any(1)
        # A foot further than 10 mm from the checked floor is already swinging.
        # Do not chase it or extend support into the next landing.
        released = self.active & (received | (age >= .68) | (feet[idx,held,2]-self.floor > .01))
        self.done |= released
        self.active &= ~released
        ratio = np.clip((140.-load.sum(1))/105., 0., 1.)
        request = self.limit*ratio*self.active
        self.force += np.clip(request-self.force, -self.limit*.5, self.limit*.5)
        torque = np.zeros_like(q, dtype=float)
        for i in np.flatnonzero(self.force > 1.e-7):
            # J maps the three joint rates of this foot to body-frame velocity.
            # Rotate world down into the measured trunk frame before J^T.
            unit = Rotation.from_quat(body[i, [4,5,6,3]]).as_matrix()[2]
            jac = leg_jacobians(q[i])[held[i]]
            torque[i, held[i]::4] = -self.force[i]*(unit@jac)
        self.history.append(np.stack((age, self.source, self.active, self.force),axis=1))
        return torque


def correction(trajectory, control, args):
    goal, active, hold = trajectory(*args)
    age, q, _, _, feet, load, body = args[:7]
    change = control.effort(age, q, feet, load, body)
    change[~active | hold] = 0.
    return goal, change, active, hold


class LastContactTrajectory:
    def __init__(self, trajectory, limit):
        self.trajectory = trajectory
        self.start = trajectory.start
        self.contact = LastContact(limit, 1)

    @property
    def history(self):
        return np.array(self.contact.history)[:,0] if self.contact.history else np.empty((0,4))

    def goals(self, *args):
        base = self.trajectory
        goal, change, active, hold = correction(base.goals, self.contact, args)
        return goal + change/base.ref["kp"], active, hold
