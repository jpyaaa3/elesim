"""Assist a free rear foot that is trailing the descending diagonal forefoot.

The flight correction uses world height and measured contacts. Existing
trajectory feedback and the normal bounded motor write remain in the loop.
"""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_repair_home_landing import leg_jacobians
else:
    from go2_repair_home_landing import leg_jacobians


class RearReceipt:
    def __init__(self, limit_mm, lanes, *, predict_tilt=False):
        if not 0 <= limit_mm <= 80:
            raise ValueError('invalid descent limit in mm')
        self.limit = .001*limit_mm
        self.rear = np.full(lanes, -1, int)
        self.touch = np.zeros(lanes, bool)
        self.stroke = np.zeros(lanes)
        self.offset = np.zeros((lanes,12))
        self.predict_tilt = predict_tilt
        self.last_tilt = None
        self.veto = np.zeros(lanes, bool)
        self.history = []

    def check_tilt(self, body):
        """Predict until the current IK deviation can be unwound, plus one tick."""
        rot = Rotation.from_quat(body[:,[4,5,6,3]]).as_matrix()
        tilt = np.column_stack((np.arctan2(rot[:,2,1],rot[:,2,2]),
                                np.arcsin(np.clip(-rot[:,2,0],-1.,1.))))
        if self.last_tilt is not None:
            steps = 1.+np.ceil(abs(self.offset).max(1)/.055)
            estimate = tilt+steps[:,None]*(tilt-self.last_tilt)
            # The normal Home envelope still observes every measured state.
            self.veto |= np.maximum(abs(estimate),abs(tilt)).max(1) >= .22
        self.last_tilt = tilt

    def adjust(self, age, q, feet, load, body):
        z = feet[:, :, 2]
        index = np.arange(len(q))
        high = 2 + z[:, 2:].argmax(1)
        # At the first handover the low rear leg still carries the outgoing
        # diagonal. The other rear leg can be high above its descending mate.
        begins = ((self.rear < 0) & (age >= .28) & (age < .46)
                  & (load[index, high] <= 1.) & (load[index, 5-high] > 5.)
                  & (z[index, high]-z[index, 3-high] > .04))
        self.rear[begins] = high[begins]
        started = self.rear >= 0
        foot = np.maximum(self.rear, 2)
        gap = z[index, foot]-z[index, 3-foot]
        if self.predict_tilt and (age <= .62).any():
            self.check_tilt(body)
        self.touch |= started & ((load[index, foot] > 1.) | (age >= .62) | self.veto)
        active = started & ~self.touch
        # Keep 20 mm manoeuvring clearance. Descent follows a shortening
        # envelope, avoiding a late jump up as the diagonal touches down.
        wanted = np.clip(gap-.02, 0., self.limit)*active
        self.stroke += np.clip(wanted-self.stroke, -.002, .005)
        desired = np.zeros_like(self.offset)
        for i in np.flatnonzero(active & (self.stroke > 0.)):
            rot = Rotation.from_quat(body[i, [4,5,6,3]]).as_matrix()
            j = leg_jacobians(q[i])[foot[i]]
            dz = -self.stroke[i]*rot[2]
            step = j.T @ np.linalg.solve(j @ j.T+.002*np.eye(3), dz)
            desired[i,foot[i]::4] = np.clip(step,-.40,.40)
        # Fade out the IK change at contact. No new force is applied to a
        # loaded toe, and later swings stay under the original controller.
        slew = np.where(self.touch, .055, .033)[:,None]
        self.offset += np.clip(desired-self.offset, -slew, slew)
        self.history.append(np.column_stack((age,self.rear,gap,active,self.stroke,self.veto,self.offset)))
        return self.offset.copy()


def receive(trajectory, control, args):
    goal, active, hold = trajectory(*args)
    age, q, _, _, feet, load, body = args[:7]
    delta = control.adjust(age, q, feet, load, body)
    delta[~active | hold] = 0.
    return goal+delta, active, hold


class ReceiptTrajectory:
    def __init__(self, trajectory, limit_mm):
        self.trajectory = trajectory
        self.start = trajectory.start
        self.control = RearReceipt(limit_mm,1,predict_tilt=True)

    @property
    def history(self):
        history = self.control.history
        return np.array(history)[:,0] if history else np.empty((0,18))

    def goals(self,*args):
        return receive(self.trajectory.goals,self.control,args)
