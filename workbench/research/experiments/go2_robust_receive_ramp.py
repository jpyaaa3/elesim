"""A bounded early ramp for a loaded trailing diagonal during late touchdown."""
import numpy as np


class ReceiveRamp:
    """Uses delivered sensor data. Does not admit a swing or alter a force limit."""

    def __init__(self, sample, finish, stamp):
        self.observe_stamp = stamp
        self.wait = 0
        self.receiver = None
        self.delay = None
        self.trace = []
        self.limit = finish.swing_window
        self.power = finish.power
        if not (0 < self.limit <= 6 and finish.verify_departure):
            raise ValueError("Unbounded transfer")
        if finish.departing is not None:
            return
        yaw = sample.rpy[0,2]
        axis = np.array([np.cos(yaw),np.sin(yaw)])
        displacement = (sample.feet[0,:,:2]-sample.pos[0,:2])@axis - finish.ref["feet"][:,0]
        i = int(np.argmin(displacement[:2]))
        trailing, next_pair = [i,3-i], [i^1,2+i]
        loads = sample.loads[0]
        if (sample.world_velocity[0,:2]@axis >= .5 and
                displacement[trailing].max() < 0 < displacement[next_pair].min()
                and loads[trailing].min() > 5. and loads[trailing].sum() >= .4*loads.sum()
                and loads[next_pair].min() <= 5.):
            self.receiver = next_pair

    def step(self, age, sample, stamp, default):
        if age != len(self.trace) or stamp < self.observe_stamp:
            raise ValueError("Out of order release observation")
        if self.receiver is None:
            ratio = default
        else:
            if self.delay is None and age and stamp > self.observe_stamp:
                f = sample.loads[0]
                if f[self.receiver].min() > 5. and f[self.receiver].sum() >= .4*f.sum():
                    self.delay = age
            if self.delay is None and age >= self.limit:
                self.delay = self.limit
            # Slow down immediately. Match the speed at the splice and retain
            # the original 240 ms deadline even if no fresh contact arrives.
            self.wait = age if self.delay is None else self.delay
            left = 24-self.wait
            ratio = (left/24.) * (max(0.,24-age)/left)**max(1.,self.power*left/24.)
        self.observe_stamp = stamp
        if not 0 <= ratio <= 1 or (age and ratio > self.trace[-1][-1]+1.e-12):
            raise ValueError("Non-monotone braking request")
        self.trace.append([age,stamp,int(self.receiver is not None),self.wait,default,ratio])
        return ratio
