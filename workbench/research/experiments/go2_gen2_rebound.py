"""Causal four-support rebound observer. The Stand verdict is never an input."""
import numpy as np


class Rebound:
    def __init__(self):
        self.previous = None
        self.pending = self.kind = None
        self.age = 0

    def observe(self, phase, loads, velocity, gyro):
        """Return a predicted rate for at most 16 ticks after one confirmed event."""
        motion = np.stack([gyro,velocity]).astype(float)
        if motion.shape!=(2,3) or np.shape(loads)!=(4,) or not (
                np.isfinite(motion).all() and np.isfinite(loads).all()):
            raise ValueError("invalid feedback")
        old,self.previous = self.previous,motion
        if phase not in ("settle","hold"):
            self.pending = self.kind = None
            self.age = 0
            return None
        if old is None or min(loads)<=5:
            self.pending = None
            if self.kind is not None:
                self.age=16
            return None
        forecast = motion + 2.*(motion-old)
        speed = np.linalg.norm(motion,axis=1)
        if self.kind is None:
            alarm = None
            # Near-stand is an approach region. Waiting for both speeds to
            # meet the verdict first misses the initial rebound.
            if speed[0]<.10 and speed[1]<.025:
                for j,limit in enumerate((.08,.02)):
                    # Reject an impact that reversed the complete vector in one tick.
                    if speed[j]<limit and old[j]@motion[j]>0 and np.linalg.norm(forecast[j])>=limit:
                        alarm=j
                        break
            if alarm is not None and alarm==self.pending:
                self.kind=alarm
            self.pending=alarm
        if self.kind is None or self.age>=16:
            return None
        self.age+=1
        # Do not drive in the direction opposite to the current measured vector.
        i=self.kind
        rate=forecast[i]
        if rate@motion[i]<=0:
            return None
        rate=rate*min(1.,speed[i]/max(1e-10,np.linalg.norm(rate)))
        return i,rate*min(1.,(16-self.age)/8.)


def wrench(arms, loads, kind, rate):
    """Foot-on-ground forces in the body frame, around the measured base origin."""
    f=np.zeros(6)
    if kind==0:
        f[3:]=np.array([5.,16.,20.])*rate
    elif kind==1:
        f[:3]=100.*rate
    else:
        raise ValueError("unknown rebound mode")
    transform=np.vstack((np.tile(np.eye(3),(1,4)),np.cross(arms[:,None,:],np.eye(3)).reshape(12,3).T))
    weights=np.repeat(np.maximum(np.asarray(loads)-5.,0.),3)
    if not weights.all():
        return np.zeros((4,3))
    dual=transform.T*weights[:,None]
    gram=transform@dual
    if np.linalg.cond(gram)>1e5:
        return np.zeros((4,3))
    raw=(dual@np.linalg.solve(gram,f)).reshape(4,3)
    return raw*min(1.,float(np.min(.08*weights[::3]/np.maximum(1.e-12,np.linalg.norm(raw,axis=1)))))
