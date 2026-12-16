"""Slow measured-feedback progress along an already certified joint segment."""
import numpy as np


def stationary_arm_fractions(count, dt, *, duration_scale=2., max_ramp_s=.5):
    """Retain the certified joint segment and limit its cruise rate and acceleration."""
    cruise_duration = duration_scale * count * dt
    ramp = min(max_ramp_s, cruise_duration)
    end = cruise_duration + ramp
    t = np.linspace(0., end, int(np.ceil(end / dt)) + 1)
    distance = np.where(t < ramp, t*t/(2*ramp),
                        np.where(t <= cruise_duration, t-ramp/2,
                                 cruise_duration-(end-t)**2/(2*ramp)))
    return distance / cruise_duration


class JointApproach:
    rates=np.array([.005,.04,.04,.04])
    return_rates=np.array([.005,.12,.12,.12])
    tolerance=np.array([.001,.015,.015,.015])

    def __init__(self,start,goal,*,tolerance=None,rates=None):
        self.start=np.array(start,dtype=float,copy=True)
        self.goal=np.array(goal,dtype=float,copy=True)
        if (self.start.shape!=(4,) or self.goal.shape!=(4,)
                or not np.isfinite([self.start,self.goal]).all()):
            raise ValueError('invalid arm approach endpoints')
        self.tolerance=np.array(self.tolerance if tolerance is None else tolerance,float,copy=True)
        if self.tolerance.shape!=(4,) or not np.isfinite(self.tolerance).all() or np.any(self.tolerance<=0):
            raise ValueError('invalid arm approach tolerance')
        self.delta=self.goal-self.start
        rates=np.asarray(self.rates if rates is None else rates,float)
        if rates.shape!=(4,) or not np.isfinite(rates).all() or np.any(rates<=0):
            raise ValueError('invalid arm approach rates')
        self.duration=max(.1,float(np.max(abs(self.delta)/rates)))
        self.fraction=0.;self.command=self.start.copy()

    def linear_velocity_reference(self):
        """Velocity at the current position target, tapered at both ends."""
        advanced = abs(self.command[0] - self.start[0])
        remaining = abs(self.goal[0] - self.command[0])
        ramp = min(1., advanced / self.tolerance[0], remaining / self.tolerance[0])
        return float(self.delta[0] / self.duration * ramp)

    def step(self,actual,dt):
        actual=np.asarray(actual,float)
        if actual.shape!=(4,) or not np.isfinite(actual).all() or not np.isfinite(dt) or not 0<=dt<=.1:
            raise ValueError('invalid arm approach feedback/time')
        if np.any(abs(actual-self.command)>self.tolerance+1e-12):
            raise RuntimeError('arm did not follow approach')
        fraction=min(1.,self.fraction+dt/self.duration)
        active=abs(self.delta)>1e-12
        if np.any(active):
            # Keep headroom inside the existing certificate's tracking tube.
            # A dropped/delayed command slows progress; it cannot accumulate
            # into a growing lead over the measured arm.
            limit=actual+np.sign(self.delta)*(.8*self.tolerance)
            cap=float(np.min((limit-self.start)[active]/self.delta[active]))
            fraction=max(self.fraction,min(fraction,cap))
        self.fraction=fraction
        self.command=self.start+self.delta*fraction
        return self.command.copy()
