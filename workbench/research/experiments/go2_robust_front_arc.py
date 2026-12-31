"""Public development only. Factor first forefoot clearance and end blending."""
import numpy as np

if __package__:
    from .go2_compound_finish import LoadedFinish
else:
    from go2_compound_finish import LoadedFinish

MODES = ('arc','anchor','both')


def outward(leg, lift, target, yaw):
    if leg not in (0,1):
        raise ValueError('not a forefoot')
    return float((target[:2]-lift[:2]) @ np.array([-np.sin(yaw),np.cos(yaw)])*(1-2*leg))


def bump(distance, tick, ticks):
    # Same endpoint, tangent, takeoff and scheduled landing time.
    u = tick/ticks
    if u<=0 or u>=1:
        return 0.
    return min(.008, max(0., (distance-.10)*.16))*np.sin(np.pi*u)**2


class FrontArc(LoadedFinish):
    def __init__(self, ref, stand, mode):
        super().__init__(ref, stand)
        if mode not in MODES:
            raise ValueError('unknown front study')
        self.mode=mode
        self.front_log=[]
        self.arc=False
        self.air=False
        self.returned=False

    def _place(self,s):
        i=self.leg
        self.arc=False
        if i in (0,1) and not any(j<2 for j in self.done):
            if self.step==0:
                self.distance=outward(i,self.lift,self.targets[i],self.level[2])
                self.air=self.returned=False
            if s.loads[0,i]<=5.:
                self.air=True
            elif self.air:
                self.returned=True
            self.arc=self.mode!='anchor' and self.distance>.10 and not self.returned
            align=(self.mode!='arc' and self.distance>.10 and self.step==self.swing_ticks-1)
            if align:
                # Only change the point used by the falling blend. Actual
                # contact, two fresh load samples and the veto still govern done.
                self.anchors[i]=self.targets[i]
            self.front_log.append([self.age,i,self.step,self.swing_ticks,self.distance,
                                   self.arc,align,self.returned])
        return super()._place(s)

    def _swing(self,s,tick,dt):
        target=super()._swing(s,tick,dt)
        if not self.arc:
            return target
        dz=bump(self.distance,tick,self.swing_ticks)
        delta=s.rot[0].apply([0.,0.,dz])
        return target+delta-dt*np.cross(s.omega[0],delta)
