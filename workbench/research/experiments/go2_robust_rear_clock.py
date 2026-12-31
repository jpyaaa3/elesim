"""Study an earlier touchdown of the first hind leg under delayed observation."""
import numpy as np

if __package__:
    from .go2_repair_finish import RepairFinish, _ease
else:
    from go2_repair_finish import RepairFinish, _ease


def descent(tick, ticks):
    # Shift just the vertical descent. The top, ground height, horizontal
    # registration, servo duration and contact qualification are unchanged.
    if tick <= ticks / 2 or tick >= ticks:
        return 0.
    u = (tick-ticks/2)/(ticks/2-1.)
    shifted = tick+_ease(u)
    return .023*(np.sin(np.pi*shifted/ticks)**2-np.sin(np.pi*tick/ticks)**2)


class RearClock(RepairFinish):
    advance = False

    def _place(self, s):
        if self.done or self.leg not in (2,3) or self.step==0:
            self.advance = False
        elif self.step == self.swing_ticks//2:
            sensor = self.landing_loads
            self.advance = sensor is not None and sensor.k-sensor.stamp==2
        if self.leg is not None and s.loads[0,self.leg] > 5.:
            self.advance = False
        return super()._place(s)

    def _swing(self,s,tick,dt):
        point=super()._swing(s,tick,dt)
        if not self.advance:
            return point
        delta=s.rot[0].apply([0.,0.,descent(tick,self.swing_ticks)])
        return point+delta-dt*np.cross(s.omega[0],delta)
