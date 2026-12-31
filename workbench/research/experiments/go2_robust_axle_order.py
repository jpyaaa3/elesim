"""Avoid a second consecutive rear lift when the capture point exits support."""
import numpy as np

if __package__:
    from .go2_compound_finish import LoadedFinish
    from .go2_robust_tripod_order import margins
else:
    from go2_compound_finish import LoadedFinish
    from go2_robust_tripod_order import margins


def select(first, leg, loads, clearance):
    if (first<2 or leg!=first^1 or not np.all(loads>5.)
            or not np.isfinite(clearance).all() or clearance[leg]>=0.):
        return leg
    safe=[i for i in (0,1) if clearance[i]>0. and loads[i]<loads[leg]]
    return safe[0] if len(safe)==1 else leg


class AxleOrder(LoadedFinish):
    def __init__(self,ref,stand):
        super().__init__(ref,stand)
        self.order_log=[]

    def _advance(self,s):
        super()._advance(s)
        if len(self.done)!=1 or self.leg is None or self.step:
            return
        clearance=margins(s.feet[0],s.pos[0],s.world_velocity[0])
        j=select(self.done[0],self.leg,s.loads[0],clearance)
        self.order_log.append([self.age,self.done[0],self.leg,j,*s.loads[0],*clearance])
        if j!=self.leg:
            self.leg=j
            self.swing_ticks=self.front_ticks
            self.lift=s.feet[0,j].copy()
            self.phase=('place_FL','place_FR')[j]
        # The zero-weight proposal and first nonzero write remain subject
        # to both original LandingLoads checks.
