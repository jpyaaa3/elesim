"""Preserve the loaded low side when an opposite-diagonal swing is proposed."""
import numpy as np
if __package__:
    from .go2_compound_finish import LoadedFinish
else:
    from go2_compound_finish import LoadedFinish


def select(first,leg,roll,loads):
    if first!=3-leg or not np.all(loads>5.):
        return leg
    # The just-landed toe can still rebound. Count only the other two
    # contacts when testing whether the proposed swing is carrying most load.
    side=1 if leg%2==0 else -1
    peers=[leg^1,leg^2]
    if side*roll>=-.06 or loads[leg]<=loads[peers].sum():
        return leg
    return min(peers,key=loads.__getitem__)


class LoadOrder(LoadedFinish):
    def __init__(self,ref,stand):
        super().__init__(ref,stand)
        self.order_log=[]

    def _advance(self,s):
        super()._advance(s)
        if len(self.done)!=1 or self.leg is None or self.step!=0:
            return
        leg=select(self.done[0],self.leg,s.rpy[0,0],s.loads[0])
        self.order_log.append([self.age,self.done[0],self.leg,leg,s.rpy[0,0],*s.loads[0]])
        if leg!=self.leg:
            self.leg=leg
            self.swing_ticks=self.front_ticks if leg<2 else 12
            self.lift=s.feet[0,leg].copy()
            self.phase='place_'+('FL','FR','RL','RR')[leg]
        # Both the step-zero and step-one LandingLoads gates still run.
