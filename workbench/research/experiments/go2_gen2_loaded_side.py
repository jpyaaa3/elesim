"""Experimental second placement on lateral stops only. Preserve contact gates."""
import numpy as np

if __package__:
    from .go2_compound_finish import LoadedFinish
    from .go2_robust_tripod_order import margins
else:
    from go2_compound_finish import LoadedFinish
    from go2_robust_tripod_order import margins


def second(first, proposed, loads, span, clearance, roll, omega):
    # The first rear contact has just landed and may rebound. Preserve the
    # downhill front contact if it carries more than both older peers combined.
    if first < 2 or proposed != 3-first or not np.all(loads > 5.):
        return proposed
    if not np.isfinite(np.r_[loads,span,clearance,roll,omega]).all():
        return proposed
    side = 1 if proposed==0 else -1
    rear = first ^ 1
    if (side*roll < 0 and side*omega < 0 and loads[proposed] > loads[rear]+loads[proposed^1]
            and span[rear] > span[proposed] and clearance[rear] > clearance[proposed]):
        return rear
    return proposed


class LoadedSide(LoadedFinish):
    def _advance(self,s):
        super()._advance(s)
        if len(self.done)!=1 or self.leg is None or self.step:
            return
        feet=s.feet[0]
        span=np.linalg.norm(self.targets[:,:2]-feet[:,:2],axis=1)
        clearance=margins(feet,s.pos[0],s.world_velocity[0])
        leg=second(self.done[0],self.leg,s.loads[0],span,clearance,s.rpy[0,0],s.omega[0,0])
        if leg!=self.leg:
            self.leg=leg
            self.lift=feet[leg].copy()
            self.swing_ticks=12
            self.phase=("place_RL","place_RR")[leg-2]
