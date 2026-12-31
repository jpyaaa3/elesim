"""Rank existing single-foot transitions using the delivered support polygon."""
import numpy as np

if __package__:
    from .go2_compound_finish import LoadedFinish
else:
    from go2_compound_finish import LoadedFinish


def margins(feet, origin, velocity):
    """Signed edge clearance of a linear-pendulum capture point, in metres."""
    xy = np.asarray(feet, dtype=float)
    height = float(origin[2]-np.median(xy[:,2]))
    if not .15 <= height <= .55:
        return np.full(4, -np.inf)
    capture = np.asarray(origin[:2]) + np.asarray(velocity[:2])*np.sqrt(height/9.81)
    out = np.full(4,-np.inf)
    for leg in range(4):
        support = np.delete(xy[:,:2], leg, axis=0)
        edges = np.roll(support,1,axis=0)-support
        length = np.linalg.norm(edges,axis=1)
        if np.min(length) < 1.e-6:
            continue
        normal = edges[:,::-1]*[-1.,1.]/length[:,None]
        inward = np.sum(normal*(support.mean(axis=0)-support),axis=1)
        if np.min(abs(inward)) < 1.e-6:
            continue
        out[leg] = np.min(np.sum(normal*(capture-support),axis=1)*np.sign(inward))
    return out


def select(leg, completed, load, clearance, height):
    """Veto a high-risk diagonal preference only with a supported alternative."""
    if (len(completed)!=1 or leg in completed or not np.isfinite(clearance).all()
            or not np.isfinite(load).all() or not np.all(load>5.)
            or clearance[leg] >= -height*np.tan(np.deg2rad(10.))):
        return leg
    candidates = [i for i in range(4) if i not in completed and
                  clearance[i] > 0. and load[i] < load[leg]]
    if not candidates:
        return leg
    best = max(clearance[i] for i in candidates)
    winners = [i for i in candidates if best-clearance[i] < 1.e-6]
    return winners[0] if len(winners)==1 else leg


class TripodOrder(LoadedFinish):
    def __init__(self, ref, stand, enabled):
        super().__init__(ref,stand)
        self.enabled = enabled
        self.order_log = []

    def _advance(self, s):
        super()._advance(s)
        if self.leg is None or self.step != 0 or len(self.done) != 1:
            return
        feet, origin = s.feet[0], s.pos[0]
        clearance = margins(feet,origin,s.world_velocity[0])
        height = float(origin[2]-np.median(feet[:,2]))
        proposal = select(self.leg,self.done,s.loads[0],clearance,height)
        self.order_log.append([self.age,self.done[0],self.leg,proposal,height,
                               *clearance,*s.loads[0]])
        if self.enabled and self.leg != proposal:
            self.leg = proposal
            self.swing_ticks = self.front_ticks if self.leg < 2 else 12
            self.lift = feet[self.leg].copy()
            self.phase = 'place_' + ('FL','FR','RL','RR')[self.leg]
        # LoadedFinish.command still requires fresh contact readings on both
        # selection and first swing before making a nonzero toe movement.
