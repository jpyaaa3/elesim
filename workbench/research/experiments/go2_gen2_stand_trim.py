"""Offline pitch preload for a measured, stationary four-foot hold."""
import numpy as np
from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
if __package__:
    from .go2_gen2_rebound import wrench
    from .go2_repair_finish import _reaction_torque
else:
    from go2_gen2_rebound import wrench
    from go2_repair_finish import _reaction_torque


class StandTrim:
    """The same feedback law is restarted at each entry into position hold."""

    def __init__(self, ref):
        self.pitch = float(ref["rpy"][1])
        self.kp = ref["kp"][LEG_ORDER].reshape(4,3)
        self.age = 0

    def apply(self, s):
        loads = np.asarray(s.loads[0], dtype=float)
        err = float(s.rpy[0,1]) - self.pitch
        if not np.isfinite(np.r_[err,loads,s.omega[0],s.world_velocity[0]]).all():
            raise ValueError("invalid hold observation")
        if (min(loads)<=5. or np.linalg.norm(s.omega[0])>.15
                or np.linalg.norm(s.world_velocity[0])>.035):
            self.age = 0
            return np.zeros(12)
        self.age = min(20,self.age+1)
        # Foot-on-ground pitch moment. No net force or change in yaw demand.
        excess = np.sign(err)*max(0.,abs(err)-np.deg2rad(.50))
        moment = np.clip(150.*excess,-1.6,1.6)
        if not moment:
            return np.zeros(12)
        arms = s.rot[0].apply(s.feet[0]-s.pos[0])
        force = wrench(arms,loads,0,np.array([0.,moment/16.,0.]))
        q = s.q[0,LEG_ORDER].reshape(4,3)
        delta = (_reaction_torque(q,force)/self.kp).ravel()
        return (self.age/20.)*delta*min(1.,.005/max(1.e-12,abs(delta).max()))


def inputs(s):
    return np.r_[s.pos[0],s.rpy[0],s.loads[0],s.world_velocity[0],s.omega[0],
                 s.q[0],s.feet[0].ravel()]
