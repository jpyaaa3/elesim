"""Experimental four-support damping. Kept outside the policy and the Stand test."""
import numpy as np
from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER

if __package__:
    from .go2_gen2_rebound import Rebound,wrench
    from .go2_repair_finish import _reaction_torque
else:
    from go2_gen2_rebound import Rebound,wrench
    from go2_repair_finish import _reaction_torque


class Terminal:
    def __init__(self, variant=True):
        if variant is not True and variant!="angular135":
            raise ValueError("unknown damping registration")
        self.angular_gain = 1.35 if variant=="angular135" else 1.
        self.observer=Rebound()
        self.trace=[]

    def apply(self,k,phase,s,kp,goal):
        # Position targets are leg-major. The recorded omega is body-local,
        # whereas linear speed and contact locations are in world axes.
        loads=s.loads[0]
        decision=self.observer.observe(phase,loads,s.world_velocity[0],s.omega[0])
        mode=-1
        force=np.zeros((4,3))
        delta=np.zeros(12)
        if decision is not None:
            mode,rate=decision
            pose=s.rot[0]
            arms=pose.apply(s.feet[0]-s.pos[0])
            force=wrench(arms,loads,mode,pose.apply(rate) if mode==1 else self.angular_gain*rate)
            q=s.q[0,LEG_ORDER].reshape(4,3)
            delta=(_reaction_torque(q,force)/kp).ravel()
            scale=min(1.,.005/max(1.e-12,abs(delta).max()))
            force*=scale
            delta*=scale
        self.trace.append(np.r_[k,mode,self.observer.age,force.ravel(),delta,goal])
        return goal+delta if delta.any() else goal


    def export(self):
        return np.asarray(self.trace).reshape(-1,39)
