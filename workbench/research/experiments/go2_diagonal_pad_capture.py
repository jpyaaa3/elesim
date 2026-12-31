"""Match the approaching pad's horizontal ground velocity before it takes load."""
import numpy as np

from go2_diagonal_feedback_ppo import Rollout



def joint_rate_correction(legs,error,weight,gain,cap):
    """Invert each leg's translational Jacobian with damping at knee extension."""
    gram=legs@legs.transpose(0,1,3,2)+.0016*np.eye(3)
    correction=np.linalg.solve(gram,error[...,None])[...,0]
    change=np.einsum('nfij,nfi,nf->nj',legs,correction,weight)
    return np.clip(gain[:,None]*change,-cap[:,None],cap[:,None])


class PadCapture(Rollout):
    def __init__(self,reference,impulse,settings):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        self.anchor=np.zeros((len(goal),4,2))
        self.contact=np.zeros((len(goal),4),bool)
        self.pad_rate=np.zeros((len(goal),4,3))
        self.last_time=np.full(len(goal),-np.inf)

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        ids=lanes[(self.settings[lanes,0]>0)&self.impulse.enabled[lanes]&(t[lanes]<.25)]
        if not len(ids):
            return tau
        feet=self.log['feet'][-1][ids]
        loaded=self.log['load'][-1][ids]>1.
        reset=~self.contact[ids]|~loaded
        self.anchor[ids]=np.where(reset[:,:,None],feet[:,:,:2],self.anchor[ids])
        self.contact[ids]=loaded
        jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:3].cpu().numpy()
                      for foot in plant.feet],axis=1)
        rates=plant.robot.get_dofs_velocity(envs_idx=ids).cpu().numpy()
        speed=(jac@rates[:,None,:,None])[...,0]
        gain,lead,cap=self.settings[ids].T
        horizon=np.maximum(0.,feet[:,:,2]-.022)/np.maximum(.05,-speed[:,:,2])
        approaching=(speed[:,:,2]<-.04)&(horizon<lead[:,None])
        flight_weight=np.clip(1.-horizon/lead[:,None],0.,1.)
        weight=np.where(loaded,1.,approaching*flight_weight)
        # Keep swing height under the gait controller while decelerating in XY.
        # Extrapolate measured acceleration only over one 10 ms control sample.
        contiguous=np.isclose(t[ids]-self.last_time[ids],.01)
        estimate=np.clip(speed-self.pad_rate[ids],-.35,.35)*contiguous[:,None,None]
        self.last_time[ids]=t[ids]
        self.pad_rate[ids]=speed
        error=np.zeros_like(speed)
        error[:,:,:2]=-speed[:,:,:2]-.45*estimate[:,:,:2]-28.*(feet[:,:,:2]-self.anchor[ids])
        legs=jac[:,:,:,plant.legs]
        delta=joint_rate_correction(legs,error,weight,gain,cap)
        out=tau.copy()
        out[ids]+=delta*np.clip((.25-t[ids])/.05,0.,1.)[:,None]
        return out
