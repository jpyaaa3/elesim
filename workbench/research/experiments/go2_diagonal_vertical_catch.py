"""Shape the vertical impulse over the first support exchange with leg torques."""
import numpy as np

from go2_diagonal_feedback_ppo import Rollout


class VerticalCatch(Rollout):
    def __init__(self,reference,impulse,settings):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        self.z0=np.zeros(len(goal))

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        entry=lanes[t[lanes]==0.]
        self.z0[entry]=self.log['pos'][-1][entry,2]
        ids=lanes[(self.settings[lanes,0]!=0)&self.impulse.enabled[lanes]&(t[lanes]<.32)]
        if not len(ids):
            return tau
        height,duration,mass=self.settings[ids].T
        phase=np.minimum(1.,t[ids]/duration)
        # The reference has zero displacement, velocity and acceleration at
        # either endpoint. The final part hands height feedback back to Stand.
        a=np.pi*phase
        sn,cs=np.sin(a),np.cos(a)
        offset=height*sn**4
        rate=height*4*np.pi/duration*sn**3*cs
        accel=height*4*(np.pi/duration)**2*(3*sn**2*cs**2-sn**4)
        pos=self.log['pos'][-1][ids]
        vz=plant.robot.get_vel(envs_idx=ids).cpu().numpy()[:,2]
        fz=mass*(accel+36*(self.z0[ids]+offset-pos[:,2])+4*(rate-vz))
        load=np.maximum(0.,self.log['load'][-1][ids]-1.)
        total=load.sum(1)
        fz=np.clip(fz,-.25*total,.35*total)*np.clip((.32-t[ids])/.07,0.,1.)
        share=load/np.maximum(1.,total[:,None])
        # Preserve the vertical resultant while bringing the center of pressure
        # toward the trunk. A support segment may not contain the projection.
        xy=self.log['feet'][-1][ids,:,:2]-pos[:,None,:2]
        for _ in range(3):
            lever=xy-np.einsum('nf,nfi->ni',share,xy)[:,None]
            mat=lever.transpose(0,2,1)*share[:,None]
            err=np.einsum('nf,nfi->ni',share,xy)
            correction=(mat.transpose(0,2,1)@np.linalg.solve(mat@lever+.003*np.eye(2),err[...,None]))[...,0]
            share=np.maximum(0.,share-correction)
            share/=np.maximum(1.e-8,share.sum(1,keepdims=True))
        jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,2].cpu().numpy()
                      for foot in plant.feet],axis=1)
        delta=-np.einsum('nfj,nf->nj',jac[:,:,plant.legs],share*fz[:,None])
        result=tau.copy()
        result[ids]+=np.clip(delta,-8.,8.)
        return result
