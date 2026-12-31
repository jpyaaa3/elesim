"""Use the existing four rigid substeps for a short pad-velocity servo at touchdown."""
import numpy as np

from go2_cts_batch import foot_sample
from go2_diagonal_feedback_ppo import Rollout


class FastCatch(Rollout):
    def __init__(self, reference, impulse, settings, *, balance_yaw=False):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings
        self.balance_yaw=balance_yaw

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        n=len(goal)
        self.use=np.zeros(n,bool)
        self.direct=np.zeros(n,bool)
        self.nominal=np.zeros((n,12))
        self.anchor=np.zeros((n,4,2))
        self.contact=np.zeros((n,4),bool)
        self.updates=np.zeros(n,int)

    def step(self,plant,age,physical,heading):
        sim=plant.scene.sim
        if not sim._rigid_only or sim.substeps!=4 or abs(sim.substep_dt-.0025)>1.e-8:
            raise RuntimeError('Expected the installed four-substep rigid study')
        solver=sim.rigid_solver
        original=solver.substep
        def instrumented(frame):
            original(frame)
            self.sub+=1
            if self.sub<4 and self.use.any():
                self.servo(plant)
        solver.substep=instrumented
        try:
            super().step(plant,age,physical,heading)
        finally:
            solver.substep=original

    def finish(self,plant,t,q,dq,pos,inv,feet,load,vel,heading,demand):
        self.sub=0
        self.use[:]=False
        super().finish(plant,t,q,dq,pos,inv,feet,load,vel,heading,demand)

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        ids=lanes[self.impulse.enabled[lanes]&(self.settings[lanes,0]>0)&(t[lanes]<.20)]
        if not len(ids):return tau
        self.use[ids]=True
        self.direct[ids]=t[ids]<self.params[ids,0]-1.e-7
        bounded=np.clip(tau[ids],np.clip(23.5*(-1-dq[ids]/30),-23.5,0),np.clip(23.5*(1-dq[ids]/30),0,23.5))
        self.nominal[ids]=np.where(self.direct[ids,None],bounded,
             q[ids]+(bounded+self.ref['kd']*dq[ids])/self.ref['kp'])
        raw=self.log['load'][-1][ids]>1.
        feet=self.log['feet'][-1][ids,:,:2]
        self.anchor[ids]=np.where((~self.contact[ids]|~raw)[:,:,None],feet,self.anchor[ids])
        self.contact[ids]=raw
        return tau

    def servo(self,plant):
        ids=np.flatnonzero(self.use)
        gain,prediction,cap=self.settings[ids].T
        feet,load=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
        feet,load=feet[ids],load[ids]
        contact=load>1.
        self.anchor[ids]=np.where((~self.contact[ids]|~contact)[:,:,None],feet[:,:,:2],self.anchor[ids])
        self.contact[ids]=contact
        jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:3].cpu().numpy()
                      for foot in plant.feet],1)
        rates=plant.robot.get_dofs_velocity(envs_idx=ids).cpu().numpy()
        speed=(jac@rates[:,None,:,None])[...,0]
        # Extrapolate descent only to the next few substeps. Trigger on the
        # actual surface clearance of the 22 mm sphere.
        imminence=(~contact)&(speed[:,:,2]<0)&(feet[:,:,2]-.022<=-speed[:,:,2]*prediction[:,None])
        weight=np.maximum(contact.astype(float),imminence)
        force=np.zeros_like(speed)
        force[:,:,:2]=-gain[:,None,None]*(speed[:,:,:2]+38*(feet[:,:,:2]-self.anchor[ids]))
        force[:,:,2]=-gain[:,None]*np.minimum(0.,speed[:,:,2]+.15)*imminence
        force*=weight[:,:,None]
        if self.balance_yaw:
            # Cancel the horizontal moment of the velocity correction using
            # loaded pads, while keeping its vertical compliance intact.
            center=plant.robot.get_pos(envs_idx=ids).cpu().numpy()
            lever=feet[:,:,:2]-center[:,None,:2]
            tangent=lever[:,:,[1,0]]*[-1.,1.]
            weights=np.minimum(load/60.,1.)
            moment=(force[:,:,:2]*tangent).sum((1,2))
            denom=(weights*(lever**2).sum(2)).sum(1)
            force[:,:,:2]-=weights[:,:,None]*tangent*(moment/np.maximum(.005,denom))[:,None,None]
        delta=np.einsum('nfij,nfi->nj',jac[:,:,:,plant.legs],force)
        delta=np.clip(delta,-cap[:,None],cap[:,None])
        q,dq=plant.joints()
        q,dq=q[ids],dq[ids]
        direct=self.direct[ids]
        kp,kd=self.ref['kp'],self.ref['kd']
        nominal=np.where(direct[:,None],self.nominal[ids],kp*(self.nominal[ids]-q)-kd*dq)
        tau=np.clip(nominal+delta,np.clip(23.5*(-1-dq/30),-23.5,0),np.clip(23.5*(1-dq/30),0,23.5))
        if direct.any():
            plant.robot.control_dofs_force(tau[direct],dofs_idx_local=plant.legs,envs_idx=ids[direct])
        if (~direct).any():
            targets=q+(tau+kd*dq)/kp
            plant.robot.control_dofs_position(targets[~direct],dofs_idx_local=plant.legs,envs_idx=ids[~direct])
        self.updates[ids]+=1

    def save(self,out):
        super().save(out)
        np.savetxt(out/'servo-updates.csv',self.updates,fmt='%d',header='substep_updates',comments='')
