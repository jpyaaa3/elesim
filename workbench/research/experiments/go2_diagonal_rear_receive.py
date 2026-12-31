"""Bring a trailing diagonal partner down while the leading forefoot takes load."""
import numpy as np

from go2_diagonal_feedback_ppo import Rollout


class RearReceive(Rollout):
    def __init__(self,reference,impulse,settings,*,anticipate=False,transfer=False):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings
        self.anticipate=anticipate
        self.transfer=transfer

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        ids=lanes[self.impulse.enabled[lanes]&(self.settings[lanes,0]>0)&(t[lanes]<.20)]
        if not len(ids):
            return tau
        gain,share,cap=self.settings[ids].T
        feet=self.log['feet'][-1][ids]
        load=self.log['load'][-1][ids]
        # Work in physical leg order. The same law pairs RL with FR and RR with FL.
        leading=load[:,[1,0]]
        trailing=load[:,2:]
        jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:3].cpu().numpy()
                      for foot in plant.feet[2:]],axis=1)
        rates=plant.robot.get_dofs_velocity(envs_idx=ids).cpu().numpy()
        velocity=(jac@rates[:,None,:,None])[...,0]
        clearance=feet[:,2:,2]-.022
        active=np.clip((leading-35.)/60.,0.,1.)*np.clip((.045-clearance)/.015,0.,1.)
        if self.anticipate:
            lead_height=feet[:,[1,0],2]-.022
            lead_v=plant.robot.get_links_vel()[:,self.foot_links,2].cpu().numpy()[ids][:,[1,0]]
            until=lead_height/np.maximum(.04,-lead_v)
            arriving=(lead_v<-.04)&(leading<35.)
            predicted=arriving*np.clip(1.-until/.055,0.,1.)
            active=np.maximum(active,predicted*np.clip((.045-clearance)/.015,0.,1.))
        # Lower the foot at controlled speed, then switch continuously to load sharing.
        planted=np.clip(trailing/20.,0.,1.)
        descent=np.clip(20.*np.maximum(0.,clearance)+.10,.10,.55)
        if self.anticipate:
            # Match arrival on this diagonal rather than pushing both rear pads down.
            deadline=np.where(leading>35.,.018,np.clip(until,.012,.055))
            descent=np.clip(np.maximum(0.,clearance)/deadline+.10,.10,.80)
        force=np.zeros_like(velocity)
        force[:,:,2]=-(1.-planted)*gain[:,None]*(descent+velocity[:,:,2])
        force[:,:,2]-=planted*np.maximum(0.,share[:,None]*leading-trailing)
        force[:,:,2]=np.clip(force[:,:,2],-cap[:,None],0.)
        force[:,:,:2]=-(1.-planted[:,:,None])*gain[:,None,None]*.35*velocity[:,:,:2]
        force=np.clip(force,-cap[:,None,None],cap[:,None,None])*active[:,:,None]
        delta=np.einsum('nfij,nfi->nj',jac[:,:,:,plant.legs],force)
        if self.transfer:
            from go2_diagonal_contact_probe import pad_reaction
            # Equal and opposite forces along a diagonal preserve both net
            # horizontal force and net yaw moment about any origin.
            reaction=pad_reaction(plant)[ids,:,:2]
            axis=feet[:,[1,0],:2]-feet[:,2:,:2]
            axis/=np.maximum(.01,np.linalg.norm(axis,axis=2,keepdims=True))
            fore=(reaction[:,[1,0]]*axis).sum(2)
            rear=(reaction[:,2:]*axis).sum(2)
            desired=(trailing*fore-leading*rear)/np.maximum(1.,leading+trailing)
            side=reaction[:,2:]-rear[:,:,None]*axis
            reserve=np.sqrt(np.maximum(0.,(.62*trailing)**2-(side*side).sum(2)))
            shift=np.clip(rear+desired,-reserve,reserve)-rear
            available=np.clip((trailing-5.)/25.,0.,1.)*np.clip((leading-20.)/40.,0.,1.)
            shift=np.clip(shift,-cap[:,None],cap[:,None])*available
            force_pair=axis*shift[:,:,None]
            front_jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:2].cpu().numpy()
                                for foot in (plant.feet[1],plant.feet[0])],axis=1)
            delta+=np.einsum('nfij,nfi->nj',(front_jac-jac[:,:,:2])[:,:,:,plant.legs],force_pair)
        factor=np.minimum(1.,9./np.maximum(.001,np.abs(delta).max(1)))
        result=tau.copy()
        result[ids]+=delta*(factor*np.clip((.20-t[ids])/.04,0.,1.))[:,None]
        return result



class SupportAcquisition(Rollout):
    """Register an airborne stance pad to the floor, then latch its actual touchdown."""

    def __init__(self,reference,impulse,settings):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        shape=(len(goal),4)
        self.seating=np.zeros(shape,bool)
        self.seated=np.zeros(shape,bool)
        self.support_anchor=np.zeros((*shape,3))
        self.surface=np.zeros(len(goal))
        self.seat_parameters=self.settings

    def acquire_support(self,local,t,u,start,phase,pos,inv,feet,load):
        depth,duration,strength=self.seat_parameters.T
        if start.any():
            # Height of the loaded pad centers already includes contact compliance.
            ground=np.sum(feet[:,:,2]*load,axis=1)/np.maximum(1.,load.sum(1))
            self.surface[start]=ground[start]
            partner=load[:,[3,2,1,0]]
            missing=(~self.first)&(load<5.)&(partner>30.)&(feet[:,:,2]>ground[:,None]+.001)
            self.seating[start]=missing[start]&(strength[start,None]>0)&self.impulse.enabled[start,None]
            self.support_anchor[start]=feet[start]
        if not self.seating.any():
            return local
        receive=self.seating&~self.seated&(load>15.)&(phase==0)
        self.support_anchor[receive]=feet[receive]
        self.seated|=receive
        aim=self.support_anchor.copy()
        alpha=np.clip(u/np.maximum(.01,duration),0.,1.)
        landing=self.support_anchor[:,:,2]+alpha[:,None]*(self.surface[:,None]-depth[:,None]-self.support_anchor[:,:,2])
        aim[:,:,2]=np.where(self.seated,self.support_anchor[:,:,2],landing)
        registered=np.einsum('nij,nfj->nfi',inv.as_matrix(),aim-pos[:,None])
        weight=self.seating*np.clip(1.-phase/.2,0.,1.)*strength[:,None]
        return local+weight[:,:,None]*(registered-local)



class SupportHandoff(SupportAcquisition):
    """Keep the outgoing feet on the floor until both incoming pads bear load."""

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        self.seat_parameters=np.column_stack((np.full(len(goal),.006),np.full(len(goal),.03),self.settings[:,2]))
        self.release=np.full(len(goal),np.inf)
        self.waiting=np.zeros(len(goal),bool)
        self.streak=np.zeros(len(goal),int)

    def wait_for_support(self,phase,t,u,start,load,feet):
        normal,timeout,strength=self.settings.T
        incoming=~self.first
        self.waiting[start]=(strength[start]>0)&self.impulse.enabled[start]&np.any(
            incoming[start]&(load[start]<normal[start,None]),axis=1)
        ready=np.all(~incoming|(load>=normal[:,None]),axis=1)
        self.streak=np.where(ready&(u>=0),self.streak+1,0)
        release=self.waiting&np.isinf(self.release)&((self.streak>=2)|(u>=timeout))
        self.release[release]=u[release]
        elapsed=np.maximum(0.,u-self.release)
        first_end=.24
        second_end=.48
        clock=np.where(self.first,np.clip(elapsed[:,None]/first_end,0.,1.),
                       np.clip((elapsed[:,None]-first_end)/(second_end-first_end),0.,1.))
        return np.where(self.waiting[:,None],clock,phase)

    def save(self,out):
        super().save(out)
        np.savez_compressed(out/'support-handoff.npz',waiting=self.waiting,release=self.release)
