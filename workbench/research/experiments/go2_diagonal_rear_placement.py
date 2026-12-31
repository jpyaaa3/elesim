"""Plan a finite-duration rear-foot landing from the measured world velocity."""
import numpy as np

from go2_diagonal_feedback_ppo import Rollout


class RearPlacement(Rollout):
    def __init__(self,reference,impulse,settings,*,forefoot=False):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings
        self.forefoot=forefoot
        n=len(settings)
        self.latched=np.zeros((n,2),bool)
        self.event=np.full((n,2),np.inf)
        self.rear_origin=np.zeros((n,2,3))
        self.initial_velocity=np.zeros_like(self.rear_origin)
        self.rear_endpoint=np.zeros_like(self.rear_origin)

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        ids=lanes[self.impulse.enabled[lanes]&(self.settings[lanes,0]>0)&(t[lanes]<.25)]
        if not len(ids):
            return tau
        horizon,blend,pressure=self.settings[ids].T
        feet=self.log['feet'][-1][ids]
        load=self.log['load'][-1][ids]
        height=feet[:,:,2]
        ground=np.sum(height*load,axis=1)/np.maximum(1.,load.sum(1))
        ground=np.where(load.sum(1)>15.,ground,.022)
        velocity=plant.robot.get_links_vel()[:,self.foot_links].cpu().numpy()[ids]
        legs=(0,1) if self.forefoot else (2,3)
        pair=(3,2) if self.forefoot else (1,0)
        limb=np.array(legs)
        fore=load[:,pair]
        partner=velocity[:,pair,2]
        due=(fore>40.)|((partner<-.06)&(height[:,pair]-ground[:,None]<-.035*partner))
        if self.forefoot:
            # The arriving front pad can lead its diagonal partner. Trigger from
            # its own descent or measured sliding while supporting the body.
            closing=velocity[:,limb,2]<-.04
            moving=np.linalg.norm(velocity[:,limb,:2],axis=2)>.12
            due=((load[:,limb]<8.)&closing)|(moving&(load[:,limb]>=8.))
        else:
            due&=load[:,limb]<4.
        begin=(t[ids,None]<.085)&due&(height[:,limb]-ground[:,None]<.05)&np.isinf(self.event[ids])
        i,j=np.where(begin)
        if len(i):
            self.event[ids[i],j]=t[ids[i]]
            self.rear_origin[ids[i],j]=feet[i,limb[j]]
            self.initial_velocity[ids[i],j]=velocity[i,limb[j]]
            end=feet[i,limb[j]].copy()
            end[:,:2]+=.5*horizon[i,None]*velocity[i,limb[j],:2]
            end[:,2]=ground[i]-.003
            self.rear_endpoint[ids[i],j]=end
        elapsed=t[ids,None]-self.event[ids]
        active=elapsed>=0.
        if not active.any():
            return tau
        # Cubic Hermite path matches the pad's world velocity at takeover and
        # reaches zero velocity at the prescribed ground point.
        u=np.clip(elapsed/horizon[:,None],0.,1.)[:,:,None]
        T=horizon[:,None,None];dv=self.rear_endpoint[ids]-self.rear_origin[ids]
        point=self.rear_origin[ids]+u*u*(3.-2.*u)*dv+T*u*(1.-u)**2*self.initial_velocity[ids]
        speed=6.*u*(1.-u)*dv/T+(1.-u)*(1.-3.*u)*self.initial_velocity[ids]
        if self.forefoot:
            touchdown=active&~self.latched[ids]&(load[:,limb]>5.)
            i,j=np.where(touchdown)
            self.rear_endpoint[ids[i],j,:2]=feet[i,limb[j],:2]
            self.latched[ids[i],j]=True
            locked=self.latched[ids]
            point[:,:,:2]=np.where(locked[:,:,None],self.rear_endpoint[ids,:,:2],point[:,:,:2])
            speed[:,:,:2]=np.where(locked[:,:,None],0.,speed[:,:,:2])
        result=tau.copy()
        for j,leg in enumerate(legs):
            motors=np.arange(leg,12,4)
            jac=plant.robot.get_jacobian(plant.feet[leg],[-.002,0.,0.])[ids,:3].cpu().numpy()
            J=jac[:,:,np.asarray(plant.legs)[motors]]
            right_hand=90.*(point[:,j]-feet[:,leg])+5.*(speed[:,j]-velocity[:,leg])
            servo=(J.transpose(0,2,1)@np.linalg.solve(J@J.transpose(0,2,1)+.0007*np.eye(3),
                                                    right_hand[:,:,None]))[:,:,0]
            # Provide a vertical support effort once contact is measured. The
            # measured front load limits force while the rear pad is in flight.
            support=pressure*np.minimum(115.,fore[:,j])*np.clip(load[:,leg]/18.,0.,1.)
            if self.forefoot:
                support=pressure*np.minimum(180.,load[:,leg])
            servo-=J[:,2]*support[:,None]
            w=blend*active[:,j]*np.clip((.235-t[ids])/.065,0.,1.)
            columns=np.ix_(ids,motors)
            result[columns]+=w[:,None]*(servo-tau[columns])
        return result
