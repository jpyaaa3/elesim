"""Floating-base inverse dynamics for the measured support set during diagonal braking."""
import numpy as np


def project_reactions(force, mu, active):
    """Euclidean projection onto |Fx|+|Fy| <= mu Fz for each bearing pad."""
    xy=force[:,:,:2];n=force[:,:,2]
    size=abs(xy);major=size.max(2);minor=size.min(2)
    lam=np.maximum(0.,(major+minor-mu*n)/(2.+mu**2))
    lam=np.where(lam>minor,np.maximum(0.,(major-mu*n)/(1.+mu**2)),lam)
    out=np.empty_like(force)
    out[:,:,:2]=np.sign(xy)*np.maximum(0.,size-lam[:,:,None])
    out[:,:,2]=np.maximum(0.,n+mu*lam)
    return out*active[:,:,None]


def contact_qp(task,target,center,lower,upper,active,mu):
    """Solve for motor torque and pad reaction simultaneously in scaled coordinates."""
    at=task.transpose(0,2,1)
    penalty=.05
    prior=np.r_[np.full(12,.012),np.full(12,.007)]
    matrix=at@task+np.diag(prior+penalty)
    inv=np.linalg.inv(matrix)
    fixed=(at@target[:,:,None])[:,:,0]
    z=np.zeros_like(center);dual=np.zeros_like(center)
    for _ in range(32):
        x=(inv@(fixed+penalty*(z-dual))[:,:,None])[:,:,0]
        candidate=center+x+dual
        motor=np.clip(candidate[:,:12],lower,upper)
        force=project_reactions(candidate[:,12:].reshape(-1,4,3),mu,active)
        z=np.column_stack((motor,force.reshape(-1,12)))-center
        dual+=x-z
    return center+z


def qp_study(args,goals,settings):
    from go2_diagonal_contact_probe import pad_reaction
    from go2_diagonal_pad_impulse_fit import PadPulse
    from go2_diagonal_replay_policy import load_brake
    from go2_diagonal_load_template import planar_velocity

    class InverseDynamics(PadPulse):
        def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
            nominal=super().filter_motor_effort(plant,t,lanes,tau,q,dq)
            ids=lanes[self.impulse.enabled[lanes]&(self.goal[lanes,0]<0)&
                      (settings[lanes,0]>0)&(t[lanes]<.39)]
            if not len(ids):return nominal
            k=np.rint(100*t[ids]).astype(int)
            feat=self.log['feet'][-1][ids]
            reaction=pad_reaction(plant)[ids]
            active=reaction[:,:,2]>1.
            stable=(active==self.last_mode[ids]).all(1)&(k>0)
            new=~(active&self.last_mode[ids])
            self.anchor[ids]=np.where(new[:,:,None],feat[:,:,:2],self.anchor[ids])
            dofs=np.r_[np.arange(6),plant.legs]
            mass=plant.robot.get_mass_mat(envs_idx=ids).cpu().numpy()[:,dofs][:,:,dofs]
            jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:3].cpu().numpy() for foot in plant.feet],axis=1)
            rates=plant.robot.get_dofs_velocity(envs_idx=ids).cpu().numpy()
            foot_v=(jac@rates[:,None,:,None])[:,:,:,0]
            j=jac[:,:,:,dofs].reshape(-1,12,18)
            # Eliminate generalized acceleration using M da = S d(tau) + J' d(force).
            select=np.broadcast_to(np.eye(18)[:,6:],(len(ids),18,12))
            response=np.linalg.solve(mass,np.concatenate((10.*select,50.*j.transpose(0,2,1)),axis=2))
            horizon=.025
            body=plant.robot.get_vel(envs_idx=ids).cpu().numpy()
            omega=plant.robot.get_ang(envs_idx=ids).cpu().numpy()
            body_twist=np.column_stack((body,omega))
            rpy=self.log['rpy'][-1][ids]
            begin=k==0
            self.heading[ids[begin]]=rpy[begin,2]
            heading=self.heading[ids]
            side=np.sign(self.goal[ids,1]);c,s=np.cos(heading),np.sin(heading)
            v=planar_velocity(rpy,self.log['vel'][-1][ids],heading)
            v[:,1]*=side
            a_xy=template['accel'][k]+(template['velocity'][k]-v)/.08
            a_xy[:,1]*=side
            yaw=np.arctan2(np.sin(rpy[:,2]-heading),np.cos(rpy[:,2]-heading))
            accel=np.column_stack((c*a_xy[:,0]-s*a_xy[:,1],s*a_xy[:,0]+c*a_xy[:,1],
                -7.*body[:,2],-70.*rpy[:,0]-8.*omega[:,0],
                -70.*(rpy[:,1]-self.ref['rpy'][1])-8.*omega[:,1],-85.*yaw-10.*omega[:,2]))
            body_weight=np.array([1.,1.,.8,.22,.22,.4])*settings[ids,1,None]
            drift=feat[:,:,:2]-self.anchor[ids]
            desired_foot=-foot_v.copy()
            desired_foot[:,:,:2]-=np.clip(28.*drift,-.45,.45)
            impact=stable[:,None,None]
            observed=np.clip(foot_v-self.last_speed[ids],-.14,.14)*impact
            desired_foot-=observed*horizon/.01
            body_target=horizon*accel-np.clip(body_twist-self.last_twist[ids],-.25,.25)*stable[:,None]*horizon/.01
            foot_weight=np.repeat(active[:,:,None],3,axis=2)*np.array([1.,1.,1.5])
            A=horizon*np.concatenate(((j@response)*foot_weight.reshape(-1,12,1),
                                      response[:,:6]*body_weight[:,:,None]),axis=1)
            b=np.column_stack(((desired_foot*foot_weight).reshape(-1,12),body_target*body_weight))
            lo=np.clip(23.5*(-1.-dq[ids]/30.),-23.5,0.)
            hi=np.clip(23.5*(1.-dq[ids]/30.),0.,23.5)
            feed=np.clip(nominal[ids],lo,hi)
            center=np.column_stack((feed/10.,reaction.reshape(-1,12)/50.))
            prev=np.where((k==0)[:,None],feed,self.last_motor[ids])
            b-=np.einsum('nij,nj->ni',A[:,:,:12],(feed-prev)/10.)
            budget=settings[ids,0,None]*np.clip((.39-t[ids])/.05,0.,1.)[:,None]
            answer=contact_qp(A,b,center,np.maximum(lo,feed-budget)/10.,
                              np.minimum(hi,feed+budget)/10.,active,.65)
            nominal[ids]=answer[:,:12]*10.
            self.last_motor[ids]=nominal[ids];self.last_mode[ids]=active
            self.last_speed[ids]=foot_v;self.last_twist[ids]=body_twist
            return nominal
    with np.load(args.template) as z:template=dict(z)
    study=load_brake(args.brake,args.reference,goals,adaptive_controller=InverseDynamics)
    n=len(goals);study.anchor=np.zeros((n,4,2));study.heading=np.zeros(n)
    study.last_motor=np.zeros((n,12));study.last_mode=np.zeros((n,4),bool)
    study.last_speed=np.zeros((n,4,3));study.last_twist=np.zeros((n,6))
    return study
