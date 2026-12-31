"""Predict the velocity response of pads under the current normal contact constraints."""
import numpy as np

from go2_diagonal_feedback_ppo import Rollout


def constrained_motor_response(mass,normal):
    """Map 12 leg torques to accelerations with stance-normal acceleration fixed."""
    identity=np.eye(18)[:,6:]
    rhs=np.concatenate((np.broadcast_to(identity,(len(mass),18,12)),normal.transpose(0,2,1)),axis=2)
    inv=np.linalg.solve(mass,rhs)
    motors,normals=inv[:,:,:12],inv[:,:,12:]
    normal_mass=normal@normals+.0001*np.eye(4)
    return motors-normals@np.linalg.solve(normal_mass,normal@motors)


class ContactDynamics(Rollout):
    def __init__(self,reference,impulse,settings,*,traction=False,incremental=False):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings
        self.traction=traction
        self.incremental=incremental
        self.previous_time=np.full(len(settings),-np.inf)
        self.previous_tau=np.zeros((len(settings),12))
        self.previous_speed=np.zeros((len(settings),4,3))
        self.touch=np.zeros((len(settings),4),bool)
        self.anchor=np.zeros((len(settings),4,2))

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        ids=lanes[self.impulse.enabled[lanes]&(self.settings[lanes,0]>0)&(t[lanes]<.22)]
        if not len(ids):
            return tau
        gain,regularizer,limit=self.settings[ids].T
        dofs=np.r_[np.arange(6),plant.legs]
        if len(set(dofs))!=18:
            raise ValueError('Expected a floating base and twelve independent leg joints')
        mass=plant.robot.get_mass_mat(envs_idx=ids).cpu().numpy()[:,dofs][:,:,dofs]
        full=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:3].cpu().numpy()
                       for foot in plant.feet],axis=1)
        jac=full[:,:,:,dofs]
        rates=plant.robot.get_dofs_velocity(envs_idx=ids).cpu().numpy()
        speed=(full@rates[:,None,:,None])[...,0]
        pos=self.log['feet'][-1][ids]
        load=self.log['load'][-1][ids]
        contact=load>1.
        self.anchor[ids]=np.where((~self.touch[ids]|~contact)[:,:,None],pos[:,:,:2],self.anchor[ids])
        same_mode=self.touch[ids]==contact
        self.touch[ids]=contact
        response=constrained_motor_response(mass,jac[:,:,2]*contact[:,:,None])
        # Flight and support have different tasks. Keep a loaded pad's world
        # anchor, bring a low airborne partner down and reduce impact shear.
        contact_weight=np.clip(load/25.,0.,1.)
        clearance=pos[:,:,2]-.022
        pending=(~contact)&(load[:,[3,2,1,0]]>35.)&(clearance<.030)
        weight=np.maximum(contact_weight,pending*.65)
        target=np.zeros_like(speed)
        target[:,:,:2]=-speed[:,:,:2]-30.*(pos[:,:,:2]-self.anchor[ids])
        target[:,:,2]=np.where(pending,-np.clip(.08+20.*clearance,.08,.65)-speed[:,:,2],0.)
        weights=np.concatenate((np.repeat(weight[:,:,None],2,axis=2),pending[:,:,None]),axis=2)
        task=.01*(jac@response[:,None])*weights[:,:,:,None]
        task=task.reshape(len(ids),12,12)
        target=np.clip(target*weights,-.9,.9).reshape(len(ids),12)
        # Penalize incremental base acceleration in the plane and yaw. Arm
        # joints remain held at the same Home throughout the brake.
        torso=.01*response[:,[0,1,5]]*np.array([1.,1.,.22])[None,:,None]
        gram=task.transpose(0,2,1)@task+torso.transpose(0,2,1)@torso
        gram+=regularizer[:,None,None]**2*np.eye(12)
        nominal_change=np.zeros_like(tau[ids])
        if self.incremental:
            continuous=np.isclose(t[ids]-self.previous_time[ids],.01)
            motor_limit=np.clip(tau[ids],np.clip(23.5*(-1.-dq[ids]/30.),-23.5,0.),
                                np.clip(23.5*(1.-dq[ids]/30.),0.,23.5))
            nominal_change=(motor_limit-self.previous_tau[ids])*continuous[:,None]
            # Last interval's measured pad acceleration includes gravity,
            # changing limb geometry and the torque already present.
            observed=np.clip(speed-self.previous_speed[ids],-.35,.35)*weights
            observed*=same_mode[:,:,None]*continuous[:,None,None]
            target-=.65*observed.reshape(len(ids),12)
            target-=(task@nominal_change[:,:,None])[:,:,0]
        rhs=task.transpose(0,2,1)@target[:,:,None]
        if self.traction:
            from go2_diagonal_contact_probe import pad_reaction
            reaction=pad_reaction(plant)[ids]
            constraints=(jac*contact[:,:,None,None]).reshape(len(ids),12,18)
            # Linearized sticking contact estimates force changes at loaded pads.
            # For d(tau), solve M da = S d(tau) + J' df and J da = 0.
            input_matrix=np.broadcast_to(np.eye(18)[:,6:],(len(ids),18,12))
            inv=np.linalg.solve(mass,np.concatenate((input_matrix,constraints.transpose(0,2,1)),axis=2))
            derivative=-np.linalg.solve(constraints@inv[:,:,12:]+.005*np.eye(12),constraints@inv[:,:,:12])
            derivative=derivative.reshape(len(ids),4,3,12)
            # The installed contact model uses a four-sided horizontal friction pyramid.
            face=np.concatenate((np.sign(reaction[:,:,:2]),np.full((*load.shape,1),-.60)),axis=2)
            excess=(face*reaction).sum(2)
            active=contact&(excess>0)
            slope=.003*np.einsum('nfi,nfij->nfj',face,derivative)*active[:,:,None]
            correction=-.003*np.maximum(0.,excess)*active
            gram+=slope.transpose(0,2,1)@slope
            if self.incremental:
                correction-=(slope@nominal_change[:,:,None])[:,:,0]
            rhs+=slope.transpose(0,2,1)@correction[:,:,None]
        change=np.linalg.solve(gram,rhs)[:,:,0]
        factor=gain*np.minimum(1.,limit/np.maximum(.01,np.abs(change).max(1)))
        result=tau.copy()
        result[ids]+=change*(factor*np.clip((.22-t[ids])/.04,0.,1.))[:,None]
        if self.incremental:
            self.previous_time[ids]=t[ids]
            self.previous_speed[ids]=speed
            self.previous_tau[ids]=np.clip(result[ids],np.clip(23.5*(-1.-dq[ids]/30.),-23.5,0.),
                                           np.clip(23.5*(1.-dq[ids]/30.),0.,23.5))
        return result
