"""Frozen 4.5 kg Home diagonal brake. Motor arrays use joint-major order."""
import numpy as np
from scipy.spatial.transform import Rotation
from .equations import STAND_Q, LEG_ORDER, JOINT_ORDER, support_effort, leg_angles, ease

KNOTS = np.array([0., .025, .055, .09, .14, .21, .30, .40, .52])
IMPACT_TICKS = np.array([0,1,2,3,4,6,8,10,13,16,20,25,31,39,49])

def mirror_joints(q):
    paired=q.reshape(-1,3,4)[:,:,[1,0,3,2]].copy()
    paired[:,0]*=-1
    return paired.reshape(q.shape)

class CatchImpulse:
    """Mirror-canonical torques indexed by the support diagonal at the stop request."""

    def __init__(self, coefficients, bank=None, support_radius=None):
        self.coefficients = coefficients
        self.bank = bank
        self.support_radius = support_radius
        self.onset = None

    def observe(self, time, q, dq, load, goal):
        if self.onset is None:
            self.onset = np.zeros((len(q), 28))
            self.nearest_distance = np.full(len(q), np.nan)
            self.nearest_center = np.full(len(q), -1)
        for i in np.flatnonzero(time == 0.):
            point = np.concatenate((q[i], .022 * dq[i], .05 * np.clip(load[i] / 120., 0., 1.)))
            self.onset[i] = point
            if self.bank is None:
                continue
            centers, curves = self.bank
            direction = int(goal[i, 0] < 0.)
            distance = np.linalg.norm(centers[:, direction] - point, axis=1)
            nearest = np.argsort(distance)[:3]
            self.nearest_distance[i] = distance[nearest[0]]
            self.nearest_center[i] = nearest[0]
            radius = self.support_radius
            if radius is not None and np.ndim(radius):
                radius = radius[nearest[0], direction]
            if radius is not None and distance[nearest[0]] > radius:
                self.coefficients[i].fill(0.)
                continue
            weight = 1. / np.maximum(distance[nearest], 1.e-6)**4
            self.coefficients[i] = np.average(curves[nearest, direction], axis=0, weights=weight)

    @property
    def geometry(self):
        if self.coefficients.shape[1] == len(KNOTS):
            return self.coefficients[:, -1]
        return None

    def __call__(self, t, first, goal):
        leg = np.where(first[:, None], [0, 1, 3, 2], [1, 0, 2, 3])
        weights = np.stack([np.interp(t, KNOTS, v, left=0, right=0)
                            for v in np.eye(len(KNOTS))[:-1]], axis=1)
        torques = np.einsum('nk,nkfj->nfj', weights, self.coefficients[:, :len(KNOTS)-1])
        return torques[np.arange(len(t))[:, None], leg].transpose(0, 2, 1).reshape(-1, 12)

class ImpactResidual(CatchImpulse):
    def __init__(self, data):
        curves = np.concatenate((data['left.coefficients'], data['left.geometry'][:,:,None]), axis=2)
        super().__init__(np.zeros((1,*curves.shape[-3:])), (data['left.centers'], curves), data['left.support_radius'])
        self.layers = [(data[f'ppo.actor.{i}.weight'].T, data[f'ppo.actor.{i}.bias'])
                       for i in (0,2,4)]
        self.enabled = np.zeros(1, bool)
        self.torque = np.zeros((1,12))
        self.body = np.zeros((1,8))

    def observe_contact(self, drift, velocity):
        self.drift, self.foot_v = drift, velocity

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        tick = int(round(t[0]*100))
        if tick == 0:
            self.enabled[0] = self.nearest_distance[0] > self.support_radius[self.nearest_center[0],int(goal[0,0]<0)]
        if self.enabled[0] and tick in IMPACT_TICKS:
            time = t*100/60
            obs = np.column_stack((q-np.repeat([0.,.9,-1.6],4), .07*dq, load/100.,
                self.drift.reshape(1,8)*80., self.foot_v.reshape(1,8), self.body,
                np.sign(goal[:,0]), np.sin(np.pi*time), time)).clip(-4,4).astype(np.float32)
            for weight, bias in self.layers:
                obs = np.tanh(obs @ weight + bias)
            self.torque = 12.*obs

    def __call__(self,t,first,goal):
        return super().__call__(t,first,goal)+self.torque*np.clip((.60-t)/.06,0,1)[:,None]

def allocate_braking(tau, q, pos, feet, inv, load, yaw, omega, params, slip_correction, pressure=None, work_limit=None):
    """Distribute horizontal reaction and yaw moment using measured normal loads."""
    n=len(q)
    hip,thigh,calf=q[:,LEG_ORDER].reshape(n,4,3).transpose(2,0,1)
    depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
    reach=-.213*(np.sin(thigh)+np.sin(thigh+calf))
    side=.0955*np.array([1,-1,1,-1])
    co,si=np.cos(hip),np.sin(hip)
    shank=.213*np.sin(thigh+calf)
    jt=np.stack((0.*depth,depth*co-side*si,side*co+depth*si,
                 -depth,reach*si,-reach*co,-.213*np.cos(thigh+calf),-shank*si,shank*co),
                axis=-1).reshape(n,4,3,3)
    torque=tau[:,LEG_ORDER].reshape(n,4,3)
    force=np.linalg.solve(jt,torque[...,None])[...,0]
    reaction=-np.einsum('nji,nfj->nfi',inv.as_matrix(),force)
    bearing=np.clip((load-1.)/10.,0.,1.)
    normal=np.maximum(load-1.,0.).astype(np.float64)
    weights=normal/50.
    share=weights/np.maximum(1.e-6,weights.sum(1,keepdims=True))
    total=(reaction[:,:,:2]*bearing[:,:,None]).sum(1)
    lever=feet[:,:,:2]-pos[:,None,:2]
    center=(lever*share[:,:,None]).sum(1)
    tangent=(lever-center[:,None])[:,:,[1,0]]*[-1,1]
    residual=-params[:,2]*yaw-16.*omega-(center[:,0]*total[:,1]-center[:,1]*total[:,0])
    moment=np.clip(residual,-15.,15.)/np.maximum(.01,(share*(tangent*tangent).sum(2)).sum(1))
    wanted=share[:,:,None]*(total[:,None]+tangent*moment[:,None,None])
    # Reduce sustained slip while the foot continues to bear weight.
    wanted+=bearing[:,:,None]*slip_correction
    limit=params[:,1,None]*normal
    yaw_target=np.clip(-params[:,2]*yaw-18.*omega,-15.,15.)
    for _ in range(3):
        wanted*=np.minimum(1.,limit/np.maximum(.01,np.linalg.norm(wanted,axis=2)))[:,:,None]
        # Redistribute the missing yaw moment around the centroid of the feet
        # that still have horizontal traction. A zero-sum couple leaves the
        # braking force unchanged until a foot reaches its individual limit.
        reserve=np.maximum(limit-np.linalg.norm(wanted,axis=2),0.)
        free=reserve/np.maximum(reserve.sum(1,keepdims=True),1.)
        arm=lever-(lever*free[:,:,None]).sum(1)[:,None]
        actual=(lever[:,:,0]*wanted[:,:,1]-lever[:,:,1]*wanted[:,:,0]).sum(1)
        correction=np.clip(yaw_target-actual,-15.,15.)/np.maximum(.01,(free*(arm*arm).sum(2)).sum(1))
        wanted+=free[:,:,None]*arm[:,:,[1,0]]*[-1,1]*correction[:,None,None]
    wanted*=np.minimum(1.,limit/np.maximum(.01,np.linalg.norm(wanted,axis=2)))[:,:,None]
    change=np.zeros_like(reaction)
    change[:,:,:2]=bearing[:,:,None]*(wanted-reaction[:,:,:2])
    local=-np.einsum('nij,nfj->nfi',inv.as_matrix(),change)
    adjustment=(jt@local[...,None])[...,0].reshape(n,12)[:,JOINT_ORDER]
    return tau+params[:,3,None]*adjustment
def constrained_motor_response(mass,normal):
    """Map 12 leg torques to accelerations with stance-normal acceleration fixed."""
    identity=np.eye(18)[:,6:]
    rhs=np.concatenate((np.broadcast_to(identity,(len(mass),18,12)),normal.transpose(0,2,1)),axis=2)
    inv=np.linalg.solve(mass,rhs)
    motors,normals=inv[:,:,:12],inv[:,:,12:]
    normal_mass=normal@normals+.0001*np.eye(4)
    return motors-normals@np.linalg.solve(normal_mass,normal@motors)

class DiagonalBrake:
    def __init__(self, ref, data, goal):
        self.ref, self.goal = ref, goal
        self.impulse = ImpactResidual(data)
        backward = int(goal[0,0]<0)
        if str(data['format']) != 'diagonal-adaptive-impact-v1' or list(data['brake_kind']) != ['left','dynamics']:
            raise ValueError('unsupported diagonal brake calibration')
        self.settings = data['brake_settings'][backward:backward+1]
        self.coeff = data['pulse'][backward:backward+1].copy()
        self.condition = (data['pulse_gain'][backward:backward+1],data['pulse_center'],data['pulse_axis'])
        self.coordinate = np.zeros(1)
        self.travel = np.zeros((1,2))
        self.touch = np.zeros((1,4),bool)
        self.anchor = np.zeros((1,4,2))
        self.params=np.array([[.06,.055 if backward else .075,0.,4.5]])
        self.load_params=np.array([[self.params[0,1],.63,1400. if backward else 2600.,.78 if backward else .9]])
        self.foot_start = np.zeros((1,4,2))
        self.was_loaded = np.zeros((1,4),bool)
        self.heading_at_stop = np.zeros(1)
        self.loaded_diagonal = np.zeros(1,bool)
        self.entry = np.zeros((1,12))
        self.first = np.zeros((1,4),bool)
        self.anchors = np.zeros((1,4,3))
        self.origin = np.zeros((1,3))
        self.endpoint = np.zeros((1,3))
        self.previous_goal = np.zeros((1,12))

    def front_effort(self,plant,t,lanes,tau,q,dq):
        ids=lanes[self.impulse.enabled[lanes]&(self.settings[lanes,0]>0)&(t[lanes]<.20)]
        if not len(ids):
            return tau
        gain,share,cap=self.settings[ids].T
        feet=self.log['feet'][-1][ids]
        load=self.log['load'][-1][ids]
        # Work in physical leg order. The same law pairs RL with FR and RR with FL.
        leading=load[:,[1,0]]
        trailing=load[:,2:]
        jac=np.stack([plant.jacobian(foot)[ids,:3]
                      for foot in plant.feet[2:]],axis=1)
        rates=plant.full_velocity()[ids]
        velocity=(jac@rates[:,None,:,None])[...,0]
        clearance=feet[:,2:,2]-.022
        active=np.clip((leading-35.)/60.,0.,1.)*np.clip((.045-clearance)/.015,0.,1.)
        # Lower the foot at controlled speed, then switch continuously to load sharing.
        planted=np.clip(trailing/20.,0.,1.)
        descent=np.clip(20.*np.maximum(0.,clearance)+.10,.10,.55)
        force=np.zeros_like(velocity)
        force[:,:,2]=-(1.-planted)*gain[:,None]*(descent+velocity[:,:,2])
        force[:,:,2]-=planted*np.maximum(0.,share[:,None]*leading-trailing)
        force[:,:,2]=np.clip(force[:,:,2],-cap[:,None],0.)
        force[:,:,:2]=-(1.-planted[:,:,None])*gain[:,None,None]*.35*velocity[:,:,:2]
        force=np.clip(force,-cap[:,None,None],cap[:,None,None])*active[:,:,None]
        delta=np.einsum('nfij,nfi->nj',jac[:,:,:,plant.legs],force)
        factor=np.minimum(1.,9./np.maximum(.001,np.abs(delta).max(1)))
        result=tau.copy()
        result[ids]+=delta*(factor*np.clip((.20-t[ids])/.04,0.,1.))[:,None]
        return result
    def rear_effort(self,plant,t,lanes,tau,q,dq):
        ids=lanes[self.impulse.enabled[lanes]&(self.settings[lanes,0]>0)&(t[lanes]<.22)]
        if not len(ids):
            return tau
        gain,regularizer,limit=self.settings[ids].T
        dofs=np.r_[np.arange(6),plant.legs]
        if len(set(dofs))!=18:
            raise ValueError('Expected a floating base and twelve independent leg joints')
        mass=plant.mass_matrix()[ids][:,dofs][:,:,dofs]
        full=np.stack([plant.jacobian(foot)[ids,:3]
                       for foot in plant.feet],axis=1)
        jac=full[:,:,:,dofs]
        rates=plant.full_velocity()[ids]
        speed=(full@rates[:,None,:,None])[...,0]
        pos=self.log['feet'][-1][ids]
        load=self.log['load'][-1][ids]
        contact=load>1.
        self.anchor[ids]=np.where((~self.touch[ids]|~contact)[:,:,None],pos[:,:,:2],self.anchor[ids])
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
        rhs=task.transpose(0,2,1)@target[:,:,None]
        change=np.linalg.solve(gram,rhs)[:,:,0]
        factor=gain*np.minimum(1.,limit/np.maximum(.01,np.abs(change).max(1)))
        result=tau.copy()
        result[ids]+=change*(factor*np.clip((.22-t[ids])/.04,0.,1.))[:,None]
        return result
    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        result=(self.front_effort if self.goal[0,0]>0 else self.rear_effort)(plant,t,lanes,tau.copy(),q,dq)
        end=np.full(len(lanes),.23)
        keep=self.impulse.enabled[lanes]&(t[lanes]<end)
        ids=lanes[keep]
        end=end[keep]
        if not len(ids):return result
        entry=ids[t[ids]==0.]
        if len(entry):
            if self.condition is not None:
                slope,center,axis=self.condition
                d=(self.goal[entry,0]<0).astype(int)
                z=np.sum((self.impulse.onset[entry]-center[d])*axis[d],axis=1).clip(-1.5,1.5)
                self.coordinate[entry]=z
                self.coeff[entry]=np.clip(self.coeff[entry]+slope[entry]*z[:,None],-4.,4.)
            heading=self.log['rpy'][-1][entry,2];c=np.cos(heading);s=np.sin(heading)
            v=self.goal[entry]/np.linalg.norm(self.goal[entry],axis=1,keepdims=True)
            self.travel[entry]=np.column_stack((c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]))
        contact=self.log['load'][-1][ids]
        feet=self.log['feet'][-1][ids]
        # The early pulse can retract even an airborne pad. Later effort is
        # reserved for pads actually receiving load within this braking step.
        blend=np.clip((t[ids]-.03)/.04,0.,1.)[:,None]
        gate=np.clip((.065-(feet[:,:,2]-.022))/.035,0.,1.)
        bearing=np.clip(contact/35.,0.,1.)
        order=np.where(self.goal[ids,1,None]<0,[1,0,3,2],[0,1,2,3])
        coef=self.coeff[ids].reshape(len(ids),2,4)
        early=np.take_along_axis(coef[:,0],order,axis=1)
        later=np.take_along_axis(coef[:,1],order,axis=1)
        force=18.*((1.-blend)*early*gate+blend*later*bearing)
        force*=np.clip((end-t[ids])/.055,0.,1.)[:,None]
        jac=np.stack([plant.jacobian(foot)[ids,:2]
                      for foot in plant.feet],axis=1)[:,:,:,plant.legs]
        delta=np.einsum('nfij,nf,ni->nj',jac,force,self.travel[ids])
        result[ids]+=delta*np.minimum(1.,12./np.maximum(.01,abs(delta).max(1)))[:,None]
        return result
    def finish(self, plant, t, q, dq, pos, inv, feet, load, vel, heading, demand):
        self.log = {'feet': [feet], 'load': [load], 'rpy': [inv.inv().as_euler('xyz')]}
        side=np.sign(self.goal[:,1])
        rpy=self.log['rpy'][0]
        if t[0]==0: self.yaw0=rpy[:,2].copy()
        yaw=np.arctan2(np.sin(rpy[:,2]-self.yaw0),np.cos(rpy[:,2]-self.yaw0))
        self.impulse.body=np.column_stack((vel[:,0],side*vel[:,1],vel[:,2],side*rpy[:,0]*5.,
                           rpy[:,1]*5.,side*yaw*20.,(pos[:,2]-.30)*10.,side*plant.angular[:,2]))
        physical_q,physical_dq=q,dq
        right=self.goal[:,1]<0
        reflection=np.ones_like(pos);reflection[right,1]=-1
        q=np.where(right[:,None],mirror_joints(q),q)
        dq=np.where(right[:,None],mirror_joints(dq),dq)
        demand=np.where(right[:,None],mirror_joints(demand),demand)
        pos=pos*reflection
        feet=np.where(right[:,None,None],feet[:,[1,0,3,2]],feet)*reflection[:,None]
        load=np.where(right[:,None],load[:,[1,0,3,2]],load)
        vel=vel*reflection
        heading=heading*reflection[:,1]
        # Orientation transforms as S R S, angular velocity as det(S) S omega.
        inv=Rotation.from_matrix(inv.as_matrix()*reflection[:,:,None]*reflection[:,None,:])
        angular=plant.angular*reflection*reflection[:,1,None]
        geometry = None
        initial=t==0.
        self.heading_at_stop[initial]=inv.inv().as_euler('xyz')[initial,2]
        heading=self.heading_at_stop
        xy=feet[:,:,:2]
        loaded=load>1.
        renew=(~self.was_loaded & loaded) | initial[:,None]
        self.foot_start[renew]=xy[renew]
        foot_vel=plant.foot_velocity()[:,:,:2]
        foot_vel=np.where(right[:,None,None],foot_vel[:,[1,0,3,2]],foot_vel)*reflection[:,None,:2]
        diagonal_load=load[:,0]+load[:,3]-load[:,1]-load[:,2]
        old_support=diagonal_load>=0.
        self.loaded_diagonal[initial]=old_support[initial]
        self.impulse.observe_contact((xy-self.foot_start)*loaded[:,:,None],foot_vel)
        self.impulse.observe(t,q,dq,load,self.goal)
        correction=self.impulse(t,self.loaded_diagonal,self.goal)
        geometry=self.impulse.geometry
        if geometry is not None:
            horizon=self.load_params[:,0]+.018*geometry[:,2,2]
            self.params[initial,1]=np.clip(horizon[initial],.015,.14)
        slip_correction=15.*np.clip(foot_vel+24*(xy-self.foot_start),-.8,.8)
        pressure=None
        work_limit=None
        self.was_loaded=loaded
        wrench_origin=pos
        supported_weight=np.full(len(t),192.)
        delay,capture,twist,settling=self.params.T
        u=t-delay
        start=abs(u)<1.e-7
        lanes=np.flatnonzero(u>=-1.e-7)
        yaw=inv.inv().as_euler('xyz')[:,2]-heading
        yaw=np.arctan2(np.sin(yaw),np.cos(yaw))
        rate_z=angular[:,2]
        early=np.flatnonzero((t>=0)&(u<0))
        if len(early):
            adjusted=allocate_braking(demand,q,wrench_origin,feet,inv,load,yaw,rate_z,self.load_params,slip_correction,pressure,work_limit)
            adjusted+=correction
            adjusted=np.where(right[:,None],mirror_joints(adjusted),adjusted)
            adjusted=self.filter_motor_effort(plant,t,early,adjusted,physical_q,physical_dq)
            limited=np.clip(adjusted,np.clip(23.5*(-1-physical_dq/30),-23.5,0),
                            np.clip(23.5*(1-physical_dq/30),0,23.5))
            return limited[early]
        if not len(lanes):
            return
        world_v=inv.inv().apply(vel)
        self.entry[start]=(q+(demand+self.ref['kd']*dq)/self.ref['kp'])[start]
        self.origin[start]=pos[start]
        self.endpoint[start]=pos[start]+capture[start,None]*world_v[start]
        self.endpoint[:,2]=self.ref['body'][2]
        self.anchors[start]=feet[start]
        lighter=load[:,0]+load[:,3] < load[:,1]+load[:,2]
        tie=load[:,0]+load[:,3] == load[:,1]+load[:,2]
        lighter[tie]=True
        self.first[start]=np.column_stack((lighter,~lighter,~lighter,lighter))[start]
        phase=np.clip((u[:,None]-np.where(self.first,0.,.24))/.24,0.,1.)
        if self.impulse is not None and geometry is not None:
            first_time=np.clip(.24+.025*geometry[:,0,2],.12,.32)
            second_time=np.clip(.24+.025*geometry[:,1,2],.13,.32)
            phase=np.where(self.first,np.clip(u[:,None]/first_time[:,None],0,1),
                           np.clip((u-first_time)[:,None]/second_time[:,None],0,1))
        nominal=self.ref['feet']
        nominal=.5*(nominal+nominal[[1,0,3,2]]*[1,-1,1])
        rot=Rotation.from_euler('xyz',np.column_stack((0.*u,0.*u+self.ref['rpy'][1],heading)))
        touchdown=np.broadcast_to(nominal,(len(t),4,3)).copy()
        touchdown[:,:,1]+=.006*np.array([1,-1,1,-1])
        if self.impulse is not None and geometry is not None:
            touchdown[:,:,:2]+=.008*np.clip(geometry[:,:,:2],-4.,4.)
        end=self.endpoint[:,None]+np.einsum('nij,nfj->nfi',rot.as_matrix(),touchdown)
        lift=np.sin(np.pi*phase)**2
        world=self.anchors+(end-self.anchors)*ease(phase)[:,:,None]
        height=.045
        if self.impulse is not None and geometry is not None:
            height=np.clip(.045+.006*geometry[:,3:4,2],.02,.065)
        world[:,:,2]+=height*lift
        # Hold the initial support pair on the floor as the chassis settles.
        center=self.origin+(self.endpoint-self.origin)*ease(u/.42)[:,None]
        rpy=inv.inv().as_euler('xyz')
        yaw=np.arctan2(np.sin(rpy[:,2]-heading),np.cos(rpy[:,2]-heading))
        omega=inv.apply(angular)
        trim=np.clip(twist*(yaw+.04*omega[:,2]),-.16,.16)*ease(u/.10)
        body_ref=Rotation.from_euler('z',-trim)*rot
        local=np.einsum('nji,nfj->nfi',body_ref.as_matrix(),world-center[:,None])
        offset=leg_angles(local)-leg_angles(np.broadcast_to(nominal,local.shape))
        kin=self.ref['joints']+offset.reshape(len(t),12)[:,JOINT_ORDER]
        rate=np.clip((kin-self.previous_goal)/.01,-10,10)
        self.previous_goal=kin
        rate[start]=0.
        weight=1-np.clip(6*lift,0,1)
        accel=np.column_stack((np.clip(30*(center[:,:2]-pos[:,:2])-7*world_v[:,:2],-3,3),
                               9.81+85*(center[:,2]-pos[:,2])-6*world_v[:,2]))
        moment=np.column_stack((-55*rpy[:,0]-5*omega[:,0],
                                -65*(rpy[:,1]-self.ref['rpy'][1])-6*omega[:,1],
                                -65*yaw-7*omega[:,2]))
        effort=support_effort(q,feet,wrench_origin,inv,supported_weight,weight,np.zeros_like(pos),
                              accel,inv.inv().apply(moment))
        fade=1-ease((u-.47)/.12)
        goal=STAND_Q+offset.reshape(len(t),12)[:,JOINT_ORDER]
        goal+=fade[:,None]*(kin-goal+(effort+self.ref['kd']*.9*rate)/self.ref['kp'])
        goal=STAND_Q+(goal-STAND_Q)*(1-ease((u-.49)/.20))[:,None]
        # Close the residual against the measured loaded Stand before release
        # to native gains. This compensates load deflection after the last catch.
        residual=self.ref['joints']-q
        settle=ease((u-.40)/.15)*(1-ease((t-.98)/.15))
        goal+=settle[:,None]*np.clip(settling[:,None]*residual-.07*dq,-.30,.30)
        w=ease(u/.08)[:,None]
        target=(1-w)*self.entry+w*goal
        tau=self.ref['kp']*(target-q)-self.ref['kd']*dq
        adjusted=allocate_braking(tau,q,wrench_origin,feet,inv,load,yaw,rate_z,self.load_params,slip_correction,pressure,work_limit)
        adjusted+=correction
        target+=(1-ease((t-.99)/.14))[:,None]*(adjusted-tau)/self.ref['kp']
        target=np.where(right[:,None],mirror_joints(target),target)
        tau=self.ref['kp']*(target-physical_q)-self.ref['kd']*physical_dq
        adjusted=self.filter_motor_effort(plant,t,lanes,tau,physical_q,physical_dq)
        target+=(adjusted-tau)/self.ref['kp']
        return np.clip(self.ref["kp"]*(target-physical_q)-self.ref["kd"]*physical_dq,
            np.clip(23.5*(-1-physical_dq/30),-23.5,0),np.clip(23.5*(1-physical_dq/30),0,23.5))
