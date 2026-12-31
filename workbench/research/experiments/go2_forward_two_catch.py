"""Stop the frozen forward walk using two measured diagonal landings and anchored stance feet."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
import go2_flat_ab as ab
from go2_stop28 import FRONT, LEFT, foot_offsets, leg_angles

DEFAULT=(.22,.25,-.035,.035,.065,1900.,28.,.349,.075,35.,.8)


def frozen_overlay(path):
    if path.suffix != '.npz':
        return json.loads(path.read_text())
    with np.load(path,allow_pickle=False) as model:
        if str(model['format'])!='go2-forward-two-landing-v1':
            raise ValueError('Unknown forward brake profile')
        shapes={'two_catch':(19,), 'catch_shape':(128,), 'joint_tracking':(6,),
                'slip_settings':(8,), 'response_settings':(3,), 'curve':(9,12),
                'K':(55,12,48), 'feed':(55,12), 'target':(55,48), 'scale':(48,)}
        for name,shape in shapes.items():
            if model[name].shape!=shape or not np.isfinite(model[name]).all():
                raise ValueError(f'Invalid forward brake array {name}')
        joints=model['joints']
        if joints.ndim!=2 or joints.shape[0]<221 or joints.shape[1]!=24 or not np.isfinite(joints).all():
            raise ValueError('Invalid brake joint reference')
        fields=('two_catch','catch_shape','joint_tracking','slip_settings','response_settings')
        overlay={name:model[name].tolist() for name in fields}
        if 'short_front' in model:
            transfer=model['short_front']
            if transfer.shape not in ((3,),(4,),(7,),(9,),(10,),(11,)) or not np.isfinite(transfer).all():
                raise ValueError('Invalid first-pair brake settings')
            overlay['short_front']=transfer.tolist()
    return dict(overlay,reference=path.name,curve=path.name,response=path.name)


class ForwardTwoCatch:
    def __init__(self,stop,settings):
        settings=np.array(settings,dtype=float,copy=True)
        self.settings=settings
        self.stop=stop
        self.samples=stop.samples
        self.plant=stop.trial.plant
        self.h=stop.trial.h
        self.t1,self.t2,self.lead1,self.lead2,self.lift,self.spring,self.damping,self.height,self.com,self.kp,self.kd=settings[:,:11].T
        controls=settings[:,11:] if settings.shape[1]>11 else np.tile([1.,0.,0.,.48],(len(settings),1))
        self.anchor_gain,self.integral,self.uniform,self.target_factor=controls[:,:4].T
        self.velocity_ff,self.roll_gain,self.pitch_gain,self.loaded_force=(controls[:,4:8].T if controls.shape[1]>=8 else np.tile([0.,155.,155.,3.],(len(settings),1)).T)
        self.shape=np.zeros((len(settings),14))
        self.stage=np.zeros(len(settings),int)
        self.start_t=np.zeros(len(settings))
        self.landed=np.zeros((len(settings),4),bool)
        self.air=self.landed.copy()
        self.events=np.full((len(settings),2),-1.)
        self.age=-1

    def effort(self,tick,substep,q,dq,nominal,*,angular_velocity=None):
        ages=tick-self.stop.onsets
        if ages.max()<0:
            return nominal
        if not np.all(ages==ages[0]):
            raise ValueError('Two-catch study requires synchronized brake requests')
        t=(2*ages[0]+substep)*.01
        if t==0 and getattr(self,'save_checkpoint',False):
            self.checkpoint=self.plant.scene.get_state()
            self.initial_samples=(self.samples.body[-1].copy(),self.samples.positions[-2].copy(),
                                  self.samples.positions[-1].copy(),self.samples.loads[-1].copy(),nominal.copy())
        body=self.samples.body[-1]
        feet=self.samples.positions[-1]
        vel=(feet-self.samples.positions[-2])/.01
        loads=self.samples.loads[-1]
        pos=body[:,:3]
        rot=Rotation.from_quat(body[:,[4,5,6,3]])
        axis=np.column_stack((np.cos(self.h),np.sin(self.h)))
        side=np.column_stack((-axis[:,1],axis[:,0]))
        if t==0:
            if getattr(self,'onset_adapter',None) is not None:
                from go2_forward_brake_adapter import features, apply
                observed=features(q,dq,body,self.h,feet,vel,loads)
                settings,shape=apply(self.onset_adapter,observed,self.settings,self.shape)
                self.settings[:]=settings
                self.shape[:]=shape
            self.origin=pos.copy()
            self.speed=(body[:,7:9]*axis).sum(1)
            main=loads[:,0]+loads[:,3]>loads[:,1]+loads[:,2]
            self.first=np.where(main[:,None],np.array([False,True,True,False]),np.array([True,False,False,True]))
            self.anchors=feet.copy()
            self.launch=feet.copy()
            self.floor=np.min(feet[:,:,2],axis=1)
            self.ybase=(feet[:,:,:2]*side[:,None]).sum(2)-(pos[:,:2]*side).sum(1)[:,None]
            self.previous=nominal.copy()
            self.anchor_sum=np.zeros_like(feet[:,:,:2])
        schedule=getattr(self,'brake_schedule',None)
        waiting=np.zeros(len(q),bool) if schedule is None else (self.stage==1)&(t<self.start_t+schedule[:,0])
        swing=np.where(self.stage[:,None]==0,self.first,~self.first)&(self.stage[:,None]<2)&~waiting[:,None]
        self.air |= swing&(loads<=1.)
        duration=np.where(self.stage==0,self.t1,self.t2)
        swing_start=self.start_t if schedule is None else self.start_t+(self.stage==1)*schedule[:,0]
        u=np.clip((t-swing_start)/duration,0.,1.)
        touch=swing&self.air&(loads>3)&(u[:,None]>.45)
        new=touch&~self.landed
        self.anchors[new]=feet[new]
        self.landed|=touch
        done=(self.landed|~swing).all(1)&(self.stage<2)&((loads*swing).sum(1)>25)
        done&=((loads>=self.loaded_force[:,None])|~swing).all(1)
        if done.any():
            self.events[done,self.stage[done]]=t
            self.stage[done]+=1
            self.start_t[done]=t
            self.launch[done]=feet[done]
            self.air[done]=False
            self.landed[done]=False
        if schedule is not None:
            waiting=(self.stage==1)&(t<self.start_t+schedule[:,0])
            # The original support starts its second swing from the actual
            # world pose after the measured four-foot load-transfer interval.
            self.launch[waiting]=feet[waiting]
        swing=np.where(self.stage[:,None]==0,self.first,~self.first)&(self.stage[:,None]<2)&~self.landed&~waiting[:,None]
        duration=np.where(self.stage==0,self.t1,self.t2)
        swing_start=self.start_t if schedule is None else self.start_t+(self.stage==1)*schedule[:,0]
        u=np.clip((t-swing_start)/duration,0.,1.)
        distance=self.target_factor*self.speed
        reach=distance[:,None]+.1934*FRONT+np.where(self.stage==0,self.lead1,self.lead2)[:,None]
        dest=self.launch.copy()
        dest[:,:,:2]=self.origin[:,None,:2]+reach[:,:,None]*axis[:,None]+self.ybase[:,:,None]*side[:,None]
        # Front and rear legs have different available stroke on the loaded chassis.
        first_stage=self.stage==0
        shape=self.shape
        reach_trim=np.where(first_stage,shape[:,0],shape[:,1])[:,None]*FRONT
        dest[:,:,:2]+=reach_trim[:,:,None]*axis[:,None]
        transfer=getattr(self,'short_front',None)
        if transfer is not None:
            shortening,early_force,lift_reduction=transfer[:,:3].T
            second_front=(~self.first)&(FRONT>0)
            if transfer.shape[1]>=7:
                dest[:,:,:2]+=transfer[:,4,None,None]*self.first[:,:,None]*axis[:,None]*(self.stage==0)[:,None,None]
            dest[:,:,:2]-=shortening[:,None,None]*second_front[:,:,None]*axis[:,None]*(self.stage==1)[:,None,None]
        phase_controls=None
        if shape.shape[1]>14:
            phase_controls=shape[:,14:32].reshape(len(q),3,6)[np.arange(len(q)),self.stage]
            dest[:,:,:2]+=phase_controls[:,4,None,None]*LEFT[None,:,None]*side[:,None]
        dest[:,:,2]=self.floor[:,None]-.010+np.where(first_stage,shape[:,2],shape[:,3])[:,None]*FRONT
        dest[:,:,2]-=np.clip(t-self.start_t-duration,0,.1)[:,None]*.13
        finish=getattr(self.plant,'stand_finish',None)
        if finish is not None and finish.trajectory is None:
            # Land the second pair near the final Stand footprint while the
            # first diagonal continues braking. The first landing has a shorter
            # reach because the body has not yet covered the stopping distance.
            home=finish.reference['feet']
            final_xy=self.origin[:,:2]+(.48*self.speed-.028)[:,None]*axis
            home_xy=final_xy[:,None]+axis[:,None]*home[None,:,0,None]+side[:,None]*home[None,:,1,None]
            dest[:,:,:2]+=np.where((self.stage==1)[:,None,None],.80,.10)*(home_xy-dest[:,:,:2])
        blend=u**3*(10-15*u+6*u*u)
        deriv=30*u*u*(1-u)**2/duration
        target=self.launch+(dest-self.launch)*blend[:,None,None]
        targetvel=(dest-self.launch)*deriv[:,None,None]
        target[:,:,2]+=self.lift[:,None]*np.sin(np.pi*u[:,None])**2
        targetvel[:,:,2]+=(self.lift*np.pi*np.sin(2*np.pi*u)/duration)[:,None]
        if transfer is not None:
            lower=lift_reduction[:,None]*second_front*(self.stage==1)[:,None]
            target[:,:,2]-=lower*np.sin(np.pi*u[:,None])**2
            targetvel[:,:,2]-=lower*(np.pi*np.sin(2*np.pi*u)/duration)[:,None]
            if transfer.shape[1]>=4:
                # Let the second foreleg descend before completing its forward
                # stroke. The endpoint and endpoint velocity stay continuous.
                power=transfer[:,3]
                v=u**power
                later=v**3*(10-15*v+6*v*v)
                rate=30*v*v*(1-v)**2*power*u**(power-1)/duration
                stride=((dest-self.launch)[:,:,:2]*axis[:,None]).sum(2)
                leg=second_front*(self.stage==1)[:,None]
                target[:,:,:2]+=((later-blend)[:,None]*stride*leg)[:,:,None]*axis[:,None]
                targetvel[:,:,:2]+=((rate-deriv)[:,None]*stride*leg)[:,:,None]*axis[:,None]
        guard=getattr(self,'knee_guard',None)
        if guard is not None:
            # Limit the forward swing to the arc allowed by the shank angle.
            # As the foot descends, the intersection moves forward naturally.
            front_swing=swing&(FRONT>0)
            projected=(target[:,:,:2]-pos[:,None,:2])*axis[:,None]
            along=projected.sum(2)-.1934*FRONT
            depth=np.clip(pos[:,2,None]-target[:,:,2],.10,.42)
            beta_limit=-guard[:,0,None]
            thigh_limit=np.arccos(np.clip(depth/.213-np.cos(beta_limit),-1,1))
            xmax=-.213*(np.sin(thigh_limit)+np.sin(beta_limit))+guard[:,2,None]
            shift=np.where(front_swing,np.minimum(xmax-along,0.),0.)
            target[:,:,:2]+=shift[:,:,None]*axis[:,None]
            if t==0:self.last_limited=target.copy()
            dv=np.clip((target-self.last_limited)/.01,-3.,3.)
            self.last_limited=target.copy()
            targetvel=np.where((front_swing&(shift<0))[:,:,None],dv,targetvel)
        force=(target-feet)*self.spring[:,None,None]+(targetvel-vel)*self.damping[:,None,None]
        # Constrained wrench through stance feet. Redistribute the desired
        # vertical pressure and yaw moment over the measured support polygon.
        support=~swing
        weights=support*(.15+.85*np.clip(loads/35,0,1))
        weights=np.where((self.stage==2)[:,None],weights*(1-self.uniform[:,None])+support*self.uniform[:,None],weights)
        weights/=np.maximum(weights.sum(1,keepdims=True),.01)
        r=feet-pos[:,None,:]
        time=np.clip(t/.96,0,1)
        profile=2*time-time*time
        destxy=self.origin[:,:2]+(distance*profile)[:,None]*axis
        destxy+=shape[:,11,None]*np.sin(np.pi*time)**2*axis
        destxy+=shape[:,12,None]*np.sin(2*np.pi*time)*side
        moments_bias=shape[:,13]*np.sin(np.pi*np.clip(t/.45,0,1))
        desired_v=self.speed[:,None]*(1-time)*axis
        acc=30*(destxy-pos[:,:2])+9*(desired_v-body[:,7:9])
        if t<.96: acc-=self.speed[:,None]*axis/.96
        if transfer is not None and transfer.shape[1]>=11:
            # Integrate a single smooth loss of speed from measured first
            # touchdown. Position, velocity and acceleration share one profile.
            age=np.maximum(t-self.events[:,0],0.)
            u_brake=np.clip(age/.44,0.,1.)
            amplitude=transfer[:,10]*(self.events[:,0]>=0)
            dv=-amplitude*np.sin(np.pi*u_brake)**2
            dx=-amplitude*.44*(u_brake/2-np.sin(2*np.pi*u_brake)/(4*np.pi))
            da=-amplitude*np.pi/.44*np.sin(2*np.pi*u_brake)
            acc+=(30*dx+9*dv+da)[:,None]*axis
            destxy+=dx[:,None]*axis
        if schedule is not None:
            # Coast plus constant deceleration has exactly the requested
            # distance. Acceleration, velocity and position agree at both joins.
            duration=np.minimum(schedule[:,1],2*self.target_factor)
            coast=self.target_factor-duration/2
            ramp=np.clip(t-coast,0,duration)
            progress=self.speed*(np.minimum(t,coast)+ramp-.5*ramp*ramp/duration)
            reference=self.origin[:,:2]+progress[:,None]*axis
            reference+=shape[:,12,None]*np.sin(2*np.pi*time)*side
            speed_ref=self.speed*(1-ramp/duration)
            acceleration=-self.speed/duration*((t>=coast)&(t<coast+duration))
            mix=schedule[:,2,None]
            destxy=(1-mix)*destxy+mix*reference
            acc=(1-mix)*acc+mix*(30*(reference-pos[:,:2])+9*(speed_ref[:,None]*axis-body[:,7:9])+acceleration[:,None]*axis)
        height_ref=self.height+shape[:,4]*np.sin(np.pi*np.clip(t/.32,0,1))+shape[:,5]*np.sin(np.pi*np.clip((t-.2)/.45,0,1))
        if phase_controls is not None:
            height_ref+=phase_controls[:,5]*np.sin(np.pi*u)
        F=np.column_stack((19.8*acc,np.clip(19.8*9.81+2200*(height_ref-pos[:,2])-135*body[:,9],65,375)))
        roll,pitch,yaw=rot.as_euler('xyz').T
        ang=self.plant.robot.get_ang().cpu().numpy() if angular_velocity is None else angular_velocity
        err=np.arctan2(np.sin(yaw-self.h),np.cos(yaw-self.h))
        moments=np.column_stack((-self.roll_gain*roll,-self.pitch_gain*pitch,-140*err))-ang*[12,12,12]
        moments[:,1]+=moments_bias
        # Rotate the roll and pitch commands from heading frame into world.
        moments[:,:2]=moments[:,0,None]*axis+moments[:,1,None]*side
        com=np.column_stack((self.com[:,None]*axis,np.zeros(len(q))))
        moments+=np.cross(com,F)
        A=np.zeros((len(q),6,4,3))
        A[:,:3]=np.eye(3)[:,None,:]
        rx,ry,rz=r.transpose(2,0,1)
        A[:,3,:,1]=-rz;A[:,3,:,2]=ry
        A[:,4,:,0]=rz;A[:,4,:,2]=-rx
        A[:,5,:,0]=-ry;A[:,5,:,1]=rx
        A=A.reshape(-1,6,12)
        W=np.repeat(weights,3,axis=1)
        AW=A*W[:,None]
        desired=np.column_stack((F,moments))
        dual=np.linalg.solve(AW@A.transpose(0,2,1)+np.diag([.001]*3+[.001]*3),desired[:,:,None])
        reaction=(W*(A.transpose(0,2,1)@dual)[:,:,0]).reshape(-1,4,3)
        reaction[:,:,2]=np.clip(reaction[:,:,2],0,230)
        reaction[:,:,:2]*=np.minimum(1,.65*reaction[:,:,2]/np.maximum(np.linalg.norm(reaction[:,:,:2],axis=2),.001))[:,:,None]
        stance=-reaction
        error=self.anchors[:,:,:2]-feet[:,:,:2]
        self.anchor_sum=np.where(support[:,:,None],np.clip(self.anchor_sum+.01*error,-.03,.03),0.)
        stance[:,:,:2]+=(self.spring*self.anchor_gain)[:,None,None]*error-self.damping[:,None,None]*vel[:,:,:2]
        stance[:,:,:2]+=self.integral[:,None,None]*self.anchor_sum
        if transfer is not None:
            # Forward actuator effort at a planted foot produces a rearward
            # ground reaction. Fade it at the end of the first support interval.
            loaded=loads*self.first
            share=loaded/np.maximum(loaded.sum(1,keepdims=True),1.)
            age=np.maximum(t-self.events[:,0],0.)
            pulse=np.sin(np.pi*np.clip(age/.28,0.,1.))**2*(self.stage==1)
            stance[:,:,:2]+=(early_force*pulse)[:,None,None]*share[:,:,None]*axis[:,None]
        force=np.where(swing[:,:,None],force,stance)
        capture=getattr(self,'capture_settings',None)
        if capture is not None:
            # A fast first contact of the second pair rolls the chassis onto
            # the opposite front foot. Synchronise descent before loading it.
            age=t-self.events[:,0]
            second=(~self.first)&(self.events[:,0,None]>=0)
            approach=np.clip((age-.085)/.07,0,1)
            gap=np.maximum(feet[:,:,2]-self.floor[:,None],0)
            remaining=np.maximum(capture[:,1]-age,.025)
            vz=-np.clip(gap/remaining[:,None]+capture[:,2,None],.03,1.25)
            vz+=capture[:,4,None]*FRONT
            active=second&(self.stage[:,None]==1)&~self.landed
            added_z=capture[:,0,None]*(vz-vel[:,:,2])*approach[:,None]*active
            # Soften the first few loaded samples, giving the partner foot
            # time to take its share of weight through its own ground contact.
            if t==0:self.last_air_time=np.zeros_like(loads)
            self.last_air_time=np.where(loads<1.,t,self.last_air_time)
            blend=np.clip(1-(t-self.last_air_time)/.07,0,1)
            window=(self.stage==1)|((self.stage==2)&(t-self.events[:,1]<.14))
            added_z+=capture[:,3,None]*np.maximum(loads-55,0)*blend*second*window[:,None]
            roll_rate=(ang[:,:2]*axis).sum(1)
            roll_window=np.exp(-.5*((age-.30)/.10)**2)*(self.events[:,0]>=0)
            added_z+=capture[:,5,None]*LEFT*roll_rate[:,None]*roll_window[:,None]*support
            force[:,:,2]+=np.clip(added_z,-80.,80.)
        local=np.einsum('nji,nfj->nfi',rot.as_matrix(),force)
        fx,fy,fz=local.transpose(2,0,1)
        hip,thigh,calf=np.moveaxis(q[:,ab.LEG_ORDER].reshape(-1,4,3),-1,0)
        sh,ch=np.sin(hip),np.cos(hip)
        depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
        xc=-.213*(np.sin(thigh)+np.sin(thigh+calf))
        tau=np.stack(((depth*ch-.0955*LEFT*sh)*fy+(.0955*LEFT*ch+depth*sh)*fz,
                      -depth*fx+xc*(sh*fy-ch*fz),
                      -.213*np.cos(thigh+calf)*fx-.213*np.sin(thigh+calf)*(sh*fy-ch*fz)),axis=-1)
        # Resolve each planned foothold against the braking torso trajectory.
        # This supplies a restorative leg posture even when a support unloads.
        ref_feet=np.where(swing[:,:,None],target,self.anchors)
        relxy=ref_feet[:,:,:2]-destxy[:,None]
        local_ref=np.stack(((relxy*axis[:,None]).sum(2),(relxy*side[:,None]).sum(2),
                            ref_feet[:,:,2]-height_ref[:,None]),axis=-1)
        ik=np.clip(leg_angles(local_ref).reshape(-1,12),self.stop.lo,self.stop.hi)[:,ab.JOINT_ORDER]
        if t==0:self.last_ik=ik.copy()
        dqref=np.clip((ik-self.last_ik)/.01,-14.,14.)
        self.last_ik=ik.copy()
        out=tau.reshape(-1,12)[:,ab.JOINT_ORDER]+self.kp[:,None]*(ik-q)-self.kd[:,None]*(dq-self.velocity_ff[:,None]*dqref)
        # A point-foot Go2 rolls on its curved sole as the shank rotates.
        # Limit the shank pitch excursion of each continuously planted foot.
        beta=thigh+calf+pitch[:,None]
        if t==0:
            self.beta0=beta.copy()
            self.was_contact=loads>1.
            self.last_beta=beta.copy()
        contact=loads>1.
        self.beta0=np.where(~self.was_contact|~contact,beta,self.beta0)
        self.was_contact=contact
        db=(beta-self.last_beta)/.01
        self.last_beta=beta.copy()
        excess=beta-self.beta0
        shank=-shape[:,6,None]*excess-shape[:,7,None]*db
        shank*=support*contact
        extra=np.zeros_like(tau)
        extra[:,:,1]=extra[:,:,2]=shank
        # Cancel the initial forward roll during each load transfer with a
        # measured-pressure-dependent tangential effort through the stance leg.
        stage_id=np.minimum(self.stage,2)
        lag=shape[np.arange(len(q)),8+stage_id]
        pull=-lag[:,None]*loads*support
        if phase_controls is not None:
            pull+=phase_controls[:,0,None]*FRONT*loads*support
            lateral=(phase_controls[:,1,None]*LEFT+phase_controls[:,2,None])*loads*support
            extra[:,:,0]+=(depth*ch-.0955*LEFT*sh)*lateral
            extra[:,:,1]+=sh*xc*lateral
            extra[:,:,2]-=.213*np.sin(thigh+calf)*sh*lateral
            twist=-phase_controls[:,3,None]*FRONT*excess*support*contact
            extra[:,:,1]+=twist
            extra[:,:,2]+=twist
        extra[:,:,1]+=-depth*pull
        extra[:,:,2]+=-.213*np.cos(thigh+calf)*pull
        out+=extra.reshape(-1,12)[:,ab.JOINT_ORDER]
        if shape.shape[1]>32:
            # Force residuals are interpolated in the measured landing stage.
            # Each pair has its own fore/aft and lateral load transfer profile.
            nodes=shape[:,32:104].reshape(len(q),3,3,8)
            phase=np.minimum(1.,np.where(self.stage==2,(t-self.start_t)/.55,u))*2
            node=np.minimum(phase.astype(int),1)
            a=np.arange(len(q))
            blend_phase=(phase-node)[:,None]
            correction=(1-blend_phase)*nodes[a,self.stage,node]+blend_phase*nodes[a,self.stage,node+1]
            residual=correction.reshape(-1,4,2)
            # Cartesian efforts applied through the same bounded joint actuators.
            xeff,yeff=residual.transpose(2,0,1)
            delta=np.stack(((depth*ch-.0955*LEFT*sh)*yeff,-depth*xeff+xc*sh*yeff,
                            -.213*np.cos(thigh+calf)*xeff-.213*np.sin(thigh+calf)*sh*yeff),axis=-1)
            out+=delta.reshape(-1,12)[:,ab.JOINT_ORDER]
        if shape.shape[1]>104:
            # Use measured movement during a continuous contact to oppose rolling
            # as the sole approaches its travel budget. Both torque channels
            # matter: the shank can roll even with negligible tangential force.
            if t==0:
                self.loaded_anchor=feet.copy()
                self.last_loaded=contact.copy()
            changed=~contact|~self.last_loaded
            self.loaded_anchor[changed]=feet[changed]
            self.last_loaded=contact.copy()
            displacement=feet[:,:,:2]-self.loaded_anchor[:,:,:2]
            amplitude=np.linalg.norm(displacement,axis=2)
            factor=np.clip((amplitude-.002)/.005,0,1)*contact
            ahead=np.sum(displacement*axis[:,None],axis=2)*factor
            across=np.sum(displacement*side[:,None],axis=2)*factor
            gain=shape[:,104:128].reshape(len(q),3,2,4)[np.arange(len(q)),self.stage]
            gain=gain[:,(FRONT<0).astype(int),:]
            fx=-gain[:,:,0]*ahead
            fy=-gain[:,:,1]*across
            twist=-gain[:,:,2]*ahead
            extra=np.stack(((depth*ch-.0955*LEFT*sh)*fy+gain[:,:,3]*across,
                -depth*fx+xc*sh*fy+twist,-.213*np.cos(thigh+calf)*fx-.213*np.sin(thigh+calf)*sh*fy+twist),axis=-1)
            out+=extra.reshape(-1,12)[:,ab.JOINT_ORDER]
        if shape.shape[1]>128:
            # Shape the normal impulse separately for all four legs; forward
            # and rear contacts have different velocities when they land.
            knots=shape[:,128:176].reshape(len(q),3,4,4)
            phase=np.minimum(1.,np.where(self.stage==2,(t-self.start_t)/.55,u))*3
            node=np.minimum(phase.astype(int),2)
            a=np.arange(len(q))
            weight=(phase-node)[:,None]
            fz=(1-weight)*knots[a,self.stage,node]+weight*knots[a,self.stage,node+1]
            vertical=np.stack(((.0955*LEFT*ch+depth*sh)*fz,-xc*ch*fz,
                              .213*np.sin(thigh+calf)*ch*fz),axis=-1)
            out+=vertical.reshape(-1,12)[:,ab.JOINT_ORDER]
        if guard is not None:
            limiting=(FRONT>0)&(beta < -guard[:,0,None])
            knee_effort=guard[:,1,None]*np.maximum(-guard[:,0,None]-beta,0)-2*np.minimum(db,0)
            safety=np.zeros_like(tau)
            safety[:,:,1]=safety[:,:,2]=np.minimum(knee_effort,14.)*limiting
            out+=safety.reshape(-1,12)[:,ab.JOINT_ORDER]
        if transfer is not None and transfer.shape[1]>=9:
            # Rotate the swing shank toward vertical at approximately constant
            # foot height. Raising the knee alone can otherwise drive the toe
            # into the floor or take load from the first diagonal.
            limit,gain=transfer[:,7],transfer[:,8]
            local_beta=thigh+calf
            change=np.clip(-limit[:,None]-beta,0,.50)
            new_beta=local_beta+change
            new_thigh=np.arccos(np.clip(np.cos(thigh)+np.cos(local_beta)-np.cos(new_beta),-1.,1.))
            dthigh=np.clip(new_thigh-thigh,-.35,.35)
            selected_front=np.where((self.stage==0)[:,None],self.first&(FRONT>0),second_front)
            first_gain=transfer[:,9] if transfer.shape[1]>=10 else np.zeros(len(q))
            active=selected_front*(self.stage<2)[:,None]*swing*np.where(self.stage==0,first_gain,1.)[:,None]
            correction=np.zeros_like(tau)
            correction[:,:,1]=active*gain[:,None]*dthigh
            correction[:,:,2]=active*gain[:,None]*(change-dthigh)
            out+=np.clip(correction,-10.,10.).reshape(-1,12)[:,ab.JOINT_ORDER]
        if getattr(self,'record_joints',False) and t<=2.21:
            if t==0:self.joint_history=[]
            self.joint_history.append(np.concatenate((q,dq),axis=1).copy())
        if getattr(self,'joint_reference',None) is not None:
            ref=self.joint_reference[min(round(t*100),len(self.joint_reference)-1)]
            ref=np.broadcast_to(ref,(len(q),24))
            if getattr(self,'reference_map',None) is not None:
                from go2_forward_brake_reference_map import reference_weights
                if t==0:
                    self.reference_weights=reference_weights(self.reference_map,np.column_stack((q,dq)),self.map_settings[:,0])
                target=self.reference_weights@self.reference_map['traces'][min(round(100*t),len(self.joint_reference)-1)]
                ref=ref+self.map_settings[:,1,None]*(target-ref)
            if transfer is not None and transfer.shape[1]>=7:
                phase=np.clip((t-self.events[:,0])/.27,0.,1.)
                active=(self.stage>0)[:,None]*second_front*np.any(transfer[:,5:7]!=0,axis=1)[:,None]
                stride=phase**2*(3-2*phase)
                ankle=foot_offsets(ref[:,:12][:,ab.LEG_ORDER].reshape(-1,4,3))
                ankle[:,:,0]-=transfer[:,5,None]*stride[:,None]*active
                ankle[:,:,2]-=transfer[:,6,None]*np.sin(np.pi*phase[:,None])**2*active
                altered=leg_angles(ankle).reshape(-1,12)[:,ab.JOINT_ORDER]
                mask=np.repeat(active[:,:,None],3,axis=2).reshape(-1,12)[:,ab.JOINT_ORDER]
                offset=(altered-ref[:,:12])*mask
                if t==0:self.old_reference_offset=np.zeros_like(offset)
                ref=ref.copy()
                ref[:,:12]+=offset
                ref[:,12:]+=np.clip((offset-self.old_reference_offset)/.01,-15,15)
                self.old_reference_offset=offset
            gains=self.joint_tracking
            out+=gains[:,:3].repeat(4,axis=1)*(ref[:,:12]-q)
            out+=gains[:,3:].repeat(4,axis=1)*(ref[:,12:]-dq)
        if getattr(self,'response_identification',False) or getattr(self,'response_model',None) is not None:
            from go2_forward_brake_response import effort
            out+=effort(self,t,body,q,dq,feet,loads,ang)
        if getattr(self,'transfer_action',None) is not None or getattr(self,'transfer_rule',None) is not None:
            from go2_forward_brake_transfer_rule import effort
            out+=effort(self,t,feet,vel,axis,side,loads,body,ang,roll,pitch)
        if getattr(self,'slip_settings',None) is not None:
            from go2_forward_brake_impulse import slip_servo
            out+=slip_servo(self,t,feet,vel,axis,side,loads,q)
        if getattr(self,'front_settings',None) is not None:
            from go2_forward_brake_impulse import front_correction
            out+=front_correction(self,t,feet,vel,axis,side,loads,q)
        if getattr(self,'brake_curve',None) is not None:
            from go2_forward_brake_impulse import action
            out+=action(t,self.brake_curve)
        # Other legacy stop bookkeeping also records a handoff. This controller
        # owns the actual stop and only publishes its measured four-foot handoff.
        if t==0:self.capture=np.full(len(q),-1)
        self.capture[(self.capture<0)&(self.stage==2)&(loads>1).all(1)&(np.linalg.norm(body[:,7:9],axis=1)<=.03)]=int(np.ceil(t/.02))
        self.stop.handoff[:]=self.capture
        blend=min(1,(t+.01)/.045)
        return self.previous+(out-self.previous)*blend
