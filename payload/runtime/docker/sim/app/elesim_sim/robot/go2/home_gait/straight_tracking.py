import numpy as np
from .equations import LEG_ORDER, JOINT_ORDER, LEFT, FRONT, STAND_Q, leg_angles

DT=.02
PERIOD=24
REF=STAND_Q[LEG_ORDER]

def bounded_wrench(preferred, capacity, fore, left, requested):
    """Project onto foot-force disks and minimize force/yaw residual.

    Yaw is scaled by a 0.25 m lever. A positive support-function gap proves
    infeasibility even when the iterative allocation has not converged.
    """
    arm=np.stack((-left,fore),axis=-1)/.25
    def wrench(forces):
        return np.column_stack((forces.sum(1),(arm*forces).sum((1,2))))
    def project(forces):
        mag=np.linalg.norm(forces,axis=2)
        return forces*np.minimum(1.,capacity/np.maximum(mag,1e-12))[:,:,None]
    def transpose(vector):
        return vector[:,None,:2]+arm*vector[:,None,2:]
    forces=project(preferred)
    extrapolated=forces
    # Trace(A A^T) bounds the squared spectral norm, even with degenerate support.
    step=1./(8+(arm*arm).sum((1,2)))
    for i in range(64):
        residual=requested-wrench(extrapolated)
        new=project(extrapolated+step[:,None,None]*transpose(residual))
        extrapolated=new+i/(i+3.)*(new-forces)
        forces=new
    residual=requested-wrench(forces)
    error=np.linalg.norm(residual,axis=1)
    direction=residual/np.maximum(error[:,None],1e-12)
    gap=(direction*requested).sum(1)-(capacity*np.linalg.norm(transpose(direction),axis=2)).sum(1)
    return forces,error,gap

def foot_offsets(q):
    hip,thigh,calf=np.moveaxis(q,-1,0)
    x=-.213*(np.sin(thigh)+np.sin(thigh+calf))
    depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
    return np.stack((.1934*FRONT+x,.0465*LEFT+.0955*LEFT*np.cos(hip)+depth*np.sin(hip),
                     .0955*LEFT*np.sin(hip)-depth*np.cos(hip)),axis=-1)

def braking_profile(age,speed,duration):
    """Smooth speed ramp with equal stopping distance at every supported duration."""
    coast=(.96-duration)/2
    time=np.maximum(age,0)*DT
    t=np.clip((time-coast)/duration,0,1)
    weight=1-3*t*t+2*t**3
    rate=(-6*t+6*t*t)/duration
    travel=speed*(np.minimum(time,coast)+duration*(t-t**3+.5*t**4))
    return t,weight,rate,travel

class Stop:
    travel_sign=-1.
    def __init__(self,trial,samples,onsets,method):
        self.trial=trial
        self.samples=samples
        self.onsets=onsets
        self.method=method
        n=len(onsets)
        self.start=np.zeros((n,3))
        self.speed=np.zeros(n)
        self.last=np.zeros((n,4,3))
        self.locked=np.zeros((n,4),bool)
        self.air=np.zeros_like(self.locked)
        self.support=np.zeros_like(self.locked)
        self.stance_anchor=self.last.copy()
        self.ik_bias=np.zeros((n,4,2))
        self.hold_anchor=self.last.copy()
        self.holding=np.zeros(n,bool)
        self.handoff=np.full(n,-1)
        self.phase_offset=np.zeros(n)
        self.lock_tick=34
        self.duration=.96
        self.home=foot_offsets(REF.reshape(4,3))
        self.lo,self.hi=trial.bounds

    def update(self,tick,heading,pos,command,vref,ref,rate,initial,memory,ki,stiffness):
        elapsed=tick-self.onsets
        on=elapsed>=0
        force=np.zeros(len(on))
        if not on.any():
            return command,vref,ref,rate,force
        enter=elapsed==0
        axis=np.stack((np.cos(heading),np.sin(heading)),axis=1)
        velocity=self.samples.body[-1][:,7:9]
        self.start[enter]=pos[enter]
        self.speed[enter]=-self.travel_sign*np.maximum(0,self.travel_sign*(velocity[enter]*axis[enter]).sum(1))
        if self.method=='instant':
            return command,np.where(on,0.,vref),ref,rate,force
        load=self.samples.loads[-1]
        contact=load>1.
        feet=self.samples.positions[-1]
        self.air[enter]=~contact[enter]
        self.air &= ~contact
        t,weight,dw,travel=braking_profile(elapsed,self.speed,self.duration)
        actual=-((pos[:,:2]-self.start[:,:2])*axis).sum(1)
        along=(velocity*axis).sum(1)
        requested=-self.speed*weight
        # Feed forward deceleration, then damp tracking error as load returns to four feet.
        longitudinal=-350.*(travel-actual)-95.*(1-weight)*(along-requested)-23.*self.speed*dw
        force[on]=longitudinal[on]
        vref=np.where(on,self.speed*weight,vref)
        ref0=np.arctan2(np.sin(heading-initial),np.cos(heading-initial))
        # Fade the gait waveform and boundary-integral torque into fixed-heading hold.
        rate=np.where(on,weight*rate+dw*(ref-ref0),rate)
        ref=np.where(on,weight*ref+(1-weight)*(ref0-ki*memory/stiffness),ref)
        gait=foot_offsets((REF+.25*command).reshape(-1,4,3))
        blend=np.where(self.air,1.,weight[:,None])
        stand=self.home.copy()
        stand[:,2]-=.026
        stand[:2,0]-=.053
        if getattr(self,'landings',None) is not None:
            target=self.landings.update(elapsed,heading,pos,self.speed,travel,feet,load,stand,velocity,self.samples.body[-1][:,3:7])
            done=(self.landings.stage==2)&on
            self.locked=self.landings.support & done[:,None]
            ready=done&contact.all(1)&(np.linalg.norm(velocity,axis=1)<=.03)
            engage=ready&~self.holding
            self.handoff[engage]=elapsed[engage]
            self.holding|=ready
            q=np.clip(leg_angles(target).reshape(-1,12),self.lo,self.hi)
            out=command.copy()
            blend_in=np.clip((elapsed[on]+1)/4.,0,1)[:,None]
            out[on]+=blend_in*((q[on]-REF)/.25-out[on])
            return out,vref,ref,rate,force
        target=stand+blend[:,:,None]*(gait-stand)
        # Preserve vertical swing clearance until the final landing.
        lift=np.maximum(gait[:,:,2]-self.home[:,2],0)
        target[:,:,2]+=np.minimum(1-blend,.45)*lift
        # Track the ground location of each loaded foot until its scheduled swing.
        # Lift timing comes from the two diagonals of #28. Actual landing is sensed.
        ph=(tick+self.phase_offset[:,None]+np.array([0,12,12,0]))%PERIOD
        swing=(ph>=8)&(ph<18)
        support=on[:,None]&contact&~swing
        arriving=support&~self.support
        self.stance_anchor[arriving]=feet[arriving]
        self.support=support
        new=(elapsed>=self.lock_tick)[:,None]&contact&~self.locked
        self.last[new]=feet[new]
        self.locked|=new
        ready=(elapsed*DT>=(.96+self.duration)/2-1e-10)&self.locked.all(1)&contact.all(1)&(np.linalg.norm(velocity,axis=1)<=.03)
        engage=ready&~self.holding
        self.handoff[engage]=elapsed[engage]
        self.hold_anchor[engage]=self.last[engage]
        self.holding|=ready
        world=np.where(self.locked[:,:,None],self.last,self.stance_anchor)
        world=np.where(self.holding[:,None,None],self.hold_anchor,world)
        # Use the level commanded trunk frame. Feeding actual tilt back into anchored
        # foot IK would remove the stance's restoring pitch/roll stiffness.
        desired=self.start[:,:2]-axis*travel[:,None]
        delta=world[:,:,:2]-desired[:,None]
        relative=np.stack(((delta*axis[:,None]).sum(2),
                           -delta[:,:,0]*axis[:,1,None]+delta[:,:,1]*axis[:,0,None]),axis=2)
        # Keep each stance anchor from the first tick, with a decaying IK offset
        # that preserves the commanded joint target through contact registration.
        registering=(arriving&~self.locked)|new
        self.ik_bias*=.68
        self.ik_bias[registering]=(target[:,:,:2]-relative)[registering]
        target[:,:,:2]=np.where((support|self.locked)[:,:,None],relative+self.ik_bias,target[:,:,:2])
        target[:,:,2]=np.where(self.locked,stand[:,2],target[:,:,2])
        # In hold, keep the registered support polygon and restore the commanded stop point.
        force[self.holding]=-320.*(travel[self.holding]-actual[self.holding])-58.*along[self.holding]
        q=np.clip(leg_angles(target).reshape(-1,12),self.lo,self.hi)
        out=command.copy()
        out[on]=((q[on]-REF)/.25).astype('f')
        return out,vref,ref,rate,force

def rear_brake_forces(normal,rx,ry,speed_fraction,transfer,yaw_moment):
    """Redistribute force using the loaded front and rear contact centroids."""
    front=normal*(FRONT>0)
    rear=normal*(FRONT<0)
    nf=front.sum(1)
    nr=rear.sum(1)
    pair=rear/np.maximum(nr[:,None],1.)-front/np.maximum(nf[:,None],1.)
    authority=np.minimum(nr,nf)*speed_fraction
    dx=pair*(transfer*authority)[:,None]
    lever=(pair*rx).sum(1)
    moment=(ry*dx).sum(1)+yaw_moment
    lateral=np.clip(moment/np.minimum(lever,-.12),-.45*authority,.45*authority)
    return dx,pair*lateral[:,None]

class SupportedStop(Stop):
    """Compensate support torques and foot motion while the original ramp closes."""
    def __init__(self,trial,samples,onsets,method,settings,gait,adaptive_rear=False):
        super().__init__(trial,samples,onsets,method)
        self.settings=np.broadcast_to(settings,(len(onsets),len(settings[0])))
        self.was_loaded=np.zeros_like(self.locked)
        self.contact_origin=self.last.copy()
        self.gait=gait
        self.adaptive_rear=adaptive_rear
        self.entry_z=np.zeros(len(onsets))
        self.lock_tick=self.settings[:,7]
        self.duration=self.settings[:,8]

    def update(self,tick,heading,pos,command,vref,ref,rate,initial,memory,ki,stiffness):
        age=tick-self.onsets
        pace=self.settings[:,6]
        self.phase_offset+=(pace-1)*np.clip(age/8.,0,1.)
        fast=(age>=0)&(pace!=1)
        if fast.any():
            ph=(tick+self.phase_offset[fast])%PERIOD
            lo=np.floor(ph).astype(int)
            weight=(ph-lo)[:,None]
            if self.gait.ndim==3:
                lanes=np.flatnonzero(fast)
                q=(1-weight)*self.gait[lanes,lo]+weight*self.gait[lanes,(lo+1)%PERIOD]
            else:
                q=(1-weight)*self.gait[lo]+weight*self.gait[(lo+1)%PERIOD]
            feet=foot_offsets(q.reshape(-1,4,3))
            # For the same approach speed, higher step frequency needs a shorter stride.
            shortening=1+(pace[fast]-1)*np.clip(age[fast]/8.,0,1.)
            feet[:,:,0]=self.home[:,0]+(feet[:,:,0]-self.home[:,0])/shortening[:,None]
            q=leg_angles(feet).reshape(-1,12)
            retimed=command.copy()
            retimed[fast]=(q-REF)/.25
            command=retimed
        cmd,vref,ref,rate,force=super().update(tick,heading,pos,command,vref,ref,rate,initial,memory,ki,stiffness)
        on=age>=0
        if not on.any():
            return cmd,vref,ref,rate,force
        kxy,dxy,gravity,kpos,dvel,brake=self.settings[:,:6].T
        feet=self.samples.positions[-1]
        load=self.samples.loads[-1]
        active=(load>1.)&on[:,None]
        touch=active&~self.was_loaded
        self.contact_origin[touch]=feet[touch]
        self.was_loaded=active
        # Commanded body wrench acts through the original controller. A separate
        # foot spring cancels stance-foot movement, including outward stance spread.
        displacement=self.contact_origin[:,:,:2]-feet[:,:,:2]
        foot_velocity=(feet[:,:,:2]-self.samples.positions[-2][:,:,:2])/.01
        fxy=kxy[:,None,None]*displacement-dxy[:,None,None]*foot_velocity
        phase=(tick+self.phase_offset[:,None]+np.array([0,12,12,0]))%PERIOD
        stance=(phase<8)|(phase>=18)|self.locked
        if getattr(self,'landings',None) is not None:
            stance=self.landings.support
        fxy*= (active&stance)[:,:,None]
        h=heading[:,None]
        fx=fxy[:,:,0]*np.cos(h)+fxy[:,:,1]*np.sin(h)
        fy=-fxy[:,:,0]*np.sin(h)+fxy[:,:,1]*np.cos(h)
        # Anticipate rearward foot motion during approach, then remove the bias at zero speed.
        along_speed=(self.samples.body[-1][:,7]*np.cos(heading)+self.samples.body[-1][:,8]*np.sin(heading))
        bias=-self.travel_sign*np.clip(self.travel_sign*along_speed/.75,0,1)[:,None]*self.settings[:,11,None]
        fx+=load*bias*active*stance
        if self.settings.shape[1]>=15:
            # Transfer longitudinal effort from rear to front, conserving the
            # total. On diagonal support cancel the resulting yaw couple using
            # opposite lateral forces at the front and rear contact centroids.
            transfer, yaw_gain, yaw_damping=self.settings[:,12:15].T
            body=self.samples.body[-1]
            w,x,y,z=body[:,3:7].T
            yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            heading_error=np.arctan2(np.sin(yaw-heading),np.cos(yaw-heading))
            yaw_rate=self.trial.angular[:,2]
            normal=load*active
            rel=feet[:,:,:2]-pos[:,None,:2]
            rx=rel[:,:,0]*np.cos(h)+rel[:,:,1]*np.sin(h)
            ry=-rel[:,:,0]*np.sin(h)+rel[:,:,1]*np.cos(h)
            if self.adaptive_rear:
                # A rear foot already moving backward needs forward shear, while
                # a front foot moving backward has less reserve for extra braking.
                projected=(displacement[:,:,0]*np.cos(h)+displacement[:,:,1]*np.sin(h)
                           -.035*(foot_velocity[:,:,0]*np.cos(h)+foot_velocity[:,:,1]*np.sin(h)))
                def loaded_mean(mask):
                    weights=normal*mask
                    return (weights*projected).sum(1)/np.maximum(weights.sum(1),1.)
                difference=loaded_mean(FRONT<0)-loaded_mean(FRONT>0)
                transfer=transfer*np.clip(difference/.007,-1.,2.)
            dx,dy=rear_brake_forces(normal,rx,ry,np.clip(self.travel_sign*along_speed/.40,0,1),
                                    -self.travel_sign*transfer,yaw_gain*heading_error+yaw_damping*yaw_rate)
            fx+=dx
            fy+=dy
        cap=np.minimum(1.,.75*load/np.maximum(np.hypot(fx,fy),1.e-8))
        fx*=cap
        fy*=cap
        if getattr(self,'shear_caps',None) is not None:
            self.support_xy=np.stack((fx,fy),axis=-1)
            # Apply the two horizontal force commands together in the outer Jacobian.
            allocate=(age>=0)&(age<=42)
            fx[allocate]=0.
            fy[allocate]=0.
        _,weight,rate_weight,travel=braking_profile(age,self.speed,self.duration)
        smooth=1-weight
        # Body weight used to require PD tracking error in each loaded leg. Add
        # an explicit downward foot force in proportion to the measured support.
        weights=load/np.maximum(load.sum(1,keepdims=True),1.)
        gravity_force=gravity*19.8*9.81*smooth
        if getattr(self,'landings',None) is not None:
            gravity_force=gravity*19.8*9.81*np.maximum(smooth,.85*np.clip(age/3.,0,1))
        fz=-weights*gravity_force[:,None]*active
        plant=self.trial.plant
        angles,rates=(plant.sample.q,plant.sample.dq)
        q=angles[:,LEG_ORDER].reshape(-1,4,3)
        hip,thigh,calf=np.moveaxis(q,-1,0)
        sh,ch=np.sin(hip),np.cos(hip)
        xc=-.213*(np.sin(thigh)+np.sin(thigh+calf))
        depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
        load_control=self.settings[:,10,None]*np.clip(age[:,None]/7.,0,1)*active*stance
        # During static support the position servo recovers its full authority.
        load_control*=np.clip((48-age[:,None])/14.,0,1)
        self.entry_z[age==0]=pos[age==0,2]
        if np.any(load_control):
            body=self.samples.body[-1]
            w,x,y,z=body[:,3:7].T
            roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
            pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
            omega=plant.angular
            wx=omega[:,0]*np.cos(heading)+omega[:,1]*np.sin(heading)
            wy=-omega[:,0]*np.sin(heading)+omega[:,1]*np.cos(heading)
            moment_x=-100*roll-7*wx
            moment_y=-105*pitch-8*wy
            offsets=foot_offsets(q)
            rx=offsets[:,:,0]
            ry=offsets[:,:,1]
            # Allocate a vertical wrench in the current support polygon. A damped
            # solve also handles a single support or a line of two support feet.
            A=np.stack((np.ones_like(rx),ry,-rx),axis=1)
            weighted=A*weights[:,None,:]
            total=np.clip(19.8*9.81+2200*(self.entry_z-pos[:,2])-145*body[:,9],80,360)
            base_force=weights*total[:,None]
            desired=np.stack((total,moment_x,moment_y),axis=1)
            residual=desired-np.einsum('nif,nf->ni',A,base_force)
            covariance=weighted@A.transpose(0,2,1)+np.diag([.002,.004,.004])
            dual=np.linalg.solve(covariance,residual[:,:,None])[:,:,0]
            distributed=np.maximum(0,base_force+np.einsum('nif,ni->nf',weighted,dual))
            fz=(1-load_control)*fz-load_control*distributed
        if self.settings.shape[1]>=16:
            # When braking ends, share the pitch damping between axles. Using
            # equal opposite vertical efforts preserves the total support force.
            omega=plant.angular
            pitch_rate=-omega[:,0]*np.sin(heading)+omega[:,1]*np.cos(heading)
            front=weights*(FRONT>0)
            rear=weights*(FRONT<0)
            pair=rear/np.maximum(rear.sum(1)[:,None],1e-6)-front/np.maximum(front.sum(1)[:,None],1e-6)
            lever=-(pair*(rel[:,:,0]*np.cos(h)+rel[:,:,1]*np.sin(h))).sum(1)
            margin=.30*np.minimum(normal[:,:2].sum(1),normal[:,2:].sum(1))
            effort=self.settings[:,15]*pitch_rate*smooth/np.maximum(lever,.12)
            fz+=pair*np.clip(effort,-margin,margin)[:,None]
        tau=np.stack(((depth*ch-.0955*LEFT*sh)*fy+(.0955*LEFT*ch+depth*sh)*fz,
                      -depth*fx+xc*(sh*fy-ch*fz),
                      -.213*np.cos(thigh+calf)*fx-.213*np.sin(thigh+calf)*(sh*fy-ch*fz)),axis=-1)
        if self.settings.shape[1]==17:
            # Remove residual leg kinetic energy after the final contacts lock.
            # Front/rear damping follows the supported load on each foot.
            damping=self.settings[:,16,None]*self.locked*active*np.clip(load/50.,0.,1.)
            tau-=damping[:,:,None]*rates[:,LEG_ORDER].reshape(-1,4,3)
        out=cmd.copy()
        goal=((REF+.25*out).reshape(-1,4,3)*(1.-load_control[:,:,None])+q*load_control[:,:,None]).reshape(-1,12)+tau.reshape(-1,12)/50.
        out[on]=((np.clip(goal,self.lo,self.hi)[on]-REF)/.25).astype('f')
        if np.any(self.settings[:,9]):
            # Transition toward the command heading as the stepping rate diverges
            # from the cruise waveform. The same endpoints are scored for every method.
            blend=np.clip(age/10.,0,1.)*self.settings[:,9]
            desired=np.arctan2(np.sin(heading-initial),np.cos(heading-initial))-ki*memory/stiffness
            ref+=(desired-ref)*blend
            rate*=1-blend
        axis=np.column_stack((np.cos(heading),np.sin(heading)))
        along=(self.samples.body[-1][:,7:9]*axis).sum(1)
        back=-((pos[:,:2]-self.start[:,:2])*axis).sum(1)
        force+=on*(kpos*(back-travel)-dvel*(along+vref)-brake*self.speed*rate_weight)
        return out,vref,ref,rate,force

def middle_wave(phase, mean_shift, cosine, sine):
    """Angle and physical angular rate of a correction with flat, zero endpoints."""
    c1,c2=np.cos(phase),np.cos(2*phase)
    s1,s2=np.sin(phase),np.sin(2*phase)
    angle=mean_shift*(1-c1)+cosine*(c1-c2)+sine*(s1-.5*s2)
    rate=(2*np.pi/.48)*(mean_shift*s1+cosine*(-s1+2*s2)+sine*(c1-c2))
    return angle,rate

def terminal_pulse(phase, amplitude):
    """Zero-area second-half pulse with zero angle and rate at the handoff."""
    u=2*(phase-np.pi)
    active=(phase>np.pi)
    angle=amplitude*np.sin(u)**3
    rate=amplitude*(4*np.pi/.48)*3*np.sin(u)**2*np.cos(u)
    return active*angle,active*rate

class PlanarTracking:
    def __init__(self, trial, settings, kp, stop=None):
        self.stop = stop
        self.trial = trial
        self.params = settings
        self.wave = self.params[:,12:]
        self.params = self.params[:,:12]
        self.active = np.any(self.params != 0.,axis=1)
        self.kp = kp
        self.lo,self.hi = trial.bounds

    def __call__(self,tick,quat,heading,command):
        plant=self.trial.plant
        position=plant.sample.pos
        w,x,y,z=quat.T
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        if tick==0:
            self.origin=position.copy()
            self.initial=yaw.copy()
            self.previous=yaw.copy()
            self.memory=np.zeros_like(yaw)
            self.angle_sum=np.zeros_like(yaw)
            self.mean_trim=np.zeros_like(yaw)
            return command
        angle=np.arctan2(np.sin(yaw-self.initial),np.cos(yaw-self.initial))
        rate=np.arctan2(np.sin(yaw-self.previous),np.cos(yaw-self.previous))/.02
        self.previous=yaw.copy()
        stiffness,damping,ky,kv,kx,ref_speed,amp,lead,bias,first,second,ki=self.params.T
        phase=2*np.pi*(tick%PERIOD)/PERIOD
        if tick%PERIOD==0:
            self.memory=np.clip(self.memory-angle,-.3,.3)
        # The boundary integral aligns successive strides, while the periodic target allows yaw swing.
        ref=amp*np.sin(phase)+lead*(1-np.cos(phase))
        ref_rate=(2*np.pi/.48)*(amp*np.cos(phase)+lead*np.sin(phase))
        ref+=bias+np.where(tick<PERIOD,first,np.where(tick<2*PERIOD,second,0.))
        if self.wave.shape[1]:
            # All corrections and their slopes vanish at phase zero. The shape terms
            # have zero mean, so tuning them preserves the first target's zero mean.
            gain=self.wave[:,0]
            self.angle_sum+=np.arctan2(np.sin(yaw-heading),np.cos(yaw-heading))
            if tick%PERIOD==0:
                self.mean_trim=np.clip(self.mean_trim-gain*self.angle_sum/PERIOD,-.12,.12)
                self.angle_sum.fill(0)
            stage=min(tick//PERIOD,2)
            mean_shift=-(lead+bias+(first if stage==0 else second if stage==1 else 0.))+self.mean_trim
            cosine=self.wave[:,1+2*stage]
            sine=self.wave[:,2+2*stage]
            offset,offset_rate=middle_wave(phase,mean_shift,cosine,sine)
            ref+=offset
            ref_rate+=offset_rate
            if self.wave.shape[1]==9 and stage<2 and phase>np.pi:
                # Opposite lobes in the second half change the approach to handoff
                # without shifting the mean, angle, or slope at either endpoint.
                offset,offset_rate=terminal_pulse(phase,self.wave[:,7+stage])
                ref+=offset
                ref_rate+=offset_rate
        if self.stop is not None:
            command,ref_speed,ref,ref_rate,correction=self.stop.update(
                tick,heading,position,command,ref_speed,ref,ref_rate,self.initial,self.memory,ki,stiffness)
        torque=stiffness*(ref-angle)+damping*(ref_rate-rate)+ki*self.memory
        delta=position-self.origin
        side=-delta[:,0]*np.sin(heading)+delta[:,1]*np.cos(heading)
        vx,vy,_=plant.sample.world_velocity.T
        along=vx*np.cos(heading)+vy*np.sin(heading)
        cross=-vx*np.sin(heading)+vy*np.cos(heading)
        fx=kx*(-ref_speed*min(tick/24,1.)-along)
        if self.stop is not None:
            fx+=correction
        fy=-ky*side-kv*cross
        # Express horizontal forces in the heading of the body.
        a=yaw-heading
        fx,fy=fx*np.cos(a)+fy*np.sin(a),-fx*np.sin(a)+fy*np.cos(a)
        loads=plant.sample.loads
        wt=loads/np.maximum(loads.sum(1,keepdims=True),1.)
        q=plant.sample.q[:,LEG_ORDER].reshape(-1,4,3)
        hip,thigh,calf=np.moveaxis(q,-1,0)
        sh,ch=np.sin(hip),np.cos(hip)
        foot_x=-.213*(np.sin(thigh)+np.sin(thigh+calf))
        depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
        fore=.1934*FRONT+foot_x
        left=.0465*LEFT+.0955*LEFT*ch+depth*sh
        cx=(wt*fore).sum(1)
        cy=(wt*left).sum(1)
        rx,ry=fore-cx[:,None],left-cy[:,None]
        inertia=(wt*(rx**2+ry**2)).sum(1)
        spin=np.clip((torque-cx*fy+cy*fx)/np.maximum(inertia,.012),-1600,1600)
        # A foot actuator pushes opposite the requested ground reaction.
        ax=-wt*(fx[:,None]-spin[:,None]*ry)
        ay=-wt*(fy[:,None]+spin[:,None]*rx)
        scale=np.minimum(1.,.7*loads/np.maximum(np.hypot(ax,ay),1e-8))
        if getattr(self.stop,'shear_caps',None) is not None:
            age=tick-self.stop.onsets
            braking=(age>=0)&(age<=42)
            if braking.any():
                idx=np.flatnonzero(braking)
                support=self.stop.support_xy[idx]
                preferred=np.stack((ax[idx],ay[idx]),axis=-1)+support
                side_arm=np.stack((-left[idx],fore[idx]),axis=-1)
                request=np.column_stack((-fx[idx],-fy[idx],-torque[idx]/.25))
                request[:,:2]+=support.sum(1)
                request[:,2]+=(side_arm*support).sum((1,2))/.25
                capacity=np.where(loads[idx]>1,loads[idx]*self.stop.shear_caps,0.)
                assigned,error,gap=bounded_wrench(preferred,capacity,fore[idx],left[idx],request)
                self.stop.shear_log[idx,age[idx]]=np.column_stack((error,gap))
                ax[idx],ay[idx]=np.moveaxis(assigned,-1,0)
                scale[idx]=1.
        ax*=scale
        ay*=scale
        # Transpose of the hip/thigh/calf planar foot Jacobian at the measured pose.
        jt=np.stack(((depth*ch-.0955*LEFT*sh)*ay,
                     -depth*ax+sh*foot_x*ay,
                     -.213*np.cos(thigh+calf)*ax-.213*sh*np.sin(thigh+calf)*ay),axis=-1)
        goals=REF+.25*command
        updated=np.clip(goals+jt.reshape(-1,12)/self.kp,self.lo,self.hi)
        out=command.copy()
        out[self.active]=((updated[self.active]-REF)/.25).astype('f')
        return out
