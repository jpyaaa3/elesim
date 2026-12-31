"""Physical foot-target trajectory terminating in the native Stand joint command."""
from enum import IntEnum

import numpy as np
from go2_stop28 import leg_angles
from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q
import go2_flat_ab as ab

# Genesis batched gait motors are joint-major, whereas the public pose map
# is leg-major. Resolve names explicitly at the actuator boundary.
STAND_Q=np.array([GO2_STAND_Q[f'{leg}_{joint}_joint'] for joint in ('hip','thigh','calf')
                  for leg in ('FL','FR','RL','RR')])

# Relative foot goals at 100 ms knots taper to exactly zero before the hold.
KNOTS=np.array([0.,.10,.20,.30,.40,.50,.60])
def neutral():
    return np.zeros((len(KNOTS)-1,4,3))


class BrakeLead:
    """Track the moving first catch up to the start of foot realignment."""
    def __init__(self,records,trim,begin):
        self.records=records
        self.trim=trim
        self.begin=begin

    def effort(self,age,q,dq,nominal):
        tick=np.rint((age-self.begin)*100).astype(int)
        active=(tick>=0)&(tick<self.records.shape[1])
        ids=np.flatnonzero(active)
        if not len(ids):return nominal
        sample=self.records[ids,tick[ids]]
        position,velocity,effort=np.split(sample,3,axis=1)
        phase=tick[ids]/(self.records.shape[1]-1)*2
        knot=np.minimum(phase.astype(int),1)
        frac=(phase-knot)[:,None,None]
        trim=(1-frac)*self.trim[ids,knot]+frac*self.trim[ids,knot+1]
        torque=nominal.copy()
        torque[ids]=effort+45*(position-q[ids])+1.8*(velocity-dq[ids])+60*trim.reshape(-1,12)[:,ab.JOINT_ORDER]
        return torque


class ForefootHandoff(IntEnum):
    DISABLED=0
    LOAD_GATED=1
    FLOOR_REFERENCED=2
    SUPPORT_PRELOAD=3
    UNLOADING_FIRST=4


class StandTrajectory:
    def __init__(self,coefficients,reference,start,direction,feedback=None,blend_s=.11,hold_age=.60,settle=None,front_handoff=False):
        self.coefficients=np.asarray(coefficients)
        self.ref=reference
        self.feedback=feedback
        self.hold_age=hold_age
        self.blend_s=blend_s
        self.start=start
        self.direction=direction
        self.settle=settle
        self.front_handoff=ForefootHandoff(front_handoff)
        if front_handoff and direction>=0:
            raise ValueError("Load-gated forefoot placement belongs to backward braking")

    @property
    def native_age(self):
        return self.hold_age if self.settle is None else self.hold_age+.15

    def goals(self,age,q,dq,demand,feet,load,body,heading,previous_load=None):
        from scipy.spatial.transform import Rotation
        n=len(q); idx=np.arange(n)
        time=age-self.start
        active=time>=-1.e-8
        if not hasattr(self,'begun'):
            self.begun=np.zeros(n,bool)
            self.entry=np.zeros_like(q)
            self.initial_feet=np.zeros_like(feet)
            self.order=np.zeros((n,4),int)
            self.yaw_old=np.zeros(n)
            self.previous_feet=feet.copy()
            self.contact=np.zeros((n,4),bool)
            self.anchor=feet.copy()
            if self.front_handoff:
                self.release_time=np.full(n,np.inf)
                self.loaded_ticks=np.zeros(n,int)
                self.front_lifted=np.zeros(n,bool)
                self.stationary_foot=feet.copy()
                self.entry_height=body[:,2].copy()
        new=active&~self.begun
        rot=Rotation.from_quat(body[:,[4,5,6,3]]).as_matrix()
        yaws=np.arctan2(rot[:,1,0],rot[:,0,0])
        if new.any():
            self.yaw_old[new]=yaws[new]

            self.entry[new]=q[new]+(demand[new]+self.ref['kd']*dq[new])/self.ref['kp']
            local=np.einsum('nji,nfj->nfi',rot[new],feet[new]-body[new,:3][:,None])
            self.initial_feet[new]=local
            # The further of the two forelegs goes first; alternate front/rear
            # and sides to keep the loaded support triangle around the body.
            first=np.argmax(np.linalg.norm(local[:,:2,:2]-self.ref['feet'][None,:2,:2],axis=2),1)
            if self.front_handoff:
                front_load=load[new,:2]
                first=np.argmin(front_load,axis=1)
                if self.front_handoff>=ForefootHandoff.UNLOADING_FIRST and previous_load is not None:
                    # Both feet may carry similar force during double support.
                    # The outgoing foot is the one shedding that load.
                    falling=np.argmin(front_load-previous_load[new,:2],axis=1)
                    first=np.where(front_load.min(1)>10.,falling,first)
                self.stationary_foot[new]=feet[new]
                self.entry_height[new]=body[new,2]
            self.order[new]=np.column_stack((first,3-first,1-first,2+first))
            self.begun|=new
        t=np.maximum(time,0.)
        rank=np.empty_like(self.order)
        rank[idx[:,None],self.order]=np.arange(4)
        u=np.clip((t[:,None]-.105*rank)/.15,0,1)
        if self.front_handoff:
            first=self.order[:,0]
            second=1-first
            pressure=load[idx,first]
            self.front_lifted|=active&(pressure<=1.)
            bearing=active&self.front_lifted&(pressure>=10.)
            self.loaded_ticks=np.where(bearing,self.loaded_ticks+1,0)
            release=(self.loaded_ticks>=2)&np.isinf(self.release_time)
            self.release_time[release]=t[release]
            u[idx,second]=np.clip((t-self.release_time)/.15,0,1)
        w=u*u*(3-2*u)
        goalfeet=self.initial_feet*(1-w[:,:,None])+self.ref['feet']*w[:,:,None]
        goalfeet[:,:,2]+=.055*np.sin(np.pi*u)**2
        knots=self.coefficients.shape[1]
        phase=np.minimum((t*knots/.60).astype(int),knots-1)
        f=np.clip(t*knots/.60-phase,0,1)
        a=self.coefficients[idx,phase];b=self.coefficients[idx,np.minimum(phase+1,knots-1)]
        b=np.where((phase==knots-1)[:,None,None],0.,b)
        trim=(1-f[:,None,None])*a+f[:,None,None]*b
        goalfeet+=trim
        if self.feedback is not None:
            # A body yaw error must rotate the stance targets in the opposite
            # frame. The ground then exerts a restoring moment on the torso.
            yaw_error=np.arctan2(np.sin(yaws-heading),np.cos(yaws-heading))
            yaw_rate=np.arctan2(np.sin(yaws-self.yaw_old),np.cos(yaws-self.yaw_old))/.01
            self.yaw_old=yaws.copy()
            gain=np.asarray(self.feedback)
            weight=np.clip(t/.055,0,1)*np.clip((.60-t)/.12,0,1)
            theta=np.clip(gain[:,0]*yaw_error+gain[:,1]*yaw_rate,-.22,.22)*weight
            goalfeet[:,:,0]-=theta[:,None]*self.ref['feet'][None,:,1]
            goalfeet[:,:,1]+=theta[:,None]*self.ref['feet'][None,:,0]
            if gain.shape[1]>=12:
                # Direct the last landing to a world-fixed footprint. When
                # braking ends the body's origin and the loaded feet must
                # simultaneously match the Stand frame.
                axis=np.column_stack((np.cos(heading),np.sin(heading)))
                side=np.column_stack((-axis[:,1],axis[:,0]))
                endpoint=self.endpoint+gain[:,11,None]*axis
                offset=endpoint-body[:,:2]
                local_shift=np.einsum('nji,nj->ni',rot[:,:2,:2],offset)
                weight_xy=np.sin(np.pi*np.clip(u,0,1))**2
                goalfeet[:,:,:2]+=np.clip(local_shift,-.15,.15)[:,None]*weight_xy[:,:,None]*gain[:,8,None,None]
                # Cancel the horizontal swing-foot velocity at load acceptance.
                vel=(feet-self.previous_feet)/.01
                local_vel=np.einsum('nji,nfj->nfi',rot[:,:2,:2],vel[:,:,:2])
                falling=np.clip(2*u-1,0,1)*(u<1)
                goalfeet[:,:,:2]-=np.clip(local_vel,-.9,.9)*falling[:,:,None]*gain[:,9,None,None]
                # A planted foot receives a short lead to offset residual COM
                # speed late in braking, tapered to the native idle command.
                along=(body[:,7:9]*axis).sum(1)
                goalfeet[:,:,0]+=gain[:,10,None]*along[:,None]*(load>5)*weight[:,None]
                if gain.shape[1]>=33:
                    # A loaded foot can steer the body by pushing on the
                    # floor. An unloaded foot instead has to land in the final
                    # world-aligned footprint, expressed in the rotating body.
                    free=np.clip((12.-load)/11.,0.,1.)
                    if not hasattr(self,'swing_weight'):self.swing_weight=np.zeros_like(free)
                    self.swing_weight+=(free-self.swing_weight)*.33
                    landing=self.swing_weight*np.clip((u-.12)/.48,0,1)*weight[:,None]
                    angle=-(yaw_error+np.clip(yaw_rate,-1.,1.)*gain[:,31])
                    cos=np.cos(angle)[:,None];sin=np.sin(angle)[:,None]
                    x,y=self.ref['feet'][:,:2].T
                    dx=(cos-1)*x-sin*y+theta[:,None]*y
                    dy=sin*x+(cos-1)*y-theta[:,None]*x
                    shift=np.stack((dx,dy),axis=-1)*gain[:,30,None,None]
                    if gain.shape[1]>=34:
                        bias=gain[:,33,None]
                        shift[:,:,0]+=(np.cos(bias)-1)*x-np.sin(bias)*y
                        shift[:,:,1]+=np.sin(bias)*x+(np.cos(bias)-1)*y
                    shift+=np.clip(local_shift,-.045,.045)[:,None]*gain[:,32,None,None]
                    goalfeet[:,:,:2]+=np.clip(shift,-.035,.035)*landing[:,:,None]
            rpy=Rotation.from_matrix(rot).as_euler('xyz')
            z=(-gain[:,2,None]*(rpy[:,0]-self.ref['rpy'][0])[:,None]*self.ref['feet'][None,:,1]
               +gain[:,3,None]*(rpy[:,1]-self.ref['rpy'][1])[:,None]*self.ref['feet'][None,:,0])
            goalfeet[:,:,2]+=weight[:,None]*np.clip(z,-.035,.035)
        if self.feedback is not None and gain.shape[1]>=16:
            contact=(load>1)
            resetting=~(self.contact&contact)|new[:,None]
            self.anchor[resetting]=feet[resetting]
            # A foot awaiting its turn must absorb trunk travel while loaded.
            # Blend toward the registered world contact instead of commanding
            # the waiting foot to follow the walking trunk.
            registered=np.einsum('nji,nfj->nfi',rot,self.anchor-body[:,:3][:,None])
            stance=(u<=0)|(u>=1)
            delta=np.clip(registered[:,:,:2]-goalfeet[:,:,:2],-.12,.12)
            goalfeet[:,:,:2]+=delta*(stance*contact*weight[:,None]*gain[:,12,None])[:,:,None]
            # Provide clearance without prolonging the commanded swing window.
            goalfeet[:,:,2]+=gain[:,14,None]*np.sin(np.pi*u)**2
        if self.front_handoff:
            # Keep the supporting toe at its actual footprint until the opposite
            # toe bears load. Fade the constraint over the subsequent swing.
            support=self.stationary_foot[idx,second].copy()
            support[:,2]-=.003
            local_support=np.einsum('nji,nj->ni',rot,support-body[:,:3])
            if self.front_handoff>=ForefootHandoff.SUPPORT_PRELOAD:
                # A loaded PD leg needs an offset to produce a ground
                # reaction. Fit that deflection while the footprint is fixed.
                local_support+=np.clip(trim[idx,second],[-.025,-.018,-.035],[.025,.018,.006])
            mix=1-w[idx,second,None]
            goalfeet[idx,second]+=mix*(local_support-goalfeet[idx,second])
            if self.front_handoff>=ForefootHandoff.FLOOR_REFERENCED:
                # The torso is still descending when the first forefoot
                # moves. Land at the measured floor height despite this motion.
                floor=self.stationary_foot[idx,second,2]
                u1=np.clip(t/.16,0,1)
                ease=u1*u1*(3-2*u1)
                first_z=(1-ease)*self.stationary_foot[idx,first,2]+ease*(floor-.009)
                first_z+=.014*np.sin(np.pi*u1)**2
                if self.front_handoff>=ForefootHandoff.SUPPORT_PRELOAD:
                    first_z+=np.clip(trim[idx,first,2],-.025,.01)*ease
                world_z=body[:,2]+(rot[:,2]*goalfeet[idx,first]).sum(1)
                approach=np.clip(t/.06,0,1)*(1-w[idx,second])
                goalfeet[idx,first,2]+=approach*(first_z-world_z)/np.maximum(rot[:,2,2],.7)
                # Shorten the loaded hind legs if the chassis rises above its
                # smooth descent toward the measured loaded Stand height.
                descent=np.clip(t/.43,0,1)
                desired_z=self.entry_height+(self.ref['body'][2]-self.entry_height)*descent**2*(3-2*descent)
                shorten=np.clip(.7*(body[:,2]-desired_z)+.025*body[:,9],0,.04)
                goalfeet[:,2:,2]+=shorten[:,None]*np.clip((.5-t)/.09,0,1)[:,None]
        angles=leg_angles(goalfeet)-leg_angles(np.broadcast_to(self.ref['feet'],goalfeet.shape))
        goal=STAND_Q+angles.reshape(n,12)[:,ab.JOINT_ORDER]
        if self.feedback is not None and gain.shape[1]>=16:
            swing=np.sin(np.pi*u)**2
            goal+=np.tile(swing,(1,3))*gain[:,13,None]*(self.ref['joints']-STAND_Q)
            if not hasattr(self,'last_goal'):self.last_goal=goal.copy()
            rate=np.clip((goal-self.last_goal)/.01,-10,10)
            self.last_goal=goal.copy()
            goal+=weight[:,None]*gain[:,15,None]*rate
        w=np.clip(t/self.blend_s,0,1);w=(w*w*(3-2*w))[:,None]
        entry=self.entry if self.blend_s==.11 else q+(demand+self.ref['kd']*dq)/self.ref['kp']
        goal=(1-w)*entry+w*goal
        if self.feedback is not None and self.feedback.shape[1]>=8:
            # Limit shank angle before the front knee approaches the floor.
            # Rotate thigh and calf together at nearly constant foot height.
            g=self.feedback
            p=Rotation.from_matrix(rot).as_euler('xyz')[:,1]
            thigh=q[:,4:6];calf=q[:,8:10]
            beta=thigh+calf
            future=beta+p[:,None]+.035*(dq[:,4:6]+dq[:,8:10])
            correction=np.clip(-g[:,4,None]-future,0,.65)
            theta=np.arccos(np.clip(np.cos(thigh)+np.cos(beta)-np.cos(beta+correction),-1,1))
            dt=np.clip(theta-thigh,-.40,.40)
            goal[:,4:6]+=weight[:,None]*g[:,5,None]*dt
            goal[:,8:10]+=weight[:,None]*g[:,5,None]*(correction-dt)
            # The anchor is renewed only after a measured contact break.
            contact=load>1.
            reset=~(self.contact&contact)|new[:,None]
            self.anchor[reset]=feet[reset]
            self.contact=contact
            velocity=(feet-self.previous_feet)/.01
            self.previous_feet=feet.copy()
            displacement=feet[:,:,:2]-self.anchor[:,:,:2]+.025*np.clip(velocity[:,:,:2],-.6,.6)
            norm=np.linalg.norm(displacement,axis=2)
            excess=np.maximum(0,1-.006/np.maximum(norm,1e-7))*contact
            delta=np.einsum('nji,nfj->nfi',rot[:,:2,:2],displacement)*excess[:,:,None]
            goalfeet[:,:,:2]-=np.clip(delta*g[:,6,None,None],-.04,.04)
            corrected=leg_angles(goalfeet)-leg_angles(np.broadcast_to(self.ref['feet'],goalfeet.shape))
            goal+=weight[:,None]*(corrected-angles).reshape(n,12)[:,ab.JOINT_ORDER]
            # Increase damping during load transfer, tapering fully at Stand.
            goal-=weight[:,None]*np.clip(g[:,7,None]*dq,-.10,.10)
        if self.feedback is not None and gain.shape[1]>=20:
            # Decompose a desired yaw moment into tangential foot reactions
            # about the pressure centroid. Their sum is zero, so the heading
            # correction does not add a fore/aft braking impulse.
            pressure=np.maximum(load-1.,0.)
            if self.hold_age>.60:
                displacement=np.linalg.norm(feet[:,:,:2]-self.anchor[:,:,:2],axis=2)
                pressure*=np.clip((.010-displacement)/.005,.03,1.)
            share=pressure/np.maximum(pressure.sum(1,keepdims=True),1.)
            lever=feet[:,:,:2]-(feet[:,:,:2]*share[:,:,None]).sum(1)[:,None]
            tangent=np.stack((-lever[:,:,1],lever[:,:,0]),axis=-1)
            moment=-gain[:,16]*yaw_error-gain[:,17]*yaw_rate
            drive=np.zeros(n)
            if gain.shape[1]>=30:
                u_force=np.clip(t/self.hold_age,0,1)*4
                knot=np.minimum(u_force.astype(int),3)
                fraction=u_force-knot
                moment+=(1-fraction)*gain[idx,20+knot]+fraction*gain[idx,21+knot]
                drive=(1-fraction)*gain[idx,25+knot]+fraction*gain[idx,26+knot]
            moment=np.clip(moment,-16.,16.)
            reaction=share[:,:,None]*tangent*(moment/np.maximum(.012,(share*(lever**2).sum(2)).sum(1)))[:,None,None]
            # Terminal position and velocity estimate from measured braking
            # state, with no direct force applied to the free body.
            delta=self.endpoint-body[:,:2]
            horizon=np.clip(.96-age,.08,.75)
            needed=delta/horizon[:,None]-body[:,7:9]
            translation=np.clip(needed*gain[:,18,None]+drive[:,None]*axis,-45.,45.)
            reaction+=share[:,:,None]*translation[:,None]
            reaction*=np.minimum(1.,.4*pressure/np.maximum(np.linalg.norm(reaction,axis=2),.01))[:,:,None]
            local=-np.einsum('nji,nfj->nfi',rot[:,:2,:2],reaction)
            fx,fy=local.transpose(2,0,1)
            hip,thigh,calf=q[:,ab.LEG_ORDER].reshape(n,4,3).transpose(2,0,1)
            depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
            xc=-.213*(np.sin(thigh)+np.sin(thigh+calf))
            tau=np.stack(((depth*np.cos(hip)-.0955*np.array([1,-1,1,-1])*np.sin(hip))*fy,
                          -depth*fx+xc*np.sin(hip)*fy,
                          -.213*np.cos(thigh+calf)*fx-.213*np.sin(thigh+calf)*np.sin(hip)*fy),axis=-1)
            fade=np.clip((self.hold_age-t)/.09,0,1)*np.clip((t+.01)/.04,0,1)
            goal+=fade[:,None]*np.clip(tau.reshape(n,12)[:,ab.JOINT_ORDER],-gain[:,19,None],gain[:,19,None])/self.ref['kp']
        hold=t>=self.hold_age-1.e-8
        if self.front_handoff:
            hold &= t>=self.release_time+.15
        goal[hold]=STAND_Q
        if self.settle is not None:
            # Remove residual stance shear before giving the native pose sole
            # control. Each smooth foot offset vanishes with zero slope.
            width=.16
            centers=self.native_age-width*np.array([2.,1.])
            fraction=np.clip(abs(t[:,None]-centers)/width,0.,1.)
            weights=.5+.5*np.cos(np.pi*fraction)
            offset=np.einsum('nk,nkfc->nfc',weights,self.settle)
            nominal=np.broadcast_to(self.ref['feet'],offset.shape)
            trim=leg_angles(nominal+offset)-leg_angles(nominal)
            goal+=trim.reshape(n,12)[:,ab.JOINT_ORDER]
            # A profile with no terminal correction can hand over at the
            # original instant; it already drives the identical native pose.
            has_trim=np.any(self.settle!=0.,axis=(1,2,3))
            hold=np.where(has_trim,t>=self.native_age-1.e-8,hold)
            if self.front_handoff:
                hold &= t>=self.release_time+.15
            goal[hold]=STAND_Q
        return goal,active,hold


def command(plant,q,dq,goal,reference,envs=None):
    # Preserve the gait's 23.5 Nm speed-dependent envelope.
    if envs is not None:q,dq,goal=q[envs],dq[envs],goal[envs]
    kp,kd=reference['kp'],reference['kd']
    tau=np.clip(kp*(goal-q)-kd*dq,np.clip(23.5*(-1-dq/30),-23.5,0),
                np.clip(23.5*(1-dq/30),0,23.5))
    plant.robot.control_dofs_position(q+(tau+kd*dq)/kp,dofs_idx_local=plant.legs,envs_idx=envs)
