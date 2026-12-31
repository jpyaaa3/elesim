"""Matched, phase-complete deterministic stop evaluation of the centered #28 gait."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import go2_flat_ab as ab

from go2_cts_batch import foot_sample
from go2_cts_half_stride_ppo import PERIOD, REF, limits, tables
from go2_knee_entry import build_knee_trial
from go2_path28_wrench import FRONT, LEFT, PlanarTracking

DT=.02
ONSET=6*PERIOD
WINDOW=110  # 1.2 s deadline plus 1 s hold
CYCLES=12
# Put two distinct phases in the first eight lanes for the recorded comparison.
PHASE=np.r_[0,12,1:12,13:24]
SHEAR_CAPS=(0.7072985291481018,0.7072985291481018,0.6716503143310548,0.6716503143310548)
SUPPORTED_DEFAULT=(1100,18,.7,1150,65,8,1.7,31,.72,0,.35,.18)
BANKS=[(78,84),(92,99),(87,96)]
# (CTS source, idle ticks, stop phase) on the centered 24-tick gait.
ACCEPTED_CASES={
    'best-heading': (1,78,12),
    'least-slip': (1,96,12),
    '1-99-0': (1,99,0),
    '1-87-12': (1,87,12),
    '2-78-11': (2,78,11),
}
EVIDENCE=Path(__file__).resolve().parents[2]/'evidence'



def foot_offsets(q):
    hip,thigh,calf=np.moveaxis(q,-1,0)
    x=-.213*(np.sin(thigh)+np.sin(thigh+calf))
    depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
    return np.stack((.1934*FRONT+x,.0465*LEFT+.0955*LEFT*np.cos(hip)+depth*np.sin(hip),
                     .0955*LEFT*np.sin(hip)-depth*np.cos(hip)),axis=-1)


def leg_angles(feet):
    x=feet[...,0]-.1934*FRONT
    y=feet[...,1]-.0465*LEFT
    z=feet[...,2]
    depth=np.sqrt(np.maximum(y*y+z*z-.0955**2,1.e-6))
    hip=np.arctan2(y,-z)-np.arctan2(.0955*LEFT,depth)
    flex=np.arccos(np.clip(np.hypot(x,depth)/.426,0,1))
    return np.stack((hip,np.arctan2(-x,depth)+flex,-2*flex),axis=-1)


def braking_profile(age,speed,duration):
    """Smooth speed ramp with equal stopping distance at every supported duration."""
    coast=(.96-duration)/2
    time=np.maximum(age,0)*DT
    t=np.clip((time-coast)/duration,0,1)
    weight=1-3*t*t+2*t**3
    rate=(-6*t+6*t*t)/duration
    travel=speed*(np.minimum(time,coast)+duration*(t-t**3+.5*t**4))
    return t,weight,rate,travel


class Samples:
    def __init__(self,trial,record_shear=False):
        self.shear=[] if record_shear else None
        self.trial=trial
        self.positions=[]
        self.loads=[]
        self.body=[]
        self.impacts=[]
        self.points=[]

    def physics(self,plant,floor):
        if getattr(self,'finish',None) is not None:
            self.finish.sample()
        points,force=self.trial.probe.contacts()
        self.impacts.append(force.copy())
        self.points.append(points.copy())
        xyz,load=foot_sample(plant.robot,floor,plant.feet)
        if self.shear is not None:
            raw=plant.robot.get_contacts(with_entity=floor,is_padded=True)
            force_xy=raw['force_a'][...,:2]*raw['valid_mask'][...,None]
            # Accumulate forces acting on each robot link in the world frame.
            per_foot=[(force_xy*((raw['link_a']==f.idx).float()-
                                 (raw['link_b']==f.idx).float())[...,None]).sum(-2) for f in plant.feet]
            self.shear.append(torch.stack(per_foot,dim=1).cpu().numpy())
        self.positions.append(xyz.copy())
        self.loads.append(load.copy())
        self.body.append(np.column_stack([plant.robot.get_pos().cpu().numpy(),plant.robot.get_quat().cpu().numpy(),
                                          plant.robot.get_vel().cpu().numpy()]))

    def control(self,*args):
        pass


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
        self.lo,self.hi=limits()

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
        gait=foot_offsets((REF+.25*command.numpy()).reshape(-1,4,3))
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
            out=command.numpy().copy()
            blend_in=np.clip((elapsed[on]+1)/4.,0,1)[:,None]
            out[on]+=blend_in*((q[on]-REF)/.25-out[on])
            return torch.from_numpy(out),vref,ref,rate,force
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
        out=command.numpy().copy()
        out[on]=((q[on]-REF)/.25).astype('f')
        return torch.from_numpy(out),vref,ref,rate,force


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
            retimed=command.numpy().copy()
            retimed[fast]=(q-REF)/.25
            command=torch.from_numpy(retimed)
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
            yaw_rate=self.trial.plant.robot.get_ang().cpu().numpy()[:,2]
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
        angles,rates=plant.joints()
        q=angles[:,ab.LEG_ORDER].reshape(-1,4,3)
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
            omega=plant.robot.get_ang().cpu().numpy()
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
            omega=plant.robot.get_ang().cpu().numpy()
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
            tau-=damping[:,:,None]*rates[:,ab.LEG_ORDER].reshape(-1,4,3)
        out=cmd.numpy().copy()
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
        return torch.from_numpy(out),vref,ref,rate,force


def save_trace(path,trial,stop,lanes=8,*,pose_lanes=None):
    streams={k:np.asarray(v)[:,:lanes] for k,v in trial.recording.items()}
    if pose_lanes is not None:
        for key in ('pos','quat'):
            streams[key]=streams[key][:,pose_lanes]
        streams['pose_lanes']=np.asarray(pose_lanes)
    entries=np.tile(trial.entries,(2,1))[:lanes]
    np.savez_compressed(path,state=trial.history[:,:lanes],heading=trial.h[:lanes],entries=entries,
                        idle_ticks=entries[:,1]+trial.warm,stop_ticks=stop.onsets[:lanes],
                        links=[link.name for link in trial.plant.robot.links],**streams)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',nargs='?',type=Path)
    cli.add_argument('policy',nargs='?',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--case',choices=(*ACCEPTED_CASES,'all'),
                     help='Adopted Home stop. With just OUT, defaults to best-heading.')
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--previous-i',action='store_true',help='Replay the uncapped rear-braking baseline (I)')
    mode.add_argument('--previous-support',action='store_true',help='Replay the previous load-supported baseline (E)')
    mode.add_argument('--legacy-ramp',action='store_true',help='Replay the previous stop controller')
    mode.add_argument('--support',type=float,nargs=12,metavar=('KXY','DXY','WEIGHT','KPOS','DVEL','BRAKE','PACE','LOCK','DURATION','YAW_BLEND','LOAD_CONTROL','SHEAR'))
    mode.add_argument('--screen',type=Path,help='Evaluate candidate rows at six phases on separate training starts')
    cli.add_argument('--previous-ramp',type=Path,help='Pair the new ramp with a saved evaluation at the command instant')
    cli.add_argument('--stance-damping',type=float,help='Additional damping on loaded joints after the final landing')
    cli.add_argument('--pitch-damping',type=float,help='Rear/front support transfer per pitch rate during settling')
    cli.add_argument('--adaptive-rear',action='store_true',help='Modulate rear transfer by differential stance foot travel')
    cli.add_argument('--rear-brake',type=float,nargs=3,metavar=('TRANSFER','YAW_KP','YAW_KD'))
    cli.add_argument('--two-landings',action='store_true',help='Load-triggered two-diagonal braking placement')
    cli.add_argument('--record-shear',action='store_true')
    cli.add_argument('--shear-caps',type=float,nargs=4,metavar=('FL','FR','RL','RR'))
    cli.add_argument('--original-stop',action='store_true',help='Replay the adopted braking-only baseline')
    cli.add_argument('--record-stand-teacher',action='store_true')
    cli.add_argument('--stand-trajectory',type=Path)
    cli.add_argument('--stand-reference',type=Path,help='Finish the brake in the measured loaded Home Stand')
    args=cli.parse_args()
    if args.stand_trajectory and not args.stand_reference:cli.error('A Stand trajectory requires the loaded reference')
    if args.source is None and args.policy is None:
        args.case=args.case or 'best-heading'
        args.source=EVIDENCE/'curated/planning/go2_home_backward_28_idle.npz'
        args.policy=EVIDENCE/'curated/planning/go2_home_backward_28_centered.json'
    elif args.source is None or args.policy is None:
        cli.error('Specify OUT or SOURCE POLICY OUT')
    if args.original_stop and (args.stand_reference or args.stand_trajectory):
        cli.error('Choose either the original stop or a Stand return')
    if args.case and not (args.original_stop or args.record_stand_teacher or args.stand_reference):
        args.stand_reference=EVIDENCE/'curated/planning/go2_home_loaded_stand.npz'
        args.stand_trajectory=EVIDENCE/'curated/planning/go2_home_backward_28_stand_return.npz'
    if args.case and (args.previous_i or args.previous_support or args.legacy_ramp or args.support
                      or args.screen or args.previous_ramp or args.stance_damping is not None
                      or args.pitch_damping is not None or args.adaptive_rear or args.rear_brake
                      or args.two_landings or args.shear_caps):
        cli.error('Use the adopted controller with --case, or SOURCE POLICY OUT for comparisons')
    if args.previous_i and (args.rear_brake or args.pitch_damping is not None or args.stance_damping is not None
                            or args.two_landings or args.adaptive_rear or args.shear_caps):
        cli.error('--previous-i replays the fixed uncapped controller')
    if args.shear_caps and (args.legacy_ramp or args.two_landings or args.screen or
                            not np.all(np.isfinite(args.shear_caps)) or min(args.shear_caps)<=0):
        cli.error('Use four positive finite caps with the supported braking evaluation')
    if args.two_landings and args.legacy_ramp:
        cli.error('Two landings use the load-supported controller')
    if args.previous_ramp and args.screen:
        cli.error('Use a previous ramp only for the full phase evaluation')
    if args.rear_brake and (args.legacy_ramp or args.previous_support or args.screen):
        cli.error('--rear-brake requires a supported stop')
    if not (args.legacy_ramp or args.screen or args.support):
        args.support=SUPPORTED_DEFAULT
        # The accepted capped stop and the uncapped I baseline share timing and gains.
        if not (args.previous_support or args.rear_brake or args.pitch_damping is not None
                or args.stance_damping is not None or args.adaptive_rear):
            args.rear_brake=(.12,900,25)
            args.pitch_damping=18.
            args.stance_damping=1.6
            if not (args.previous_i or args.two_landings or args.shear_caps):
                args.shear_caps=SHEAR_CAPS
    if args.rear_brake:
        args.support=(*args.support,*args.rear_brake)
    if args.pitch_damping is not None:
        if not args.rear_brake:
            cli.error('--pitch-damping requires --rear-brake')
        args.support=(*args.support,args.pitch_damping)
    if args.stance_damping is not None:
        if args.pitch_damping is None:
            cli.error('Specify pitch damping when using stance damping')
        args.support=(*args.support,args.stance_damping)
    if args.adaptive_rear and not (args.rear_brake or args.screen):
        cli.error('--adaptive-rear requires rear brake gains')
    args.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(args.policy.read_text())
    with np.load(args.source) as data:
        source=dict(data)
    phases=PHASE
    banks=BANKS
    tuning=None
    if args.screen:
        tuning=np.atleast_2d(np.loadtxt(args.screen,delimiter=','))
        if tuning.shape[1] not in (12,15,16,17):
            cli.error('Use 12 support gains, optionally 3 rear brake gains, pitch and final stance damping')
        if args.adaptive_rear and tuning.shape[1]<15:
            cli.error('Adaptive rear braking requires three rear brake gains in every row')
        phases=np.tile([0,4,8,12,16,20],len(tuning))
        banks=[(65,70)]
    if args.case:
        selected=list(ACCEPTED_CASES) if args.case=='all' else [args.case]
        banks=[selected[i:i+4] for i in range(0,len(selected),4)]
        phases=np.array([0])
    batch=len(phases)
    coeff=np.repeat(np.asarray(cfg['coeff'])[None],batch,0)
    settings=np.tile(cfg['parameters'],(batch,1))
    gains=tuple(np.full(batch,cfg[k]) for k in ('leg_kp','leg_kd'))
    onsets=ONSET+np.repeat(phases,4)
    all_rows=[]
    for bank,ticks in enumerate(banks):
        if args.case:
            # The gait plant has four parallel lanes per table; publish only selected lanes.
            cases=[ACCEPTED_CASES[name] for name in ticks]
            cases.extend([cases[-1]]*(4-len(cases)))
            sources,idles,lane_phase=np.array(cases).T
            entries=list(zip(sources-1,idles-int(source['warmup'])))
            onsets=ONSET+lane_phase
        else:
            entries=[(i,t-int(source['warmup'])) for i in (0,1) for t in ticks]
            sources=np.tile([1,1,2,2],batch)
            idles=np.tile([*ticks,*ticks],batch)
            lane_phase=np.repeat(phases,4)
        if bank==0:
            trial=build_knee_trial(source,entries,batch)
        else:
            trial.plant.stand_finish=None
            trial.plant.brake_recording=None
            trial.replay_entries(source,entries)
        methods=('ramp',) if args.case or args.screen or args.previous_ramp else ('instant','ramp')
        for method in methods:
            samples=Samples(trial,args.record_shear)
            stop=Stop(trial,samples,onsets,method)
            if method=='ramp' and (args.support or args.screen):
                tuning_rows=np.repeat(tuning,24,axis=0) if args.screen else np.asarray(args.support)[None]
                stop=SupportedStop(trial,samples,onsets,method,tuning_rows,tables(coeff[:1])[0],args.adaptive_rear)
            if args.two_landings and method=='ramp':
                from go2_stop28_two_landing import TwoLandings
                stop.landings=TwoLandings(len(onsets))
            if args.shear_caps and method=='ramp':
                stop.shear_caps=np.asarray(args.shear_caps)
                stop.shear_log=np.full((len(onsets),43,2),np.nan)
            if args.stand_reference:
                from go2_stand_finish import StandFinish
                trial.plant.stand_finish=samples.finish=StandFinish(stop,args.stand_reference,-1.,args.stand_trajectory)
            if args.record_stand_teacher:
                from go2_stand_finish import BrakeRecording
                trial.plant.brake_recording=BrakeRecording(stop)
            ctrl=PlanarTracking(trial,settings,cfg['leg_kp'],stop=stop)
            _,rows=trial.measure(coeff,CYCLES,knee_metrics=True,tracking_gains=gains,command_filter=ctrl,
                                 phase_probe=samples,record=True,record_lanes=8)
            if args.case:
                save_trace(args.out/f'{method}-{bank}-trace.npz',trial,stop,len(ticks))
            elif bank==0:
                save_trace(args.out/f'{method}-trace.npz',trial,stop)
            body=np.stack(samples.body)
            feet=np.stack(samples.positions)
            loads=np.stack(samples.loads)
            knee=np.minimum(trial.knee_sole,trial.knee_floor).min(-1)
            # Paired starts, including all pre-stop 100 Hz rigid-body and foot samples.
            if method=='instant':
                pre=[(body[:2*t,l].copy(),feet[:2*t,l].copy(),loads[:2*t,l].copy()) for l,t in enumerate(onsets)]
            elif not (args.case or args.screen or args.previous_ramp):
                for l,t in enumerate(onsets):
                    for data,old in zip((body,feet,loads),pre[l]):
                        np.testing.assert_array_equal(data[:2*t,l],old)
            k=np.arange(len(ticks) if args.case else len(onsets))
            # Keep a time-aligned window including the exact command instant.
            frame=2*onsets[None,k]-1+np.arange(2*WINDOW+1)[:,None]
            data=dict(body=body[frame,k],feet=feet[frame,k],loads=loads[frame,k],knee=knee[frame+1,k],
                      heading=trial.h[k],origin=trial.history[0,k,:2],speed=stop.speed[k],onset=onsets[k],
                      command_phase=lane_phase[k],source=sources[k],idle=idles[k],handoff=stop.handoff[k])
            # Probe records forces on all environments separately from video cropping.
            if args.shear_caps and method=='ramp':
                data['allocation']=stop.shear_log[k]
                data['shear_caps']=stop.shear_caps
            if samples.shear is not None:
                data['reaction_xy']=np.stack(samples.shear)[frame,k]
            data['impact']=np.stack(samples.impacts)[frame,k]
            data['points']=np.stack(samples.points)[frame,k]
            if args.two_landings and method=='ramp':
                data.update(landing_events=stop.landings.events,first_pair=stop.landings.first,
                            planned_xy=stop.landings.targets)
            if args.previous_ramp:
                with np.load(args.previous_ramp/f'ramp-{bank}.npz') as previous:
                    for key in ('heading','speed','onset','command_phase','idle','origin','source'):
                        np.testing.assert_array_equal(data[key],previous[key])
                    for key in ('body','feet','loads'):
                        np.testing.assert_array_equal(data[key][0],previous[key][0])
            if args.record_stand_teacher:
                trial.plant.brake_recording.save(data,k,args.out/f'teacher-{bank}.npz')
            if args.stand_reference:
                owner=samples.finish
                data['handoff']=np.where(owner.owner[k],np.ceil(owner.handover[k]*50-1.e-8),-1)
            scores=score(method,data)
            if args.stand_reference:
                samples.finish.score(data,frame,k,scores)
            np.savez_compressed(args.out/f'{method}-{bank}.npz',**data)
            all_rows.extend(scores)
            print(bank,method,'done',flush=True)
    with (args.out/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    if args.case and not all(r['stand_and_brake_pass' if args.stand_reference else 'passed'] for r in all_rows):
        raise SystemExit('An adopted stop missed its acceptance gates; see comparison.csv')


def score(method,data,travel_sign=-1.):
    result=[]
    for i,phase in enumerate(data['command_phase']):
        b=data['body'][:,i]
        xy=b[:,:2]
        h=data['heading'][i]
        axis=np.array([np.cos(h),np.sin(h)])
        lat=(xy-data['origin'][i])@np.array([-axis[1],axis[0]])
        dist=travel_sign*((xy-xy[0])@axis)
        target=.48*data['speed'][i]
        w,x,y,z=b[:,3:7].T
        angle=np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))-h))
        angle-=360*np.round(angle[0]/360)
        speed=np.linalg.norm(b[:,7:9],axis=1)
        contact=data['loads'][:,i]>1
        good=contact.all(1)&(speed<=.03)
        handoff=data['handoff'][i]
        earliest=(2*int(handoff) if handoff>=0 else 121) if method=='ramp' else 0
        t_hold=next((t for t in range(earliest,121) if good[t:t+101].all() and
                     np.linalg.norm(xy[t:t+101]-xy[t],axis=1).max()<=.01),None)
        # Hold yaw uses a full second even when four-foot hold was not achieved.
        start=t_hold if t_hold is not None else 120
        hold_yaw=abs(angle[start:start+101]).max()
        first=(-int(phase))%PERIOD
        starts=range(first,48-PERIOD+1,PERIOD)
        net=max(abs(angle[2*(s+PERIOD)]-angle[2*s]) for s in starts)
        mean=max(abs(angle[2*s+2:2*(s+PERIOD)+1:2].mean()) for s in starts)
        foot=data['feet'][:,i,:,:2]
        anchor=foot[0].copy()
        slip=0.
        for t in range(1,len(foot)):
            anchor[~contact[t-1]|~contact[t]]=foot[t,~contact[t-1]|~contact[t]]
            if contact[t].any():
                slip=max(slip,np.linalg.norm(foot[t]-anchor,axis=1)[contact[t]].max())
        knee=data['knee'][:,i].min()
        impact=data['impact'][:,i].max()
        points=data['points'][:,i].max()
        upright=((b[:,2]>.15)&(1-2*(x*x+y*y)>.5)).all()
        error=dist[-1]-target
        held=t_hold is not None
        stop_error=dist[t_hold]-target if held else np.nan
        ok=bool(held and abs(error)<=.05 and abs(stop_error)<=.05 and abs(lat).max()<=.1 and net<=.25 and mean<=.5 and hold_yaw<=.5
                and slip<=.01 and knee>=.15 and points==0 and upright
                and (method=='instant' or 0<=handoff<=60))
        result.append(dict(method=method,source=data['source'][i],idle_tick=data['idle'][i],phase=phase,
                           initial_m_s=data['speed'][i],target_m=target,distance_m=dist[-1],error_m=error,stop_distance_m=dist[t_hold] if held else '',
                           stop_error_m=stop_error if held else '',
                           path_m=abs(lat).max(),net_deg=net,mean_deg=mean,hold_yaw_deg=hold_yaw,
                           slip_m=slip,min_knee_m=knee,nonfoot_peak_n=impact,nonfoot_points_max=points,upright=bool(upright),
                           hold_s='' if not held else t_hold/100,controller_hold_s='' if handoff<0 else handoff*.02,
                           passed=ok))
    return result


if __name__=='__main__':
    main()
