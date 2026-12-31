"""Compare zero-command and mirrored CTS-to-native-Stand diagonal braking."""
import argparse
import csv
from pathlib import Path
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab
from go2_cts_batch import foot_sample
from go2_diagonal_mirror import replay
from go2_stand_trajectory import STAND_Q, command
from go2_stop28 import leg_angles
from go2_lateral_mirror import support_effort


def mirror_joints(q):
    paired=q.reshape(-1,3,4)[:,:,[1,0,3,2]].copy()
    paired[:,0]*=-1
    return paired.reshape(q.shape)


def ease(x):
    u = np.clip(x, 0., 1.)
    return u*u*(3.-2.*u)


def limit_sliding_work(wanted, lever, normal, limit, total, yaw, velocity, movement, tuning):
    """Move shear off a sliding foot while retaining planar force and yaw authority."""
    lookahead, allowance, gain = tuning.T
    forecast = movement + lookahead[:, None, None] * velocity
    length = np.linalg.norm(forecast, axis=2)
    direction = forecast / np.maximum(length[:, :, None], 1.e-6)
    active = ease((length - .002) / .006)
    # Ground reaction opposite the observed drift means that the leg motor
    # drives the foot further along that drift. Limit that component first.
    required = active * gain[:, None] * np.maximum(length - .004, 0.)
    low = required - (1 - active + active * allowance[:, None]) * limit
    n = len(normal)
    mapping = np.zeros((n, 3, 4, 2))
    mapping[:, 0, :, 0] = mapping[:, 1, :, 1] = 1.
    mapping[:, 2, :, 0] = -lever[:, :, 1]
    mapping[:, 2, :, 1] = lever[:, :, 0]
    matrix = mapping.reshape(n, 3, 8)
    free = np.repeat(normal / np.maximum(1., normal.sum(1, keepdims=True)), 2, axis=1)
    weighted = matrix * free[:, None]
    gram = weighted @ matrix.transpose(0, 2, 1) + np.diag([.008, .008, .001])
    target = np.column_stack((total, yaw))
    for step in range(6):
        deficit = low - (wanted * direction).sum(axis=2)
        wanted += np.maximum(0., deficit)[:, :, None] * direction
        wanted *= np.minimum(1., limit / np.maximum(.01, np.linalg.norm(wanted,axis=2)))[:, :, None]
        if step < 5:
            residual = target - (matrix @ wanted.reshape(n, 8, 1))[:, :, 0]
            wanted += (weighted.transpose(0, 2, 1) @ np.linalg.solve(
                gram, residual[..., None])).reshape(n, 4, 2)
    return wanted


def allocate_braking(tau, q, pos, feet, inv, load, yaw, omega, params, slip_correction, pressure=None, work_limit=None):
    """Distribute horizontal reaction and yaw moment using measured normal loads."""
    n=len(q)
    hip,thigh,calf=q[:,ab.LEG_ORDER].reshape(n,4,3).transpose(2,0,1)
    depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
    reach=-.213*(np.sin(thigh)+np.sin(thigh+calf))
    side=.0955*np.array([1,-1,1,-1])
    co,si=np.cos(hip),np.sin(hip)
    shank=.213*np.sin(thigh+calf)
    jt=np.stack((0.*depth,depth*co-side*si,side*co+depth*si,
                 -depth,reach*si,-reach*co,-.213*np.cos(thigh+calf),-shank*si,shank*co),
                axis=-1).reshape(n,4,3,3)
    torque=tau[:,ab.LEG_ORDER].reshape(n,4,3)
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
    if work_limit is not None:
        velocity,movement,tuning,blend=work_limit
        limited=limit_sliding_work(wanted.copy(),lever,normal,limit,total,yaw_target,velocity,movement,tuning)
        wanted+=blend[:,None,None]*(limited-wanted)
    change=np.zeros_like(reaction)
    change[:,:,:2]=bearing[:,:,None]*(wanted-reaction[:,:,:2])
    if pressure is not None:
        angle, angular_velocity, time, strength = pressure
        # A horizontal force below the trunk tips it. Move vertical reaction
        # between feet to counter that moment without adding any net lift.
        rz=feet[:,:,2]-pos[:,None,2]
        horizontal=reaction[:,:,:2]+change[:,:,:2]
        normal_force=normal
        basis=np.stack((lever[:,:,1],-lever[:,:,0]),axis=1)
        supported=basis-(basis*share[:,None]).sum(2)[:,:,None]
        moment=np.stack(((-rz*horizontal[:,:,1]).sum(1),(rz*horizontal[:,:,0]).sum(1)),axis=1)
        moment+=(basis*normal_force[:,None]).sum(2)
        desired=-70.*angle-7.*angular_velocity
        gram=(supported*share[:,None])@supported.transpose(0,2,1)+.006*np.eye(2)
        corr=share*(supported*np.linalg.solve(gram,(desired-moment)[...,None])).sum(1)
        scale=np.min(np.where(corr<0,np.minimum(1.,.55*normal_force/np.maximum(.01,-corr)),1.),axis=1)
        change[:,:,2]+=corr*(strength*scale*(1-ease((time-.22)/.16)))[:,None]
        # Re-estimate the available shear only after the new load is measured.
    local=-np.einsum('nij,nfj->nfi',inv.as_matrix(),change)
    adjustment=(jt@local[...,None])[...,0].reshape(n,12)[:,ab.JOINT_ORDER]
    return tau+params[:,3,None]*adjustment



class BrakeStudy:
    def __init__(self, reference, candidate, sweep=False, load_brake=False, load_sweep=False,
                 *, pressure=False, pressure_fit=False, work=False, work_fit=False, impulse=None, phase_locked=False, handoff=None):
        self.handoff = handoff
        self.phase_locked = phase_locked or handoff is not None
        self.impulse = impulse
        self.work = work or work_fit
        self.work_fit = work_fit
        self.pressure = pressure or pressure_fit
        self.pressure_fit = pressure_fit
        self.ref = dict(np.load(reference))
        self.candidate = candidate
        self.sweep = sweep
        self.load_brake = load_brake
        self.load_sweep = load_sweep

    def attach(self, plant, goal, wait, heading):
        self.goal, self.wait, self.heading = goal, wait, heading
        n = len(goal)
        if self.sweep:
            grid=list(product((.06,.12,.16),(.10,.16),(0.,1.),(4.,8.)))
            self.params=np.repeat(grid,4,axis=0)
        else:
            self.params=np.tile([.06,.16,0.,4.],(n,1))
            self.params[goal[:,0]<0,3]=8.
        if self.load_brake:
            # Capture horizon (s), shear/normal cap, yaw stiffness and torque blend.
            forward=goal[:,0]>0.
            profile=np.column_stack((np.where(forward,.075,.055),np.full(n,.63),
                                     np.where(forward,2600.,1400.),np.where(forward,.9,.78)))
            self.params[:,3]=4.5
            if self.load_sweep:
                grid=list(product((.055,.075),(1400.,2600.,4000.),(.78,.9)))
                vals=np.tile(np.repeat(grid,2,axis=0),(3,1))
                profile=np.column_stack((vals[:,0],np.full(n,.63),vals[:,1],vals[:,2]))
            self.load_params=profile
            self.foot_links=[foot.idx_local for foot in plant.feet]
            self.foot_start=np.zeros((n,4,2))
            self.was_loaded=np.zeros((n,4),bool)
            self.params[:,1]=profile[:,0]
            self.heading_at_stop=np.zeros(n)
            if self.work:
                self.work_tune=np.tile([.03,.1,1500.],(n,1))
                if self.work_fit:
                    candidates=list(product((.012,.035,.065),(.0,.35),(500.,2200.)))
                    self.work_tune=np.tile(np.repeat(candidates,2,axis=0),(3,1))
            if self.pressure:
                self.pressure_tune=np.column_stack((np.full(n,.65),np.where(forward,.82,.63),np.where(forward,.95,.65)))
                if self.pressure_fit:
                    candidates=list(product((.25,.65,1.),(.42,.63,.82),(.65,.95)))
                    self.pressure_tune=np.tile(np.repeat(candidates,2,axis=0),(3,1))
                self.load_params[:,1]=self.pressure_tune[:,1]
        self.loaded_diagonal = np.zeros(n, dtype=bool)
        if self.handoff is not None:
            self.receive_streak=np.zeros(n,int)
            self.transfer_at=np.full(n,np.inf)
        self.entry = np.zeros((n, 12))
        self.first = np.zeros((n, 4), bool)
        self.anchors = np.zeros((n, 4, 3))
        self.origin = np.zeros((n, 3))
        self.endpoint = np.zeros((n, 3))
        self.previous_goal = np.zeros((n, 12))
        self.log = {k: [] for k in ('age', 'pos', 'rpy', 'vel', 'q', 'feet', 'local', 'load')}
        for setter, key in ((plant.robot.set_dofs_kp,'kp'), (plant.robot.set_dofs_kv,'kd')):
            setter(self.ref[key], dofs_idx_local=plant.legs)

    def step(self, plant, age, physical, heading):
        base = ab.REF + .25*physical.numpy()[:,ab.JOINT_ORDER]
        for sub in range(2):
            t = (age*2+sub)*.01
            q, dq = plant.joints()
            pos, quat, inv, vel, _ = plant.state()
            rpy = inv.inv().as_euler('xyz')
            feet, load = foot_sample(plant.robot, plant.scene.entities[0], plant.feet)
            local = np.einsum('nij,nfj->nfi',inv.as_matrix(),feet-pos[:,None])
            for key, value in zip(self.log, (age*2+sub,pos,rpy,vel,q,feet,local,load)):
                self.log[key].append(value.copy())
            demand=20*(base-q)-.5*dq
            torque=np.clip(demand,np.clip(23.5*(-1-dq/30),-23.5,0),np.clip(23.5*(1-dq/30),0,23.5))
            plant.robot.control_dofs_force(torque,dofs_idx_local=plant.legs)
            if self.candidate:
                self.finish(plant,t,q,dq,pos,inv,feet,load,vel,heading,demand)
            plant.scene.step()

    def finish(self, plant, t, q, dq, pos, inv, feet, load, vel, heading, demand):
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
        angular=plant.robot.get_ang().cpu().numpy()*reflection*reflection[:,1,None]
        geometry = None
        if self.load_brake:
            initial=t==0.
            self.heading_at_stop[initial]=inv.inv().as_euler('xyz')[initial,2]
            heading=self.heading_at_stop
            xy=feet[:,:,:2]
            loaded=load>1.
            renew=(~self.was_loaded & loaded) | initial[:,None]
            self.foot_start[renew]=xy[renew]
            foot_vel=plant.robot.get_links_vel()[:,self.foot_links,:2].cpu().numpy()
            foot_vel=np.where(right[:,None,None],foot_vel[:,[1,0,3,2]],foot_vel)*reflection[:,None,:2]
            if self.impulse is not None or self.phase_locked:
                diagonal_load=load[:,0]+load[:,3]-load[:,1]-load[:,2]
                old_support=diagonal_load>=0.
                if self.phase_locked:
                    # During flight, the incoming swing travels faster along
                    # the commanded path than the pair ending its stance.
                    axis=inv.inv().apply(np.column_stack((self.goal[:,0],abs(self.goal[:,1]),
                                                         np.zeros(len(q)))))[:,:2]
                    speed=(foot_vel*axis[:,None]).sum(2)
                    slower=speed[:,0]+speed[:,3]<speed[:,1]+speed[:,2]
                    old_support=np.where(abs(diagonal_load)>15.,old_support,slower)
                self.loaded_diagonal[initial]=old_support[initial]
            if self.impulse is not None:
                if hasattr(self.impulse, 'observe_contact'):
                    self.impulse.observe_contact((xy-self.foot_start)*loaded[:,:,None],foot_vel)
                self.impulse.observe(t,q,dq,load,self.goal)
                correction=self.impulse(t,self.loaded_diagonal,self.goal)
            geometry=self.impulse.geometry if self.impulse is not None else None
            if geometry is not None:
                horizon=self.load_params[:,0]+.018*geometry[:,2,2]
                self.params[initial,1]=np.clip(horizon[initial],.015,.14)
            slip_correction=15.*np.clip(foot_vel+24*(xy-self.foot_start),-.8,.8)
            pressure=None
            if self.pressure:
                angle=inv.inv().as_euler('xyz')[:,:2]-self.ref['rpy'][:2]
                world_angle=Rotation.from_euler('z',heading).apply(np.column_stack((angle,np.zeros(len(angle)))))[:,:2]
                pressure=(world_angle,angular[:,:2],t,self.pressure_tune[:,0])
            work_limit=None
            if self.work:
                work_limit=(foot_vel,(xy-self.foot_start)*loaded[:,:,None],self.work_tune,1-ease((t-.24)/.12))
            self.was_loaded=loaded
        wrench_origin=pos
        supported_weight=np.full(len(t),192.)
        if hasattr(self,'payload_wrench_reference'):
            wrench_origin,supported_weight=self.payload_wrench_reference(plant,t,pos,inv,reflection)
        if hasattr(self, 'capture_delay'):
            self.params[:,0]=self.capture_delay()
        delay,capture,twist,settling=self.params.T
        u=t-delay
        start=abs(u)<1.e-7
        lanes=np.flatnonzero(u>=-1.e-7)
        if self.load_brake:
            yaw=inv.inv().as_euler('xyz')[:,2]-heading
            yaw=np.arctan2(np.sin(yaw),np.cos(yaw))
            rate_z=angular[:,2]
            early=np.flatnonzero((t>=0)&(u<0))
            if len(early):
                adjusted=allocate_braking(demand,q,wrench_origin,feet,inv,load,yaw,rate_z,self.load_params,slip_correction,pressure,work_limit)
                if self.impulse is not None:
                    adjusted+=correction
                adjusted=np.where(right[:,None],mirror_joints(adjusted),adjusted)
                if hasattr(self,'filter_motor_effort'):
                    adjusted=self.filter_motor_effort(plant,t,early,adjusted,physical_q,physical_dq)
                limited=np.clip(adjusted,np.clip(23.5*(-1-physical_dq/30),-23.5,0),
                                np.clip(23.5*(1-physical_dq/30),0,23.5))
                plant.robot.control_dofs_force(limited[early],dofs_idx_local=plant.legs,envs_idx=early)
        if not len(lanes):
            return
        world_v=inv.inv().apply(vel)
        self.entry[start]=(q+(demand+self.ref['kd']*dq)/self.ref['kp'])[start]
        self.origin[start]=pos[start]
        self.endpoint[start]=pos[start]+capture[start,None]*world_v[start]
        if hasattr(self, 'bound_capture_endpoint'):
            self.bound_capture_endpoint(start)
        self.endpoint[:,2]=self.ref['body'][2]
        self.anchors[start]=feet[start]
        lighter=load[:,0]+load[:,3] < load[:,1]+load[:,2]
        tie=load[:,0]+load[:,3] == load[:,1]+load[:,2]
        lighter[tie]=True
        if self.phase_locked:
            # At capture the approaching pair is just starting to carry weight.
            # Reposition the departing support instead of reclassifying a foot
            # pair from a single sample at that impact.
            lighter=self.loaded_diagonal
        self.first[start]=np.column_stack((lighter,~lighter,~lighter,lighter))[start]
        phase=np.clip((u[:,None]-np.where(self.first,0.,.24))/.24,0.,1.)
        if self.impulse is not None and geometry is not None:
            first_time=np.clip(.24+.025*geometry[:,0,2],.12,.32)
            second_time=np.clip(.24+.025*geometry[:,1,2],.13,.32)
            phase=np.where(self.first,np.clip(u[:,None]/first_time[:,None],0,1),
                           np.clip((u-first_time)[:,None]/second_time[:,None],0,1))
        if self.handoff is not None:
            # The first swing returns the departing support. Release the
            # second diagonal only after two measurements of bilateral load.
            duration=self.handoff
            ready=(u>=.65*duration)&np.all(~self.first|(load>5.),axis=1)&(
                np.where(self.first,load,0.).sum(1)>65.)
            self.receive_streak=np.where(ready,self.receive_streak+1,0)
            transfer=np.isinf(self.transfer_at)&(self.receive_streak>=2)
            self.transfer_at[transfer]=u[transfer]
            phase=np.where(self.first,np.clip(u[:,None]/duration,0.,1.),
                           np.clip((u-self.transfer_at)[:,None]/.20,0.,1.))
        if hasattr(self,'wait_for_support'):
            phase=self.wait_for_support(phase,t,u,start,load,feet)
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
        height=.045 if self.handoff is None else .030
        if self.impulse is not None and geometry is not None:
            height=np.clip(.045+.006*geometry[:,3:4,2],.02,.065)
        world[:,:,2]+=height*lift
        if hasattr(self,'correct_final_placement'):
            world=self.correct_final_placement(world,end,phase,u,feet,load)
        # Hold the initial support pair on the floor as the chassis settles.
        center=self.origin+(self.endpoint-self.origin)*ease(u/.42)[:,None]
        if hasattr(self, 'capture_body_path'):
            center=self.capture_body_path(center, u, start, world_v)
        rpy=inv.inv().as_euler('xyz')
        yaw=np.arctan2(np.sin(rpy[:,2]-heading),np.cos(rpy[:,2]-heading))
        omega=inv.apply(angular)
        trim=np.clip(twist*(yaw+.04*omega[:,2]),-.16,.16)*ease(u/.10)
        body_ref=Rotation.from_euler('z',-trim)*rot
        local=np.einsum('nji,nfj->nfi',body_ref.as_matrix(),world-center[:,None])
        if hasattr(self,'acquire_support'):
            local=self.acquire_support(local,t,u,start,phase,pos,inv,feet,load)
        if self.pressure:
            # Keep the loaded foot at its current ground point while the
            # trunk brakes. Limit the correction so posture authority remains.
            delta_center=pos-center
            delta_center[:,2]=0.
            local-=np.einsum('nji,nj->ni',body_ref.as_matrix(),delta_center)[:,None]*(
                (self.pressure_tune[:,2]*(1-ease((t-.10)/.12)))[:,None]*np.clip(load/45.,0,1))[:,:,None]
        offset=leg_angles(local)-leg_angles(np.broadcast_to(nominal,local.shape))
        kin=self.ref['joints']+offset.reshape(len(t),12)[:,ab.JOINT_ORDER]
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
        goal=STAND_Q+offset.reshape(len(t),12)[:,ab.JOINT_ORDER]
        goal+=fade[:,None]*(kin-goal+(effort+self.ref['kd']*.9*rate)/self.ref['kp'])
        goal=STAND_Q+(goal-STAND_Q)*(1-ease((u-.49)/.20))[:,None]
        # Close the residual against the measured loaded Stand before release
        # to native gains. This compensates load deflection after the last catch.
        residual=self.ref['joints']-q
        settle=ease((u-.40)/.15)*(1-ease((t-.98)/.15))
        goal+=settle[:,None]*np.clip(settling[:,None]*residual-.07*dq,-.30,.30)
        w=ease(u/.08)[:,None]
        target=(1-w)*self.entry+w*goal
        if self.load_brake:
            tau=self.ref['kp']*(target-q)-self.ref['kd']*dq
            adjusted=allocate_braking(tau,q,wrench_origin,feet,inv,load,yaw,rate_z,self.load_params,slip_correction,pressure,work_limit)
            if self.impulse is not None:
                adjusted+=correction
            target+=(1-ease((t-.99)/.14))[:,None]*(adjusted-tau)/self.ref['kp']
        target=np.where(right[:,None],mirror_joints(target),target)
        if hasattr(self,'filter_motor_effort'):
            tau=self.ref['kp']*(target-physical_q)-self.ref['kd']*physical_dq
            adjusted=self.filter_motor_effort(plant,t,lanes,tau,physical_q,physical_dq)
            target+=(adjusted-tau)/self.ref['kp']
        command(plant,physical_q,physical_dq,target,self.ref,lanes)

    def save(self, out):
        data={k:np.array(v) for k,v in self.log.items()}
        rows=[]
        for i,goal in enumerate(self.goal):
            keep=(data['age'][:,i]>=0)&(data['age'][:,i]<=220)
            lane={k:v[keep,i] for k,v in data.items()}
            assert np.array_equal(lane['age'],np.arange(221))
            pos=lane['pos']; contact=lane['load']>1; feet=lane['feet'][:,:,:2]
            anchor=feet[0].copy(); slip=0.
            for j in range(1,len(feet)):
                renew=~(contact[j]&contact[j-1]); anchor[renew]=feet[j,renew]
                slip=max(slip,(np.linalg.norm(feet[j]-anchor,axis=1)*contact[j]).max())
            rest=(abs(lane['q']-self.ref['joints']).max(1)<=np.deg2rad(3))
            rest&=np.linalg.norm(lane['local'][:,:,:2]-self.ref['feet'][:,:2],axis=2).max(1)<=.01
            rest&=contact.all(1)&(np.linalg.norm(lane['vel'][:,:2],axis=1)<=.03)
            rest&=(abs(pos[:,2]-self.ref['body'][2])<=.01)
            rest&=(abs(lane['rpy'][:,:2]-self.ref['rpy'][:2]).max(1)<=np.deg2rad(1))
            stand=next((j*.01 for j in range(121) if rest[j:j+101].all() and
                        np.linalg.norm(pos[j:j+101,:2]-pos[j,:2],axis=1).max()<=.01),None)
            yaw=np.degrees(np.unwrap(lane['rpy'][:,2]))
            displacement=pos[:,:2]-pos[0,:2]
            rows.append(dict(wait=self.wait[i],heading=self.heading[i],vx=goal[0],vy=goal[1],
                             final_distance_cm=100*np.linalg.norm(displacement[-1]),
                             peak_distance_cm=100*np.linalg.norm(displacement,axis=1).max(),
                             slip_mm=1000*slip,net_yaw_deg=yaw[-1]-yaw[0],
                             max_cycle_net_deg=abs(np.diff(yaw[::48])).max(),
                             stand_s=stand,stand_ok=int(stand is not None)))
        with (out/'braking.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        np.savez_compressed(out/'braking.npz',**data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('actor','reference','out'):p.add_argument(k,type=Path)
    variants=p.add_mutually_exclusive_group()
    variants.add_argument('--baseline',action='store_true',help='Replay the CTS zero command')
    variants.add_argument('--previous-stand',action='store_true',help='Previous scheduled-support Stand brake')
    variants.add_argument('--sweep',action='store_true',help='Original Stand calibration')
    variants.add_argument('--load-sweep',action='store_true',help='Fit measured-load braking on left lanes')
    variants.add_argument('--pressure',action='store_true',help='Shift vertical load to balance the braking moment')
    variants.add_argument('--pressure-fit',action='store_true',help='Calibrate pressure transfer on left approaches')
    variants.add_argument('--work-limit',action='store_true')
    variants.add_argument('--work-fit',action='store_true')
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,choices=range(8),default=0)
    a=p.parse_args()
    starts=[(w,h) for h in (0.,.05) for w in (100,87)]+[(w,h) for h in (-.06,.025) for w in (94,103)]
    if a.sweep: starts=[(100,0.)]*24
    fit_count = 12 if a.load_sweep else 18 if a.pressure_fit else 0
    if a.work_fit: fit_count=12
    if fit_count:
        starts=[start for start in [(100,0.),(87,.05),(94,-.06)] for _ in range(fit_count)]
    study=BrakeStudy(a.reference, not a.baseline, a.sweep,
                     not (a.baseline or a.previous_stand or a.sweep), a.load_sweep,
                     pressure=a.pressure, pressure_fit=a.pressure_fit,
                     work=a.work_limit, work_fit=a.work_fit)
    replay(a.actor,a.out,starts,a.encoder,study,a.video_start,bool(fit_count))
