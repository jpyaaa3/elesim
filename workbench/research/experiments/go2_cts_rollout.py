"""Fixed-duration, mixed-task Genesis episodes with per-leg torque limits."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import go2_flat_ab as ab
from go2_cts_actor import CTSHistory
from go2_cts_batch import foot_sample
from elesim_sim.simulation.materials import apply_foot_friction


# mode, signed speed or body-frame final offset
EVAL_CASES = [(0,1.,0.),(0,1.25,0.),(1,.025,0.),(1,-.025,0.),
              (2,.15,0.),(2,-.15,0.),(3,.01,0.),(3,-.025,0.),(3,0.,.025),(3,0.,-.025)]


def training_cases(update):
    i = update-1
    return [(0,(1.,.5,.75,.025)[i%4],0.), (1,(.025,-.025,.08,-.08)[i%4],0.),
            (2,.15 if i%2==0 else -.15,0.), EVAL_CASES[6+i%4]]


class Plant:
    def __init__(self, n_cases, *, physics_seed=71, heading_offset=0.):
        scalar = ab.build_scene(physics_seed)
        _, single, self.legs, names, self.arms, mpc, _ = scalar
        qpos, targets = [], []
        for pose in ab.POSES.values():
            ab.reset_case(*scalar, pose)
            qpos.extend([ab.array(single.get_qpos()).copy()] * n_cases)
            targets.extend([ab.array(single.get_dofs_position(dofs_idx_local=self.arms)).copy()] * n_cases)
        self.qpos = np.stack(qpos)
        self.initial_qpos = self.qpos.copy()
        self.set_heading(heading_offset)
        self.targets = np.stack(targets)
        self.scene, self.robot, legs, _, arms = ab.build_plant(ab.MODEL/'robot.physics.urdf',len(qpos))
        assert legs == self.legs and arms == self.arms
        apply_foot_friction(self.robot,mpc._controller._config.physical_friction)
        for name in ('armature','damping','frictionloss'):
            values = ab.array(getattr(single,'get_dofs_'+name)(dofs_idx_local=legs))
            getattr(self.robot,'set_dofs_'+name)(values,dofs_idx_local=legs)
        self.plate = arms[names.index('j_plate_housing')]
        self.arm_roll = arms[names.index('j_housing_wedge')]
        self.feet = [self.robot.get_link(leg+'_foot') for leg in ('FL','FR','RL','RR')]

    def set_heading(self, offset):
        self.qpos[:] = self.initial_qpos
        if np.any(offset):
            base = Rotation.from_quat(self.initial_qpos[:,[4,5,6,3]])
            rotated = (Rotation.from_euler('z',offset)*base).as_quat()
            self.qpos[:,3:7] = rotated[:,[3,0,1,2]]

    def reset(self):
        self.scene.reset()
        self.robot.set_qpos(self.qpos)
        ab.configure_position_gains(self.robot,self.arms,[self.plate])
        self.robot.control_dofs_position(self.targets,dofs_idx_local=self.arms)

    def state(self):
        robot = self.robot
        quat = robot.get_quat().cpu().numpy()
        rotation = Rotation.from_quat(quat[:,[1,2,3,0]]).inv()
        return (robot.get_pos().cpu().numpy().copy(), quat.copy(), rotation,
                rotation.apply(robot.get_vel().cpu().numpy()),rotation.apply(robot.get_ang().cpu().numpy()))

    def joints(self):
        return (self.robot.get_dofs_position(dofs_idx_local=self.legs).cpu().numpy(),
                self.robot.get_dofs_velocity(dofs_idx_local=self.legs).cpu().numpy())

    def tick(self,action,record_feet,*,after_step=None,kp=20.,kd=.5,final_goal_filter=None):
        goal = ab.REF+.25*action.numpy()[:,ab.JOINT_ORDER]
        if final_goal_filter is not None:
            goal=final_goal_filter(goal)
        feet,loads = [],[]
        for substep in range(2):
            q,dq = self.joints()
            demand=kp*(goal-q)-kd*dq
            if getattr(final_goal_filter,"motor_feedforward",None) is not None:
                demand+=final_goal_filter.motor_feedforward(substep,q)
            brake=getattr(final_goal_filter,"precision_brake",None)
            if brake is not None:
                demand=brake.effort(len(final_goal_filter.log)-1,substep,q,dq,demand)
            recorder=getattr(self,'brake_recording',None)
            if recorder is not None:recorder.record(demand)
            finish=getattr(self,'stand_finish',None)
            if finish is not None:
                demand=finish.effort(q,dq,demand)
            torque = np.clip(demand,np.clip(23.5*(-1-dq/30),-23.5,0),
                             np.clip(23.5*(1-dq/30),0,23.5))
            self.robot.control_dofs_force(torque,dofs_idx_local=self.legs)
            if finish is not None:
                finish.hand_to_stand()
            self.scene.step()
            if after_step is not None:
                after_step()
            if record_feet:
                p,f = foot_sample(self.robot,self.scene.entities[0],self.feet)
                feet.append(p[:,:,:2])
                loads.append(f)
        return feet,loads


def travel_frame(quat):
    w,x,y,z = quat.T
    yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    return yaw,np.cos(yaw),np.sin(yaw)


def projected_travel(delta,c,s,axis):
    if axis==0:
        return c*delta[...,0]+s*delta[...,1]
    return c*delta[...,1]-s*delta[...,0]


def apply_stop_thigh_reach(mean,reach,ticks_since_stop):
    elapsed=(ticks_since_stop+1)*.02
    weight=max(0.,min(1.,elapsed/.06,(.50-elapsed)/.24))
    offset=np.asarray(reach).reshape(-1,1)*weight/.25
    # All four thigh axes point along +y. A negative rotation shifts the feet forward.
    mean[:,1::3]-=mean.new_tensor(offset)


@torch.no_grad()
def collect(plant, agent, cases, motion, brake, warmup, *, evaluation, exploration_noise=None, lateral_feedback=0, step_clock=0, posture_clock=False, travel_mode=1, cross_track_gain=0., planted_context=False, command_context=False, pivot_gain=None, gait_parameters=None, straight_gains=None, support_feedback=False, joint_anchor=False, lateral_brake_gain=None, lateral_start_ticks=None, idle_actor=None, calibrated_start_ticks=None, along_lead_gains=None, action_blend=None, actor_probe_ticks=(), stop_command_memory=None, lead_gait_floor=None, swing_flexion_delta=None, lead_scale_min=0., moving_actor=None, planar_stop_gain=None, fr_landing_damping=None, lead_bias=1., stop_thigh_reach=None, gait_finish_ticks=None, lead_start_bias=None, forward_rhythm=False):
    cases = np.asarray(cases*2)
    lanes = len(cases)
    gains = np.broadcast_to(cross_track_gain,(lanes,))
    correct_path = np.any(gains)
    if planar_stop_gain is not None and lateral_brake_gain is not None:
        raise ValueError('Choose one planar stop law')
    stop_gain = lateral_brake_gain if planar_stop_gain is None else planar_stop_gain
    stop_axis = 1 if planar_stop_gain is None else travel_mode
    if exploration_noise is not None:
        if evaluation or exploration_noise.shape != (motion+brake,lanes,12):
            raise ValueError('Expected one standardized noise vector per sampled action')
    mode = cases[:,0].astype(int)
    if forward_rhythm:
        from go2_cts_forward_rhythm import WALK_CASES, DiagonalSupport, contact_context
        support_tracker = DiagonalSupport(lanes)
        if (any(tuple(case) not in WALK_CASES for case in cases)
                or straight_gains is None or len(straight_gains)!=2):
            raise ValueError('Walking rhythm requires the configured translation commands, and heading/brake gains')
    trim = mode==3
    plant.reset()
    history = CTSHistory(lanes)
    states, feet, loads, records = [],[],[],[]
    probes=[]
    target = np.zeros((lanes,2))
    if along_lead_gains is not None:
        lead_gain = np.broadcast_to(along_lead_gains,(lanes,))
        bias = np.broadcast_to(lead_bias,(lanes,))
        start_bias=np.broadcast_to(lead_start_bias,(lanes,)) if lead_start_bias is not None else None
        command_scales = np.ones((lanes,5),dtype=np.float32)
    for tick in range(-warmup,motion+brake+1):
        pos,quat,rot,vel,omega = plant.state()
        if tick >= 0:
            states.append(np.column_stack((pos,quat,vel,omega)))
        if tick == motion+brake:
            break
        cmd = np.zeros((lanes,3))
        if 0 <= tick < motion:
            cmd[np.where(~trim)[0],mode[~trim]] = cases[~trim,1]
            if lateral_start_ticks is not None:
                # Only shape the internal CTS request. Score the original constant command.
                durations = np.broadcast_to(lateral_start_ticks, (lanes,))
                slow = (mode == 1) & (abs(cases[:,1]) == .025) & (durations > 0)
                cmd[slow,1] *= np.minimum(1., tick / durations[slow])
        if tick == 0:
            yaw,c,s = travel_frame(quat)
            start_xy = pos[:,:2].copy()
            target = pos[:,:2]+np.column_stack((c*cases[:,1]-s*cases[:,2],s*cases[:,1]+c*cases[:,2]))
            anchor,onset_load = foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
        if straight_gains is not None and tick >= 0:
            heading_gain,brake_gain=(np.broadcast_to(g,(lanes,)) for g in straight_gains[:2])
            qw,qx,qy,qz=quat.T
            current=np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
            error=np.arctan2(np.sin(yaw-current),np.cos(yaw-current))
            if forward_rhythm:
                rhythm_heading = error
            eligible = mode<2 if forward_rhythm else mode==0
            straight=eligible & (heading_gain>0)
            cmd[straight,2]=np.clip((heading_gain*error-.2*omega[:,2])[straight],-.5,.5)
            if motion<=tick<motion+50:
                braking=eligible & (brake_gain>0)
                axis = mode[braking]
                cmd[braking,axis]=np.clip(-brake_gain[braking]*vel[braking,axis],-.65,.65)
            if len(straight_gains)==3 and tick>=motion:
                if tick==motion:
                    stop_origin=pos[:,:2].copy()
                hold_gain=np.broadcast_to(straight_gains[2],(lanes,))
                selected=(mode==0) & (hold_gain>0)
                error=rot.apply(np.column_stack((stop_origin-pos[:,:2],np.zeros(lanes))))[:,0]
                cmd[selected,0]=np.clip((hold_gain*error-brake_gain*vel[:,0])[selected],-.65,.65)
        if pivot_gain is not None and tick >= 0:
            turning = mode==2
            if tick==0 or tick==motion:
                pivot_origin = pos[:,:2].copy()
                pw,px,py,pz = quat.T
                pivot_yaw = np.arctan2(2*(pw*pz+px*py),1-2*(py*py+pz*pz))
            pw,px,py,pz = quat.T
            actual_yaw = np.arctan2(2*(pw*pz+px*py),1-2*(py*py+pz*pz))
            requested = cases[:,1]*tick*.02 if tick<motion else np.zeros(lanes)
            error = np.arctan2(np.sin(pivot_yaw+requested-actual_yaw),
                               np.cos(pivot_yaw+requested-actual_yaw))
            yaw_gain,xy_gain = (np.broadcast_to(g,(lanes,)) for g in pivot_gain[:2])
            if len(pivot_gain)==3 and tick>=motion:
                xy_gain=np.broadcast_to(pivot_gain[2],(lanes,))
            cmd[turning,2] += (yaw_gain*error)[turning]
            cmd[turning,2] = np.clip(cmd[turning,2],-.55,.55)
            offset = rot.apply(np.column_stack((pivot_origin-pos[:,:2],np.zeros(lanes))))[:,:2]
            correct = turning & (xy_gain>0)
            cmd[correct,:2] = np.clip(xy_gain[correct,None]*offset[correct]-.3*vel[correct,:2],-.2,.2)
        if correct_path and tick >= 0:
            selected = (gains!=0) & ((mode<2) if forward_rhythm else (mode==travel_mode))
            if stop_gain is not None and tick >= motion:
                selected[:] = False
            if tick == 0 or tick == motion:
                cross_origin = pos[:,:2].copy()
            delta = pos[:,:2]-cross_origin
            axis = mode[selected]
            orthogonal = 1-axis
            dx,dy = delta[selected].T
            cross_error = np.where(axis==1, c[selected]*dx+s[selected]*dy,
                                   -s[selected]*dx+c[selected]*dy)
            correction = -gains[selected]*cross_error - .30*vel[selected,orthogonal]
            cmd[selected,orthogonal] = np.clip(correction,-.20,.20)
        if stop_gain is not None and tick >= motion:
            if tick == motion:
                brake_origin = pos[:,:2].copy()
            brake_gains = np.broadcast_to(stop_gain,(lanes,))
            selected = (mode==stop_axis) & (brake_gains>0)
            displacement = np.column_stack((brake_origin-pos[:,:2],np.zeros(lanes)))
            correction = brake_gains[:,None]*rot.apply(displacement)[:,:2]-.3*vel[:,:2]
            cmd[selected,:2] = np.clip(correction[selected],-.20,.20)
        q,dq = plant.joints()
        sensors = np.column_stack((omega*.25,rot.apply([0,0,-1]),cmd*[2,2,.25],
                                  (q-ab.REF)[:,ab.LEG_ORDER],dq[:,ab.LEG_ORDER]*.05))
        frames = history.append(torch.as_tensor(sensors,dtype=torch.float32))
        if tick==motion and stop_command_memory is not None:
            # Keep encoder, IMU and applied action history. Scale only the
            # superseded longitudinal request in the four pre-stop frames.
            memory=np.broadcast_to(stop_command_memory,(lanes,))
            for lane in np.flatnonzero((mode==0) & (memory!=1.)):
                frames[lane,:-1,6].mul_(float(memory[lane]))

        if tick > 0:
            assert torch.equal(frames[:,-1,33:],last_action)
        task = torch.zeros(lanes,6)
        task[np.arange(lanes),mode] = 1.
        if tick >= 0:
            relative = rot.apply(np.column_stack((target-pos[:,:2],np.zeros(lanes))))[:,:2]
            task[trim,4:] = torch.as_tensor(relative[trim],dtype=torch.float32)
        if lateral_feedback and 0 <= tick < motion:
            selected = (mode == travel_mode) & (cases[:,1] * lateral_feedback > 0)
            along = projected_travel(pos[:,:2]-start_xy,c,s,travel_mode)
            error = tick*.02*cases[:,1] - along
            task[selected,5] = torch.as_tensor(error[selected],dtype=torch.float32)
        if step_clock and 0 <= tick < motion:
            # One scalar phase, active only for the slowest signed lateral command.
            slow = (mode == travel_mode) & (cases[:,1]*step_clock > 0) & (abs(cases[:,1]) <= .026)
            phase = float(np.sin(2*np.pi*1.6*tick*.02))
            if posture_clock:
                # Full flexion near measured Home roll; zero for the loaded capture pose.
                roll = plant.robot.get_dofs_position(dofs_idx_local=[plant.arm_roll]).detach().cpu().reshape(-1)
                weight = ((roll + 1.4)/1.3).clamp(0.,1.)
                task[slow,4] = phase * weight[slow]
            else:
                task[slow,4] = phase
        if gait_parameters is not None:
            # One outer-policy action per episode: knee/hip excursion and cadence.
            gait = np.zeros((lanes,5),dtype=np.float32)
            if 0 <= tick < motion:
                phase = 2*np.pi*tick*.02*gait_parameters[:,2]
                gait[:,:2] = np.column_stack((np.sin(phase),np.cos(phase)))
                gait[:,2:4] = gait_parameters[:,:2]
            elif tick>=motion and gait_finish_ticks is not None:
                # Continue the in-flight phase under the zero external request.
                duration=np.broadcast_to(gait_finish_ticks,(lanes,))
                elapsed=tick-motion
                finishing=duration>elapsed
                phase=2*np.pi*tick*.02*gait_parameters[finishing,2]
                gait[finishing,:2]=np.column_stack((np.sin(phase),np.cos(phase)))
                weight=1.-(elapsed+1)/duration[finishing]
                gait[finishing,2:4]=gait_parameters[finishing,:2]*weight[:,None]
            if tick >= 0:
                gait[:,4] = cases[:,1]
            task = torch.cat((task,torch.from_numpy(gait)),dim=1)
        if along_lead_gains is not None:
            command_scales = np.roll(command_scales,-1,axis=1)
            command_scales[:,-1] = 1.
            if 0<=tick<motion:
                delta = pos[:,:2]-start_xy
                along = (c*delta[:,1]-s*delta[:,0] if travel_mode==1
                         else c*delta[:,0]+s*delta[:,1])
                travel = np.sign(cases[:,1])*along
                lead = travel-tick*.02*abs(cases[:,1])
                selected = (mode==travel_mode)&(abs(cases[:,1])==.025)&(lead_gain>0)
                feedforward=bias
                if start_bias is not None and tick<50:
                    feedforward=bias+(1.-tick/50.)*(start_bias-bias)
                command_scales[selected,-1] = np.clip(feedforward[selected]-lead_gain[selected]*lead[selected],lead_scale_min,1.)
                if calibrated_start_ticks is not None:
                    duration=np.broadcast_to(calibrated_start_ticks,(lanes,))
                    ramp=selected & (duration>0)
                    command_scales[ramp,-1]*=np.minimum(1.,tick/duration[ramp])
            if lead_gait_floor is not None:
                if gait_parameters is None or not 0<=lead_gait_floor<=1:
                    raise ValueError('Lead-based gait amplitude requires a gait table and a floor in [0,1]')
                # Scale only knee/thigh excursions, leaving phase and the CTS base task intact.
                amplitudes=lead_gait_floor+(1.-lead_gait_floor)*np.maximum(command_scales[:,-1],0.)
                task[:,8:10]*=torch.from_numpy(amplitudes[:,None])
            task = torch.cat((task,torch.from_numpy(command_scales)),dim=1)
        if calibrated_start_ticks is not None and along_lead_gains is None:
            durations = np.broadcast_to(calibrated_start_ticks, (lanes,))
            selected = (mode==1) & (abs(cases[:,1])==.025) & (durations>0)
            times = np.arange(tick-4,tick+1)
            scale = np.ones((lanes,5),dtype=np.float32)
            scaling = np.clip(times[None,:]/durations[selected,None],0.,1.)
            scale[selected] = np.where((times>=0)&(times<motion),scaling,1.)
            task = torch.cat((task,torch.from_numpy(scale)),dim=1)
        if forward_rhythm:
            contacts = loads[-1] if tick>0 else onset_load if tick==0 else np.zeros((lanes,4))
            heading_error = rhythm_heading if tick>=0 else np.zeros(lanes)
            if tick > 0:
                for sample in loads[-2:]:
                    support_tracker.observe(sample)
            extra = contact_context(0 <= tick < motion, support_tracker.side, heading_error, contacts)
            task = torch.cat((task, torch.from_numpy(extra)), dim=1)
        if command_context:
            # Hold the last issued command through its braking interval. Warmup is idle.
            issued = torch.as_tensor(cases[:,1:2],dtype=torch.float32) if tick >= 0 else torch.zeros(lanes,1)
            task = torch.cat((task,issued),dim=1)
        if planted_context:
            # Freeze the loaded joint reference that was actually applied just before the command.
            if tick == 0:
                planted_anchor = history.previous.clone()
                planted_height = pos[:,2].copy()
                planted_joint = frames[:,-1,9:21].clone()
            extra = torch.zeros(lanes,16)
            if tick >= 0:
                extra[trim,0] = 1.
                extra[trim,1:13] = planted_anchor[trim]
                requested = rot.apply(np.column_stack((target-start_xy,np.zeros(lanes))))[:,:2]
                extra[trim,13:15] = torch.as_tensor(requested[trim],dtype=torch.float32)
                ramp = np.where(cases[:,1]>0,20,50)
                extra[trim,15] = torch.as_tensor(np.minimum((tick+1)/ramp[trim],1.),dtype=torch.float32)
            task = torch.cat((task,extra),dim=1)
            if support_feedback:
                drift = torch.zeros(lanes,9)
                if tick > 0:
                    delta = feet[-1] - anchor[:,:,:2]
                    body_delta = np.einsum('nij,nkj->nki',rot.as_matrix()[:,:2,:2],delta)
                    drift[:,:8] = torch.from_numpy(body_delta.reshape(lanes,8).astype('f'))
                    drift[:,8] = torch.from_numpy((planted_height-pos[:,2]).astype('f'))
                task = torch.cat((task,drift),dim=1)
            if joint_anchor:
                initial_joint = planted_joint if tick>=0 else torch.zeros(lanes,12)
                task = torch.cat((task,initial_joint),dim=1)
            mirrored_planted=getattr(agent.actor,'issued_lateral',False)
            if mirrored_planted or getattr(agent.actor,'forward_scale',None) is not None:
                forward=trim & (cases[:,1]>0) & (cases[:,2]==0) & (tick>=0)
                task=torch.cat((task,torch.as_tensor(forward,dtype=task.dtype)[:,None]),dim=1)
            if mirrored_planted:
                lateral=trim & (cases[:,1]==0) & (tick>=0)
                issued_y=np.where(lateral,cases[:,2],0.)
                task=torch.cat((task,torch.as_tensor(issued_y,dtype=task.dtype)[:,None]),dim=1)
        if tick < 0 and idle_actor is not None:
            # The integrated controller starts idle on the original CTS forward-task slot.
            idle_task = torch.zeros(lanes,6)
            idle_task[:,0] = 1.
            mean = torch.cat([idle_actor(frames[i:i+1],idle_task[i:i+1]) for i in range(lanes)])
        elif moving_actor is not None and 0<=tick<motion:
            mean = torch.cat([moving_actor(frames[i:i+1],task[i:i+1]) for i in range(lanes)])
        elif evaluation or exploration_noise is not None:
            mean = torch.cat([agent.actor(frames[i:i+1],task[i:i+1]) for i in range(lanes)])
        else:
            mean = agent.actor(frames,task)
        if swing_flexion_delta is not None and 0<=tick<motion:
            if not evaluation or gait_parameters is None:
                raise ValueError('Per-foot swing comparison requires a deterministic gait')
            # Same diagonal phase and thigh/calf coupling as the sampled gait.
            phase=task[:,6:7]*task.new_tensor([1.,-1.,-1.,1.])
            flex=phase.clamp_min(0.)*torch.as_tensor(swing_flexion_delta,dtype=task.dtype)
            addition=torch.stack((torch.zeros_like(flex),.5*flex,-flex),dim=2).flatten(1)/.25
            mean=mean+addition
        if fr_landing_damping is not None and 0<=tick<motion:
            if not evaluation or gait_parameters is None:
                raise ValueError('Front-right landing damping requires a deterministic gait clock')
            # Front-right swing is the negative sine half-cycle. Taper the added
            # damping into touchdown using only phase and measured calf velocity.
            late_swing=(task[:,6]<0)*task[:,7].clamp_min(0.)
            calf=5  # CTS joint order: FL hip/thigh/calf, then FR hip/thigh/calf.
            velocity=frames[:,-1,21+calf]/.05
            damping=torch.as_tensor(fr_landing_damping,dtype=task.dtype)
            mean[:,calf]-=damping*late_swing*velocity/(20.*.25)
        if tick>=0 and action_blend is not None:
            if idle_actor is None or not evaluation:
                raise ValueError('Action interpolation requires an original CTS actor in deterministic evaluation')
            weight=action_blend[int(tick>=motion)]
            # Keep the frozen training candidate bit-identical for its control lanes.
            for idx in np.flatnonzero(weight!=1.):
                prior=idle_actor(frames[idx:idx+1],task[idx:idx+1,:6])
                mean[idx:idx+1]=torch.lerp(prior,mean[idx:idx+1],float(weight[idx]))
        if stop_thigh_reach is not None and motion<=tick<motion+25:
            if tick==motion:
                # Record the measured forward speed once, while the external request is zero.
                reach=np.broadcast_to(stop_thigh_reach,(lanes,))*np.clip(vel[:,0],0.,1.2)
                reach=np.where((mode==0)&(cases[:,1]==1.),reach,0.)
            apply_stop_thigh_reach(mean,reach,tick-motion)
        action = mean
        if tick in actor_probe_ticks:
            probes.append((tick,frames.cpu().numpy().copy(),task.cpu().numpy().copy(),mean.cpu().numpy().copy()))
        if tick >= (motion if moving_actor is not None else 0) and not evaluation:
            distribution = agent.distribution(mean)
            if exploration_noise is None:
                action = distribution.sample()
            else:
                action = mean + agent.log_std.exp()*exploration_noise[tick]
            records.append((frames,task,action,distribution.log_prob(action),agent.value(frames,task)))
        history.applied(action)
        last_action = action
        f,l = plant.tick(action,tick>=0)
        feet.extend(f)
        loads.extend(l)
    result = dict(state=np.stack(states), feet=np.stack(feet),loads=np.stack(loads),anchor=anchor[:,:,:2],
                  target=target,cases=cases,motion=motion,brake=brake)
    if probes:
        for key,values in zip(('probe_ticks','probe_history','probe_task','probe_mean'),zip(*probes)):
            result[key]=np.stack(values)
    assert all(np.isfinite(v).all() for v in result.values())
    return result, records
