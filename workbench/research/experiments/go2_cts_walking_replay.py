"""Replay fixed commands and transitions with the accepted specialists and an explicit idle policy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import go2_flat_ab as ab
from go2_cts_actor import CTSActor, CTSHistory
from go2_cts_rollout import Plant, apply_stop_thigh_reach, projected_travel, travel_frame
from go2_flat_comparison import CASES, measure


# Fixed before replay. Durations vary and no training episode contains these switches.
HELD_OUT = {
    'decelerate-left-pivot': [(100,163,(1.,0,0)),(163,238,(.5,0,0)),(238,315,(0,.025,0)),(315,400,(0,0,-.15))],
    'reverse-lateral': [(100,187,(0,-.08,0)),(218,297,(0,.05,0)),(297,381,(0,-.025,0))],
}


def switch_metrics(trace,segments,route_ids=None,route_names=None):
    rows = []
    for start,end,command in segments:
        pose = trace[start:end+1]
        w,x,y,z = pose[:,3:7].T
        yaw = np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        dx,dy = pose[-1,:2]-pose[0,:2]
        c,s = np.cos(yaw[0]),np.sin(yaw[0])
        row=dict(start=start,end=end,command=list(command),actual=[float(c*dx+s*dy),
                         float(-s*dx+c*dy),float(yaw[-1]-yaw[0])],
                         target=(np.array(command)*.02*(end-start)).tolist())
        offset=pose[:,:2]-pose[0,:2]
        if command[2]:
            row['max_center_mm']=float(1000*np.linalg.norm(offset,axis=1).max())
        else:
            orthogonal=np.array([-s,c]) if command[0] else np.array([c,s])
            row['max_cross_mm']=float(1000*np.max(np.abs(offset@orthogonal)))
        if route_ids is not None:
            ids,counts=np.unique(route_ids[start:end],return_counts=True)
            row['route_ticks']={route_names[k]:int(n) for k,n in zip(ids,counts)}
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial-actor', type=Path, default=Path(__file__).with_name('actor-init.pt'))
    parser.add_argument('--stages',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=83)
    parser.add_argument('--right-50-transitions',action='store_true',
                        help='Compare the same rightward step after idle, leftward walking, and reversal')
    parser.add_argument('--walking-circuit',action='store_true',
                        help='Replay forward, lateral, pivot, backward and final braking in one episode')
    parser.add_argument('--medium-circuit',action='store_true',
                        help='Replay the configured intermediate speeds and a decelerating, turning course')
    parser.add_argument('--right-50-holdout',action='store_true',
                        help='Replay other rightward step durations, prior motion and starting headings')
    parser.add_argument('--right-50-lead-multiplier',type=float,
                        help='Increase existing along-track feedback only when the 50 mm/s right gait runs ahead')
    parser.add_argument('--evaluate-candidates',action='store_true',
                        help='Measure explicit candidate checkpoints before independent verification')
    parser.add_argument('--square-lap',action='store_true',help='Run a 0.4 m square with measured corners and four 90 degree turns')
    parser.add_argument('--specialist-holdouts',action='store_true',help='Replay measured crawl and high-speed stop cases in the combined controller')
    args = parser.parse_args()
    transitions=dict(HELD_OUT)
    transition_headings={}
    if args.walking_circuit:
        transitions['walking-circuit'] = [
            (100,185,(1.,0.,0.)), (185,265,(0.,-.05,0.)),
            (265,365,(0.,0.,-.15)), (365,495,(-.08,0.,0.))]
        transitions['forward-crawl-reverse'] = [
            (100,195,(.08,0.,0.)), (195,345,(.025,0.,0.)), (345,495,(-.025,0.,0.))]
    if args.right_50_transitions:
        right=(297,381,(0.,-.05,0.))
        left=(218,297,(0.,.05,0.))
        transitions.update({'idle-right-50':[right],
                            'left-right-50':[left,right],
                            'right-left-right-50':[(100,187,(0.,-.05,0.)),left,right]})
    if args.right_50_holdout:
        for ticks in (67,106,138):
            for heading in (-.065,.065):
                right=(276,276+ticks,(0.,-.05,0.))
                left=(183,276,(0.,.05,0.))
                for prior,segments in [('idle',[]),('left',[left]),('reversal',[(100,168,(0.,-.05,0.)),left])]:
                    key=f'right50-{prior}-{ticks}-{heading:+.3f}'
                    transitions[key]=[*segments,right]
                    transition_headings[key]=heading
    if args.specialist_holdouts:
        for speed,conditions in [
            (.025,[(238,-.035),(257,.035),(278,-.085),(293,.085)]),
            (1.,[(209,.05),(209,-.05),(289,-.06),(289,.11),(217,-.07),(281,.10)])]:
            for ticks,heading in conditions:
                name=f'combined-forward-{speed}-{ticks}-{heading:+.3f}'
                transitions[name]=[(100,100+ticks,(speed,0.,0.))]
                transition_headings[name]=heading
    summary = json.loads(args.stages.read_text())
    original = CTSActor()
    right_lead=args.right_50_lead_multiplier
    if right_lead is None:
        right_lead=summary.get('right',{}).get('lead_multiplier_50',1.)
    original.load_state_dict(torch.load(args.initial_actor,map_location='cpu')['actor'])
    actors = {'original':original.eval()}
    forward_stop_actor=None
    forward_speeds = summary.get('forward',{}).get('speeds')
    calibrated = {}
    fixed_gaits = {}
    gait_exports = {}
    export_errors = {}
    gait_tables = {}
    pose_feedback = {}
    routed = set()
    crawls=('left-crawl','right-crawl','forward-crawl','back-crawl')
    medium=('forward-medium','back-medium','left-medium','right-medium')
    medium_routes={}
    for name in ('left','right','forward-low','back-low','pivot-left','pivot-right','forward',*crawls,*medium):
        stage = summary.get(name,{})
        if not stage.get('checkpoint'):
            continue
        ck = Path(stage['checkpoint'])
        if name in ('left','right','forward-low','back-low',*crawls,*medium):
            side = '1' if name.split('-')[0] in ('left','forward') else '-1'
            if not args.evaluate_candidates and not all(stage.get('verification',{}).get('results',{}).get(side,[False])):
                continue
            saved = torch.load(Path(stage.get('calibration',ck)),map_location='cpu',weights_only=False)
            if stage.get('command_context'):
                routed.add(name)
            calibrated[name] = dict(mode=saved.get('travel_mode',1),feedback=saved['feedback_gain'],
                                    swing=saved.get('swing_rad',0.),roll=saved.get('posture_clock',False),
                                    cross=saved.get('cross_track_gain',0.),
                                    along_stop={float(v):g for v,g in stage.get('longitudinal_stop_gains',{}).items()},
                                    stop_gains={float(v):g for v,g in stage.get('stop_xy_gains',{}).items()})
            if name in medium:
                axis=calibrated[name]['mode']
                assert axis==int(name in ('left-medium','right-medium'))
                for speed in stage['speeds']:
                    if speed*float(side) not in (.12,.16,.20):
                        raise ValueError('Expected a signed intermediate walking speed')
                    command=(speed,0.,0.) if axis==0 else (0.,speed,0.)
                    medium_routes[command]=name
            if stage.get('fixed_gait_contract'):
                contract=json.loads(Path(stage['fixed_gait_contract']).read_text())
                if contract['axis']!=('x' if calibrated[name]['mode']==0 else 'y'):
                    raise ValueError('Fixed gait contract and calibration axes differ')
                fixed_gaits[name]=contract
            if stage.get('gait_checkpoint'):
                # The episode-level PPO uses measured arm roll and signed speed at onset.
                from go2_cts_gait_parameters import apply_gait
                learned = torch.load(stage['gait_checkpoint'], map_location='cpu', weights_only=False)
                choices = learned['logits'].argmax(-1).numpy()
                table = np.column_stack([np.take(levels, choices[:, col])
                                         for col, levels in enumerate(learned['levels'])])
                speeds = set(stage['gait_speeds'])
                sign = float(side)
                if name not in ('left','right') or not speeds or not speeds <= {sign*.05}:
                    raise ValueError('Expected a signed 50 mm/s lateral specialist')
                gait_tables[name] = (table, speeds)
                if stage.get('verify_gait_export'):
                    gait_exports[name]=torch.jit.load(stage['verify_gait_export']).eval()
                    export_errors[name]={'moving':0,'braking':0,'max_error':0.}
            export = ck.with_name('accepted-actor.pt')
        else:
            if not args.evaluate_candidates and not all(stage.get('verification',{}).get('flags',{'absent':False}).values()):
                continue
            saved = torch.load(ck,map_location='cpu',weights_only=False)
            if 'yaw_gain' in saved or 'brake' in saved:
                pose_feedback[name] = saved
                if stage.get('brake_selection'):
                    selection=json.loads(Path(stage['brake_selection']).read_text())
                    if name=='forward':
                        if not args.evaluate_candidates and (selection['fit_passes']!=12 or selection['independent_passes']!=16):
                            raise ValueError('Forward brake selection failed the paired physical checks')
                        saved['hold_gain']=selection['hold_gain']
                        saved['brake']=selection.get('brake_velocity_gain',saved['brake'])
                        saved['brake_actor_weight']=selection.get('brake_actor_weight',1.)
                        if selection.get('stop_checkpoint'):
                            if not stage.get('stop_export'):
                                raise ValueError('Selected forward stop checkpoint requires its frozen export')
                            forward_stop_actor=torch.jit.load(stage['stop_export']).eval()
                            saved['stop_thigh_reach']=selection.get('stop_thigh_reach',0.)
                        if selection.get('stop_command_memory',1.)!=1.:
                            raise ValueError('This replay requires preserved longitudinal command history')
                    elif name=='pivot-right':
                        if not args.evaluate_candidates and (selection['fit_score'][0]!=16 or not all(all(v) for v in selection['independent_flags'].values())):
                            raise ValueError('Pivot brake selection failed the paired physical checks')
                        saved['stop_xy_gain']=selection['right_brake_xy']
                    else:
                        raise ValueError('No verified brake selection for this route')
            export = ck.with_name('actor.pt')
        actors[name] = torch.jit.load(str(stage.get('export',export))).eval()
    cases = ab.COMMANDS + [(v,0.,0.) for v in (.75,1.,1.25)]
    if args.medium_circuit:
        course=[(.20,0.,0.),(.12,0.,0.),(0.,.16,0.),(-.20,0.,0.)]
        if not all(command in medium_routes for command in course):
            raise ValueError('Missing a selected intermediate-speed route for the course')
        for cmd,name in medium_routes.items():
            case=f'{name}-{sum(cmd):+.2f}'
            transitions[case]=[(100,400,cmd)]
            transition_headings[case]=.015
        transitions['medium-circuit']=[(100+i*90,190+i*90,cmd) for i,cmd in enumerate(course)]
    extra_cases = [(0., speed, 0.) for _, speeds in gait_tables.values() for speed in sorted(speeds)]
    cases.extend(extra_cases)
    cases.extend([(0.,0.,0.)]*len(transitions))
    laps=[]
    if args.square_lap:
        from go2_cts_square import SquareLap
        if (.20,0.,0.) not in medium_routes or 'pivot-left' not in actors:
            raise ValueError('Square lap needs forward 0.20 m/s and left pivot')
        laps=[SquareLap(),SquareLap()]
        cases=[(0.,0.,0.)]
        transitions={}
        transition_headings={}
    n = len(cases)
    plant = Plant(n,physics_seed=args.seed)
    if transition_headings:
        headings=[0.]*(n-len(transitions))+[transition_headings.get(key,0.) for key in transitions]
        plant.set_heading(np.array(headings*2))
    plant.reset()
    history = CTSHistory(n*2)
    previous = np.zeros((2*n,3))
    started = np.zeros(2*n,int)
    anchor = np.zeros((2*n,2))
    side_axis = np.zeros_like(anchor)
    cross_origin = np.zeros_like(anchor)
    reference_yaw = np.zeros(2*n)
    brake_start = np.zeros(2*n,int)
    stop_forward_speed=np.zeros(2*n)
    issued = np.zeros(2*n)
    onset_roll = np.zeros(2*n)
    scale_history=np.ones((2*n,5),dtype=np.float32)
    route = ['original']*(2*n)
    gait_row = np.full(2*n,-1,int)
    active_mode = np.zeros(2*n,int)
    collector_frame = np.zeros((2*n,2),dtype=np.float32)
    trace, routes, foot_xy, loads = [],[],[],[]
    names = ['original','forward','left','right','pivot-left','pivot-right','forward-low','back-low']
    names.extend(key for key in crawls if key in actors)
    names.extend(key for key in medium if key in actors)
    for tick in range(5500 if laps else 650):
        cmd = np.tile(cases,(2,1)) if 100 <= tick < 400 else np.zeros_like(previous)
        if not laps and 100 <= tick < 500:
            cmd[[12,12+n]] = ab.TRANSITION[(tick-100)//100]
        for lane,segments in enumerate(transitions.values(),start=n-len(transitions)):
            for start,end,command in segments:
                if start<=tick<end:
                    cmd[[lane,lane+n]] = command
                    break
        pos,quat,rotation,vel,omega = plant.state()
        if laps:
            cmd=np.array([lap.command(tick,pos[i,:2],quat[i]) for i,lap in enumerate(laps)])
        q,dq = plant.joints()
        trace.append(np.column_stack((pos,quat,vel,omega,cmd,q)))
        task = torch.zeros(2*n,6)
        roll = plant.robot.get_dofs_position(dofs_idx_local=[plant.arm_roll]).detach().cpu().numpy().reshape(-1)
        internal = cmd.copy()
        scale_history=np.roll(scale_history,-1,axis=1)
        scale_history[:,-1]=1.
        for i,(vx,vy,wz) in enumerate(cmd):
            w,x,y,z = quat[i]
            yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            if not np.any(cmd[i]) and np.any(previous[i]):
                brake_start[i] = tick
                stop_forward_speed[i]=np.clip(vel[i,0],0.,1.2)
                cross_origin[i] = pos[i,:2]
                if active_mode[i]==2:
                    reference_yaw[i] = yaw
            if np.any(cmd[i]) and np.any(previous[i] != cmd[i]):
                started[i] = tick
                anchor[i] = pos[i,:2]
                cross_origin[i] = pos[i,:2]
                reference_yaw[i] = yaw
                side_axis[i] = [-np.sin(yaw),np.cos(yaw)]
                active_mode[i] = np.argmax(abs(cmd[i]))
                issued[i] = cmd[i,active_mode[i]]
                onset_roll[i] = roll[i]
                if vx < 0: name = 'back-low'
                elif 0 < vx <= .2 and 'forward-low' in actors: name = 'forward-low'
                elif vx > 0 and (forward_speeds is None or vx in forward_speeds): name = 'forward'
                elif vy:
                    name = 'left' if vy > 0 else 'right'
                    crawl=name+'-crawl'
                    if crawl in fixed_gaits and vy==fixed_gaits[crawl]['speed_m_s']:
                        name=crawl
                elif wz: name = 'pivot-left' if wz > 0 else 'pivot-right'
                else: name = 'original'
                if vx and active_mode[i]==0:
                    crawl='forward-crawl' if vx>0 else 'back-crawl'
                    if crawl in fixed_gaits and vx==fixed_gaits[crawl]['speed_m_s']:
                        name=crawl
                name=medium_routes.get((vx,vy,wz),name)
                if name in medium or 'lead_bias_home_capture' in fixed_gaits.get(name,{}) or (name=='forward' and forward_stop_actor is not None):
                    heading,cosine,sine=travel_frame(quat[i:i+1])
                    collector_frame[i]=(cosine[0],sine[0])
                    if name=='forward':
                        reference_yaw[i]=heading[0]
                if name in fixed_gaits and issued[i]!=fixed_gaits[name]['speed_m_s']:
                    name='original'
                if 'speeds' in summary.get(name,{}):
                    if np.count_nonzero(cmd[i])!=1 or issued[i] not in summary[name]['speeds']:
                        name='original'
                route[i] = name if name in actors else 'original'
                gait_row[i] = -1
                if name in gait_tables and vy in gait_tables[name][1]:
                    gait_row[i] = int(roll[i] < -.75)*2 + 1
            task[i,active_mode[i]] = 1
            if route[i] in pose_feedback:
                gains=pose_feedback[route[i]]
                angle=reference_yaw[i]+wz*(tick-started[i])*.02-yaw
                angle=np.arctan2(np.sin(angle),np.cos(angle))
                if active_mode[i]==2:
                    internal[i,2]=np.clip(wz+gains['yaw_gain']*angle,-.55,.55)
                    xy_gain=gains.get('stop_xy_gain',gains['xy_gain']) if not wz else gains['xy_gain']
                    if xy_gain:
                        err_world=cross_origin[i]-pos[i,:2]
                        err_body=rotation[i].apply(np.r_[err_world,0.])[:2]
                        internal[i,:2]=np.clip(xy_gain*err_body-.3*vel[i,:2],-.2,.2)
                else:
                    exact_stop=route[i]=='forward' and forward_stop_actor is not None
                    if gains['heading']:
                        if exact_stop:
                            measured,_,_=travel_frame(quat[i:i+1])
                            diff=np.float32(reference_yaw[i])-measured[0]
                            angle=np.arctan2(np.sin(diff),np.cos(diff))
                        internal[i,2]=np.clip(gains['heading']*angle-.2*omega[i,2],-.5,.5)
                    if gains['cross']:
                        err=(projected_travel(pos[i,:2]-cross_origin[i].astype(pos.dtype),*collector_frame[i],1)
                             if exact_stop else (pos[i,:2]-cross_origin[i])@side_axis[i])
                        internal[i,1]=np.clip(-gains['cross']*err-.3*vel[i,1],-.2,.2)
                    if not vx and tick-brake_start[i]<50 and gains['brake']:
                        internal[i,0]=np.clip(-gains['brake']*vel[i,0],-.65,.65)
                    if not vx and gains.get('hold_gain',0.):
                        delta=(cross_origin[i].astype(pos.dtype) if exact_stop else cross_origin[i])-pos[i,:2]
                        err=rotation[i].apply(np.r_[delta,0.])[0]
                        internal[i,0]=np.clip(gains['hold_gain']*err-gains['brake']*vel[i,0],-.65,.65)
            if route[i] in calibrated:
                settings = calibrated[route[i]]
                axis = settings['mode']
                forward_axis = np.array([side_axis[i,1],-side_axis[i,0]])
                along_axis = side_axis[i] if axis==1 else forward_axis
                cross_axis = forward_axis if axis==1 else side_axis[i]
                if not np.any(cmd[i]) and np.any(previous[i]):
                    cross_origin[i] = pos[i,:2]
                cross_gain = (gait_tables[route[i]][0][gait_row[i],0]
                              if gait_row[i]>=0 else settings['cross'])
                if route[i] in fixed_gaits:
                    contract=fixed_gaits[route[i]]
                    row=int(onset_roll[i]<contract['arm_roll_split_rad'])
                    cross_gain=contract['params_home_capture'][row][0]
                # Keep the standalone collector's native position precision and
                # multiply/add order when the intermediate policy runs in the circuit.
                collector_coordinates=route[i] in medium or 'lead_bias_home_capture' in fixed_gaits.get(route[i],{})
                if collector_coordinates:
                    cosine,sine=collector_frame[i]
                    offset=pos[i,:2]-cross_origin[i].astype(pos.dtype)
                if cross_gain:
                    error = (projected_travel(offset,cosine,sine,1-axis) if collector_coordinates
                             else (pos[i,:2]-cross_origin[i])@cross_axis)
                    internal[i,1-axis] = np.clip(-cross_gain*error-.3*vel[i,1-axis],-.2,.2)
                requested = cmd[i,axis]
                if not requested:
                    stop_gain=settings['stop_gains'].get(issued[i],0.)
                    along_gain=settings['along_stop'].get(issued[i],
                        fixed_gaits.get(route[i],{}).get('longitudinal_stop_gain',0.))
                    displacement_xy=-offset if collector_coordinates else cross_origin[i]-pos[i,:2]
                    if along_gain:
                        error=rotation[i].apply(np.r_[displacement_xy,0.])[0]
                        internal[i,0]=np.clip(along_gain*error,-.65,.65)
                    if stop_gain:
                        displacement=rotation[i].apply(np.r_[displacement_xy,0.])[:2]
                        internal[i,:2]=np.clip(stop_gain*displacement-.3*vel[i,:2],-.2,.2)
                    continue
                feedback,swing,use_roll = settings['feedback'],settings['swing'],settings['roll']
                t = (tick-started[i])*.02
                if route[i] in fixed_gaits and 'lead_gain_per_m' in fixed_gaits[route[i]]:
                    signed_axis_distance=(projected_travel(offset,cosine,sine,axis) if collector_coordinates
                                          else (pos[i,:2]-anchor[i])@along_axis)
                    lead=np.sign(requested)*signed_axis_distance-abs(requested)*t
                    lead_gain=contract['lead_gain_home_capture'][row] if 'lead_gain_home_capture' in contract else contract['lead_gain_per_m']
                    bias=contract.get('lead_bias_home_capture',[1.,1.])[row]
                    if 'lead_start_bias_home_capture' in contract:
                        scale_ramp=max(0.,1.-(tick-started[i])/contract['lead_bias_ramp_ticks'])
                        bias+=scale_ramp*(contract['lead_start_bias_home_capture'][row]-bias)
                    scale_history[i,-1]=np.clip(bias-lead_gain*lead,contract.get('lead_scale_min',0.),1.)
                if feedback:
                    distance=(projected_travel(offset,cosine,sine,axis) if collector_coordinates
                              else (pos[i,:2]-anchor[i])@along_axis)
                    error=requested*t-distance
                    if requested==-.05 and route[i]=='right' and error>0:
                        error*=right_lead
                    task[i,5] = float(error)
                if swing and abs(requested)<=.026:
                    weight = np.clip((roll[i]+1.4)/1.3,0.,1.) if use_roll else 1.
                    task[i,4] = float(weight*np.sin(2*np.pi*1.6*t))
        obs = np.column_stack((omega*.25,rotation.apply([0,0,-1]),internal*[2,2,.25],
                               (q-ab.REF)[:,ab.LEG_ORDER],dq[:,ab.LEG_ORDER]*.05))
        frames = history.append(torch.as_tensor(obs,dtype=torch.float32))
        outputs=[]
        for i,key in enumerate(route):
            context=task[i:i+1]
            if key in routed:
                context=torch.cat((context,context.new_tensor([[issued[i]]])),dim=1)
            if key in fixed_gaits:
                elapsed=(tick-started[i])*.02 if np.any(cmd[i]) else -1.
                inputs=(frames[i:i+1],context[:,:6],context.new_tensor([[onset_roll[i]]]),
                        torch.tensor([[elapsed]],dtype=torch.float64))
                if 'lead_gain_per_m' in fixed_gaits[key]:
                    inputs+=(torch.from_numpy(scale_history[i:i+1]),)
                mean=actors[key](*inputs)
            elif key=='forward' and forward_stop_actor is not None and not np.any(cmd[i]):
                mean=forward_stop_actor(frames[i:i+1],context)
            else:
                mean = actors[key](frames[i:i+1],context)
            if key=='forward' and not np.any(cmd[i]):
                weight=pose_feedback.get(key,{}).get('brake_actor_weight',1.)
                if weight!=1.:
                    prior=original(frames[i:i+1],context[:,:6])
                    mean=torch.lerp(prior,mean,weight)
                reach=pose_feedback.get(key,{}).get('stop_thigh_reach',0.)
                if reach and tick-brake_start[i]<25:
                    apply_stop_thigh_reach(mean,reach*stop_forward_speed[i],tick-brake_start[i])
            if gait_row[i]>=0 and cmd[i,1]:
                _, knee, hip, frequency = gait_tables[key][0][gait_row[i]]
                phase = 2*np.pi*(tick-started[i])*.02*frequency
                params = mean.new_tensor([[np.sin(phase), np.cos(phase), knee, hip]])
                mean = apply_gait(mean, mean.new_tensor([[issued[i]]]), params)
            if key in gait_exports and gait_row[i]>=0:
                moving=bool(cmd[i,1])
                since=tick-(started[i] if moving else brake_start[i])
                if since in (0,1,20,60,120):
                    elapsed=since*.02 if moving else -1.
                    fixed=gait_exports[key](frames[i:i+1],context[:,:6],context.new_tensor([[onset_roll[i]]]),
                                            torch.tensor([[elapsed]],dtype=torch.float64))
                    torch.testing.assert_close(fixed,mean,rtol=0.,atol=1e-6)
                    record=export_errors[key]
                    record['moving' if moving else 'braking']+=1
                    record['max_error']=max(record['max_error'],float((mean-fixed).abs().max()))
            outputs.append(mean)
        action=torch.cat(outputs)
        history.applied(action)
        f,l = plant.tick(action,True)
        foot_xy.extend(f)
        loads.extend(l)
        routes.append([names.index(key) for key in route])
        previous = cmd.copy()
        if laps and all(lap.phase=='done' for lap in laps):
            break
    tr = np.stack(trace)
    assert tr.shape == (tick+1 if laps else 650,n*2,28) and np.isfinite(tr).all()
    np.savez_compressed('replay.npz',trace=tr,routes=routes,route_names=names,foot_xy=foot_xy,loads=loads)
    if laps:
        result={pose:lap.result(tr[:,j]) for j,(pose,lap) in enumerate(zip(('home','capture'),laps))}
        Path('lap.json').write_text(json.dumps(result,indent=2))
        if any(r['phase']!='done' or r['fall'] for r in result.values()):
            raise RuntimeError('Square lap incomplete; see lap.json')
        return
    rows = []
    switch_rows = []
    extra_names = [f'lateral-{vy:+.3f}' for _,vy,_ in extra_cases]
    for i,case in enumerate((CASES+['forward-0.75','forward-1','forward-1.25']+extra_names+list(transitions))*2):
        if case in transitions:
            segments = transitions[case]
            stop = segments[-1][1]
            swing = np.linalg.norm(tr[stop:stop+151,i,:2]-tr[stop,i,:2],axis=1)
            switch_rows.append(dict(case=case,pose='home' if i<n else 'capture',stop_mm=float(swing.max()*1000),
                                    segments=switch_metrics(tr[:,i],segments,np.asarray(routes)[:,i],names)))
            continue
        rows.append(dict(pose='home' if i<n else 'capture',case=case,
                         policy='/'.join(sorted({names[r[i]] for r in routes[100:500]})),
                         **measure(tr[:,i],case)))
    Path('held-out.json').write_text(json.dumps(switch_rows,indent=2))
    if export_errors:
        assert all(r['moving'] and r['braking'] for r in export_errors.values())
        Path('gait-export-parity.json').write_text(json.dumps(export_errors,indent=2))
    with Path('replay.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
