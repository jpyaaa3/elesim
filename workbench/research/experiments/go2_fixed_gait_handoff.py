"""Exercise a frozen 80 mm/s PPO export between live MPC control and captured Pilot parking commands."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab
from go2_cts_actor import CTSHistory
from go2_pilot_parking_replay import schedule


def episode(resources,pose,export,parking,lines,brake_ticks=0,moving_ticks=300,capture_forward_only=False):
    scene,robot,legs,names,arms,mpc,_=resources
    contract=json.loads((export/'contract.json').read_text())
    speed=contract['speed_m_s']
    assert contract['axis']=='x' and abs(speed)==.08
    policy=torch.jit.load(str(export/'actor.pt')).eval()
    history=CTSHistory(1)
    ab.reset_case(*resources,ab.POSES[pose])
    parking_start=204+moving_ticks
    commands=np.vstack((np.zeros((100,3)),np.tile([.04,0.,0.],(100,1)),
                        np.tile([speed,0.,0.],(moving_ticks+4,1)),parking,np.zeros((150,3))))
    tick_source=np.r_[np.full(parking_start,-1),lines,np.full(150,-1)]
    roll_id=arms[names.index('j_housing_wedge')]
    trace,owners,applied,stages,events=[],[],[],[],[]
    def state():
        return np.r_[ab.array(robot.get_pos()),ab.array(robot.get_quat()),
                     ab.array(robot.get_vel()),ab.array(robot.get_ang()),
                     ab.array(robot.get_dofs_position(dofs_idx_local=legs)),
                     ab.array(robot.get_dofs_velocity(dofs_idx_local=legs))]
    landing=False
    previous_owner=None
    with patch.object(mpc,'reset_locomotion',side_effect=AssertionError('unexpected locomotion reset')), \
         patch.object(mpc._controller,'reset',side_effect=AssertionError('unexpected MPC reset')), \
         patch.object(scene,'reset',side_effect=AssertionError('unexpected physical reset')):
        for tick,command in enumerate(commands):
            before=state()
            trace.append(before)
            c=command.copy()
            owner='mpc'
            if tick==parking_start+brake_ticks:
                mpc._controller.resume_from_external_gait()
                landing=True
            if landing and mpc.locomotion_stage=='stand':
                landing=False
            if landing:
                c[:]=0.
            if 200<=tick<parking_start+brake_ticks:
                pos=before[:2]
                quat=before[3:7]
                inv=Rotation.from_quat(quat[[1,2,3,0]]).inv()
                q,dq=before[13:25],before[25:]
                if tick in (200,204):
                    origin=pos.copy()
                    yaw=np.arctan2(
                        2*(quat[0]*quat[3]+quat[1]*quat[2]),1-2*(quat[2]**2+quat[3]**2))
                    axis=np.array([np.cos(yaw),np.sin(yaw)])
                    cross=np.array([-axis[1],axis[0]])
                    roll=float(ab.array(robot.get_dofs_position(dofs_idx_local=[roll_id]))[0])
                    gain=contract['params_home_capture'][int(roll<contract['arm_roll_split_rad'])][0]
                    if tick==204 and capture_forward_only and (speed<0 or roll>=contract['arm_roll_split_rad']):
                        brake_ticks=0
                elapsed=max(tick-204,0)*.02
                task=torch.tensor([[1.,0.,0.,0.,0.,float(speed*elapsed-(pos-origin)@axis)]])
                if tick>=parking_start:
                    if tick==parking_start:
                        brake_origin=pos.copy()
                    c[:]=0.
                    elapsed=-1.
                    task[0,5]=0.
                internal=c.copy()
                cross_anchor=brake_origin if tick>=parking_start else origin
                internal[1]=np.clip(-gain*((pos-cross_anchor)@cross)-.3*inv.apply(before[7:10])[1],-.2,.2)
                sensors=np.r_[inv.apply(before[10:13])*.25,inv.apply([0.,0.,-1.]),internal*[2,2,.25],
                              (q-ab.REF)[ab.LEG_ORDER],dq[ab.LEG_ORDER]*.05]
                if tick<=204:
                    history.applied(torch.as_tensor(((q-ab.REF)[ab.LEG_ORDER]/.25)[None],dtype=torch.float32))
                frames=history.append(torch.as_tensor(sensors[None],dtype=torch.float32))
                if tick>=204:
                    owner='ppo'
                    action=policy(frames,task,torch.tensor([[roll]]),torch.tensor([[elapsed]],dtype=torch.float64))
                    assert torch.isfinite(action).all()
                    history.applied(action)
                    goal=ab.REF+.25*action.numpy().ravel()[ab.JOINT_ORDER]
            if owner=='mpc':
                mpc.set_planar_velocity(*c)
            for substep in range(2):
                if owner=='mpc':
                    mpc.step()
                else:
                    q=ab.array(robot.get_dofs_position(dofs_idx_local=legs))
                    dq=ab.array(robot.get_dofs_velocity(dofs_idx_local=legs))
                    torque=20*(goal-q)-.5*dq
                    robot.control_dofs_force(np.clip(torque,np.clip(23.5*(-1-dq/30),-23.5,0),
                                                     np.clip(23.5*(1-dq/30),0,23.5)),dofs_idx_local=legs)
                if substep==0 and owner!=previous_owner:
                    events.append(dict(tick=tick,owner=owner,physical_jump=float(np.max(abs(state()-before)))))
                scene.step()
                mpc.capture_physics_contacts()
            previous_owner=owner
            owners.append(owner)
            applied.append(c)
            stages.append(mpc.locomotion_stage)
            if mpc.fault_reason or before[2]<.15 or 1.-2.*np.sum(before[4:6]**2)<=.5:
                break
    t=np.stack(trace)
    owners=np.array(owners)
    actual=np.stack(applied)
    label=f'{pose}-{speed:+.2f}'
    np.savez_compressed(label+'.npz',state=t,owners=owners,requested=commands[:len(t)],applied=actual,
                        stages=stages,source_line=tick_source[:len(t)])
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(t[:,4]**2+t[:,5]**2),-1,1)))
    result=dict(events=events,moving_ticks=moving_ticks,pre_handoff_brake_ticks=brake_ticks,
                fault=mpc.fault_reason,fall=bool(tilt.max()>=60 or t[:,2].min()<.15),
                ticks=len(t),expected=len(commands),ppo_ticks=int((owners=='ppo').sum()),final_stage=stages[-1],
                pilot_ticks=int((tick_source[:len(t)]>=0).sum()),
                held_commands=int(np.any(actual!=commands[:len(t)],axis=1).sum()),
                final_speed=float(np.linalg.norm(t[-25:,7:9],axis=1).mean()))
    if len(t)>parking_start:
        result['ppo_along_mm']=float(np.sign(speed)*(t[parking_start,:2]-t[204,:2])@axis*1000)
    result['passed']=bool(not result['fault'] and not result['fall'] and len(t)==len(commands)
                          and result['pilot_ticks']==len(parking) and result['ppo_ticks']==moving_ticks+brake_ticks
                          and [e['owner'] for e in events]==['mpc','ppo','mpc']
                          and all(e['physical_jump']==0 for e in events)
                          and result['ppo_along_mm']>0 and result['final_stage']=='stand'
                          and result['final_speed']<.01)
    Path(label+'.json').write_text(json.dumps(result,indent=2))
    print(label,result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('forward','back','samples'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--brake-ticks', type=int, choices=range(0,51), default=0)
    parser.add_argument('--moving-ticks',type=int,default=300)
    parser.add_argument('--capture-forward-only',action='store_true',
                        help='Use the PPO brake only for positive velocity and measured capture arm roll at onset')
    args=parser.parse_args()
    if args.moving_ticks<=0:
        parser.error('Moving ticks must be positive')
    parking,lines=schedule(args.samples)
    resources=ab.build_scene(83)
    for pose in ab.POSES:
        for export in (args.forward,args.back):
            episode(resources,pose,export,parking,lines,args.brake_ticks,args.moving_ticks,args.capture_forward_only)
