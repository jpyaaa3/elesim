"""Isolate one measured mobile-base goal in the production Genesis plant.

The ordinary probe follows a relative goal. Recorded geometry additionally
rechecks the observed grid and uses the wall-clock deadline and both renderers.
Neither mode includes DDS transport, Robot hardware or a grasp. The arm stays Home.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np


def make_executor(case,goal,current,clock,*,path=None,map_revision=0,turn_clear=None):
    """Use the actual Pilot executor; research may load both role sources."""
    from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
    from elesim_pilot.mobile_manipulation.contracts import BaseGoal,Settings
    executor=BaseExecutor(Settings(**case['settings']),clock)
    kind=case.get('kind','grasp')
    report=dict(kind=kind,target_reach_m=case['target_reach_m'])
    if turn_clear is not None:
        report.update(grasp_pivot_pose=case['grasp_pivot_pose'],base_clearance_m=case['base_clearance_m'])
    proposal=BaseGoal(goal,np.array([current,goal]) if path is None else path,np.array(case['home_q']),report)
    executor.start(proposal,current,map_revision,park=kind=='observation',turn_path_free=turn_clear)
    return executor


class RecordedParkingScene:
    """Register measured plant motion against an archived, fixed occupancy grid."""

    def __init__(self,archive):
        from elesim_pilot.mobile_manipulation.local_map import LocalMap
        with np.load(archive,allow_pickle=False) as data:
            self.path=np.array(data['path'])
            self.home=np.array(data['home_q'])
            self.grid=LocalMap(float(data['resolution']),int(data['max_cells']),
                origin_xy=data['origin'],assume_flat_floor=bool(data['assume_flat_floor']))
            self.grid.window=tuple(data['window'])
            self.grid.free=set(map(tuple,data['free']))
            self.grid.blocked=set(map(tuple,data['blocked']))
            self.footprint=np.array(data['footprint'])
            self.clear=self.grid.sweep_checker(self.footprint)
        if not all(self.clear(a,b) for a,b in zip(self.path,self.path[1:])):
            raise ValueError('recorded transport path fails recorded occupancy check')
        self.plant_origin=None

    def verified_pivot(self,case):
        if 'grasp_pivot_pose' not in case:return None
        pivot=np.asarray(case['grasp_pivot_pose'],dtype=float)
        margin=float(case['base_clearance_m'])
        if pivot.shape!=(3,) or not np.isfinite(pivot).all() or not np.isfinite(margin) or margin<=0:
            raise ValueError('invalid recorded grasp pivot or clearance')
        free=self.grid.sweep_checker(self.footprint,margin_m=margin)
        if not (free(self.path[0],pivot) and free(pivot,self.path[-1])):
            raise ValueError('recorded grasp pivot fails planner clearance')
        return free

    def pose(self,plant_pose):
        if self.plant_origin is None:
            self.plant_origin=plant_pose.copy()
        yaw=self.path[0,2]-self.plant_origin[2]
        c,s=np.cos(yaw),np.sin(yaw)
        xy=self.path[0,:2]+np.array([[c,-s],[s,c]])@(plant_pose[:2]-self.plant_origin[:2])
        return np.r_[xy,np.arctan2(np.sin(plant_pose[2]+yaw),np.cos(plant_pose[2]+yaw))]


class ProbeFinished(Exception):
    def __init__(self,success,reason):self.success,self.reason=success,reason


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--config',required=True)
    parser.add_argument('--model-bundle',required=True)
    parser.add_argument('--recorded-geometry',type=Path,
        help='use captured floor, Home footprint and world-frame route with a wall-clock deadline and both cameras')
    parser.add_argument('--controller-source',type=Path,
        help='explicit read-only implementation prototype; never an installed acceptance run')
    parser.add_argument('--pilot-app',type=Path,
        help='read-only Pilot app source for the actual arrival executor in a Sim-only diagnostic')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if any(args.output.with_suffix(suffix).exists() for suffix in
            ('.run.json','.summary.json','.state.jsonl','.profile.jsonl')):
        parser.error('probe output already exists; inspect it before starting another experiment')
    case=json.loads(args.case.read_text())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.with_suffix('.run.json').open('x') as marker:
        json.dump(dict(started_epoch_s=time.time(),
            case_sha256=hashlib.sha256(args.case.read_bytes()).hexdigest(),
            runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),marker)
    module_name='elesim_sim.robot.go2.pympc_controller'
    if args.pilot_app:sys.path.insert(0,str(args.pilot_app.resolve()))
    if args.controller_source:
        spec=importlib.util.spec_from_file_location(module_name,args.controller_source)
        module=importlib.util.module_from_spec(spec);sys.modules[module_name]=module;spec.loader.exec_module(module)
        setattr(importlib.import_module('elesim_sim.robot.go2'),'pympc_controller',module)
    controller=importlib.import_module(module_name)
    controller_sha=hashlib.sha256(Path(inspect.getfile(controller)).read_bytes()).hexdigest()
    from scipy.spatial.transform import Rotation
    from elesim_sim.simulation.genesis.utils import to_numpy_1d
    from workbench.research.debug import profile_sim_walking as walking
    recorded=RecordedParkingScene(args.recorded_geometry) if args.recorded_geometry else None
    turn_clear=recorded.verified_pivot(case) if recorded is not None else None
    if recorded is not None and not np.allclose(recorded.home,case['home_q'],rtol=0,atol=1e-9):
        raise ValueError('case Home differs from the recorded collision footprint')
    original=walking.advance_controlled_step;started=None;goal=None;executor=None
    maximum=np.zeros(2);latest={};result=None
    args.output.parent.mkdir(parents=True,exist_ok=True)
    states=args.output.with_suffix('.state.jsonl').open('w')
    def step(scene,command,arm_q,**kwargs):
        nonlocal started,goal,executor,latest
        arm_q=replace(arm_q,**dict(zip(['linear_m','roll_rad','theta1_rad','theta2_rad'],case['home_q'])))
        if np.linalg.norm(command)>0:
            base=scene.go2._entity.get_link('base');pos=to_numpy_1d(base.get_pos())[:3]
            quat=to_numpy_1d(base.get_quat())[:4];rotation=Rotation.from_quat(quat[[1,2,3,0]])
            rpy=rotation.as_euler('xyz')
            velocity=to_numpy_1d(base.get_vel())[:3];angular=to_numpy_1d(base.get_ang())[:3]
            pose=np.r_[pos[:2],rpy[2]];now=scene.go2._controller._sim_time
            if recorded is not None:pose=recorded.pose(pose)
            if started is None:
                started=now
                if recorded is not None:
                    goal=recorded.path[-1]
                    executor=make_executor(case,goal,pose,time.monotonic,path=recorded.path,
                                           map_revision=recorded.grid.revision,turn_clear=turn_clear)
                else:
                    turn=rpy[2]-case['planned_start_yaw'];c,s=np.cos(turn),np.sin(turn)
                    delta=np.asarray(case['goal_offset']);xy=np.array([[c,-s],[s,c]])@delta[:2]
                    goal=pose+np.r_[xy,delta[2]]
                    executor=make_executor(case,goal,pose,lambda:scene.go2._controller._sim_time)
            maximum[:]=np.maximum(maximum,abs(rpy[:2]))
            if scene.go2.fault_reason:raise ProbeFinished(False,scene.go2.fault_reason)
            locomotion=scene.go2._controller
            stage=getattr(locomotion,'locomotion_stage','unknown')
            posture_ready=(stage=='stand'
                and np.max(abs(rpy[:2]))<=executor.s.standing_tilt_tolerance_rad)
            try:
                def clear(a,b):
                    if recorded is None:return True
                    if turn_clear is not None and executor.stage=='turn_before_translation':
                        return turn_clear(a,b)
                    return recorded.clear(a,b)
                desired,done=executor.step(pose,np.linalg.norm(velocity),np.linalg.norm(angular),
                    clear,posture_ready=posture_ready,body_velocity=rotation.inv().apply(velocity),measurement_time=now)
            except RuntimeError as exc:raise ProbeFinished(False,str(exc)) from exc
            delta=goal-pose;delta[2]=(delta[2]+np.pi)%(2*np.pi)-np.pi
            latest=dict(elapsed_s=now-started,pose=pose.tolist(),goal=goal.tolist(),
                rpy=rpy.tolist(),command=desired.tolist(),linear_speed=float(np.linalg.norm(velocity)),
                angular_speed=float(np.linalg.norm(angular)),
                executor_stage=executor.stage,locomotion_stage=stage,
                position_m=pos.tolist(), measured_body_velocity_mps=rotation.inv().apply(velocity).tolist(),
                combined_arrival_error_m=float(np.linalg.norm(delta[:2])+case['target_reach_m']*abs(delta[2])))
            if recorded is not None:
                latest.update(elapsed_wall_s=time.monotonic()-executor.started,
                              deadline_wall_s=executor.deadline-executor.started,
                              grasp_turn_admitted=executor.grasp_turn_admitted)
            gait=locomotion._contact_gait
            latest.update(confirmed_feet=gait.confirmed.tolist(),swinging_feet=gait._swinging.tolist(),
                support_recovery=bool(gait.posture_hold),gait_time_s=gait.time)
            states.write(json.dumps(latest)+'\n');states.flush()
            if done:raise ProbeFinished(True,'arrived_leveled_and_settled')
            command=desired
        return original(scene,command,arm_q,**kwargs)
    walking.advance_controlled_step=step;previous=sys.argv
    sys.argv=['profile_sim_walking',args.config,args.model_bundle,'--command','.08','0','0',
        '--duration','90','--settle','2','--stop','0','--repeat','1',
        '--output',str(args.output.with_suffix('.profile.jsonl'))]
    if recorded is not None:sys.argv.append('--cameras')
    try:
        walking.main()
        result=dict(success=False,reason='simulation_horizon_ended')
    except ProbeFinished as done:result=dict(success=done.success,reason=done.reason)
    finally:
        walking.advance_controlled_step=original;sys.argv=previous;states.close()
        if result is not None:
            result.update(diagnostic_only=True,no_dds_or_map_or_grasp_acceptance=True,
                controller_source_sha256=controller_sha,implementation_override=bool(args.controller_source),
                maximum_abs_roll_pitch_rad=maximum.tolist(),last=latest,case=case)
            if recorded is not None:
                result['captured_geometry_sha256']=hashlib.sha256(args.recorded_geometry.read_bytes()).hexdigest()
            if executor is not None:
                result['executor_source_sha256']=hashlib.sha256(Path(inspect.getfile(type(executor))).read_bytes()).hexdigest()
            temporary=args.output.with_suffix('.summary.partial.json')
            temporary.write_text(json.dumps(result,indent=2)+'\n')
            temporary.replace(args.output.with_suffix('.summary.json'))
            print(json.dumps(result),flush=True)
    return 0 if result and result['success'] else 1


if __name__=='__main__':
    raise SystemExit(main())
