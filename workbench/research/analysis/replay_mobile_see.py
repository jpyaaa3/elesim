"""Reconstruct first-view mobile SEE search from a D100 UI recording and scan archives."""
import argparse
from functools import partial
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.mobile_manipulation.base_planner import body_frame
from elesim_pilot.mobile_manipulation.contracts import Settings
from elesim_pilot.mobile_manipulation.local_map import LocalMap, integrate_observed_depth, transport_footprint
from elesim_pilot.mobile_manipulation.see_planner import MobileSeePlanner
from elesim_pilot.reconstruction.scan_collision import ScanCollision
from elesim_pilot.robot.arm.approach import JointApproach
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from elesim_pilot.vision.multiview import ScanMap, transform
from elesim_pilot.vision.partial_cloud import ArmCameraModel, SensorObservation
from elesim_pilot.vision.see import LIBRARY, SeeBackend, SeeOptions


def measured_body(s):
    return body_frame(s['pose'], s['base']['pos'][2], s['base']['rpy'][:2])


def mount_matrix(arm_in_body, pos, rpy):
    return body_frame(np.r_[pos[:2],rpy[2]],pos[2],rpy[:2]) @ arm_in_body


def frame(path):
    with tarfile.open(path) as archive:
        name = path.stem
        def read(member):
            return archive.extractfile(name+'/'+member).read()
        with tempfile.NamedTemporaryFile(suffix='.npz') as f:
            f.write(read('frames/000.npz'))
            f.flush()
            sensor = SensorObservation.load(f.name)
        with np.load(io.BytesIO(read('silhouettes/000.npz'))) as raw:
            points, camera, mount = [raw[k].copy() for k in
                ('observed_camera','estimated_world_from_camera','base_world_transform')]
    return sensor, points, camera, mount


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('live',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--job',type=int,required=True,help='Zero-based job index in scan-job-ids.txt')
    parser.add_argument('--data',type=Path,default=Path('payload/data'))
    parser.add_argument('--library',type=Path,default=LIBRARY)
    parser.add_argument('--recorded-ik-budget',action='store_true',
                        help='Limit first-pass calls to the counts recorded on the original host')
    parser.add_argument('--grasp-preview',action='store_true',
                        help='Load the deployed D100 model to estimate travel after scanning')
    parser.add_argument('--recorded-all-ik-budgets',action='store_true',
                        help='Match first and continuation IK call limits from the saved run')
    parser.add_argument('--parked',nargs='?',choices=['first','after-trim','interrupted-trim'],const='first',
                        help='Replay recovery at the recorded first park or final completed planted trim')
    args=parser.parse_args()
    jobs=(args.live/'scan-job-ids.txt').read_text().splitlines()
    if not 0<=args.job<len(jobs):
        parser.error('invalid scan job index')
    report=json.loads((args.live/'report.json').read_text())
    home=np.array(json.loads((args.data/'policies/hug-d100/manifest.json').read_text())['home'])
    arm_in_body=np.eye(4)
    arm_in_body[:3,3]=[.315,0,.087]  # D100 measured-head calibration in this fixture
    mount_from_body=partial(mount_matrix,arm_in_body)
    service=SimpleNamespace(_go2_arm_mount=SimpleNamespace(arm_base_world_transform=mount_from_body))
    arm=ArmSelfCollision(args.data/'models/planning/zed-mini',joint_uncertainty=[.001,.015,.015,.015])
    for i,job in enumerate(jobs[:args.job+1]):
        sensor, points, camera, mount=frame(args.live/'scans'/(job+'.tgz'))
        body=mount@np.linalg.inv(arm_in_body)
        pos=body[:3,3]
        rpy=Rotation.from_matrix(body[:3,:3]).as_euler('xyz')
        snapshot=dict(joint=dict(q=np.asarray(sensor.encoder_q)),pose=np.r_[pos[:2],rpy[2]],
                      base=dict(pos=pos,rpy=rpy))
        if i==0:
            coll=ScanCollision(arm,mount,reserve_tracking=True)
            grid=LocalMap(.01,origin_xy=pos[:2]-.005,assume_flat_floor=True)
            footprint=transport_footprint((coll._centers(home)-pos)@body[:3,:3],coll._radii,spacing=.005)
        integrate_observed_depth(grid,coll,SimpleNamespace(sensor=sensor),camera,mount,snapshot['base'],pos[:2])
        target=transform(points,camera)
        coll.add_observed(target)
        grid.observe(target)
    coll.base=mount
    model=ArmCameraModel(args.data/'models/arm/default.json',args.data/'calibration/cameras/zed_mini.hand_eye.json',
                         base_world_transform=mount)
    ports=SimpleNamespace(grid=grid,collision=coll,arm=arm,arm_in_body=arm_in_body,service=service,
                         footprint=footprint,s=Settings(),feedback=SimpleNamespace(snapshot=lambda _:snapshot),
                         model=SimpleNamespace(meta={'home':home}),route=lambda:('archive','boot','lease'),
                         _measured_body=measured_body)
    if args.grasp_preview:
        from elesim_pilot.mobile_manipulation.base_planner import BasePlanner
        from elesim_pilot.reconstruction.hug import HugModel
        node=arm_in_body@arm.link_poses(np.zeros(4))['node0']
        ports.planner=BasePlanner(HugModel(args.data/'policies/hug-d100'),grid,footprint,node,pos[2],ports.s)
    backend=SeeBackend(library=args.library,options=SeeOptions(density_per_m3=5_000_000))
    planner=MobileSeePlanner(model,ports,SimpleNamespace(attempted=[camera],rates=JointApproach.rates),
                             backend=backend,roi_height_m=.18)
    if args.recorded_ik_budget or args.recorded_all_ik_budgets:
        with tarfile.open(args.live/'scans'/(job+'.tgz')) as archive:
            record=json.load(archive.extractfile(job+'/scan.json'))['views'][0]['view_search']
        first=record.get('initial_search',record)
        def cap_once(method, key, budget_index):
            passes=iter([first,record] if args.recorded_all_ik_budgets and first is not record else [first])
            def capped(*a,**kw):
                budget=a[budget_index]
                entry=next(passes,None)
                if entry is not None:budget.limit=min(budget.limit,entry[key])
                return method(*a,**kw)
            setattr(planner,method.__name__,capped)
        cap_once(planner._parked_candidates,'parked_ik_calls',3)
        cap_once(planner._reach_candidates,'coupled_ik_calls',4)
    mapper=ScanMap()
    fused=mapper.add(points,camera,identity=(sensor.source_id,sensor.source_boot_id,sensor.calibration_id),seq=sensor.seq)
    if not fused['accepted']:
        raise RuntimeError(fused)
    accepted=mapper.reference_pose@fused['camera_in_reference']
    planner.set_observations([(points,accepted)],sensor.intrinsics)
    started=time.monotonic()
    observed=transform(mapper.points(),mapper.reference_pose)
    if args.parked:
        from elesim_pilot.mobile_manipulation.see_optics import _align_camera, _optical_residual, _planted_camera_trim
        with tarfile.open(args.live/'scans'/(job+'.tgz')) as archive:
            view=json.load(archive.extractfile(job+'/scan.json'))['views'][0]
        trace=view.get('missed_optical_trace') or view['optical_trace']
        stage={'first':'parked','after-trim':'optical_trim','interrupted-trim':'planted_trim_stopped'}[args.parked]
        entry=next((entry for entry in reversed(trace) if entry['stage']==stage),None)
        rows=[r for r in map(json.loads,(args.live/'telemetry.jsonl').open())
              if (r.get('host') or {}).get('go2_base_rpy') and (r.get('mobile') or {}).get('active_view')]
        def body_pose(row):
            h=row['host']
            return np.r_[h['go2_base_pos'][:2],h['go2_base_rpy'][2]]
        if entry is None:
            if args.parked!='interrupted-trim':raise ValueError('requested parked stage absent')
            # Older records omit the planted abort snapshot. Use the last
            # body measurement under the interrupted command, not its origin.
            nearest=next(r for r in reversed(rows) if r['mobile']['active_view'].get('base_stage')=='trim')
            goal=body_pose(nearest)
        else:
            goal=np.asarray(entry['base_pose'])
            nearest=min(rows,key=lambda r:np.linalg.norm(body_pose(r)-goal))
        host=nearest['host']
        names = ('linear_m','roll_rad','theta1_rad','theta2_rad')
        snapshot.update(joint=dict(q=np.array([host['q'][name] for name in names])),pose=goal.copy(),
                        base=dict(pos=np.r_[goal[:2],host['go2_base_pos'][2]],
                                  rpy=np.r_[host['go2_base_rpy'][:2],goal[2]]))
        if entry is not None and 'measured_q' in entry:
            snapshot.update(joint=dict(q=np.asarray(entry['measured_q'])),pose=goal.copy(),
                base=dict(pos=np.asarray(entry['body_pos']),rpy=np.asarray(entry['body_rpy'])))
        proposal=view['view_search']['selected_proposal']
        rejection='nominal_parking_space' if args.parked=='first' else 'planted_workspace_used'
        choice=planner.recover_view(dict(see_proposal=proposal,parked_rejection=rejection),
                                    observed,[accepted],cancelled=lambda:False)
        planner.last_search['parked_feedback'] = dict(stage=stage,optical_trace_pose=goal.tolist(),
            nearest_ui_pose=body_pose(nearest).tolist(),nearest_ui_wall=nearest['wall'])
        if choice is not None:
            selected = choice['motion']
            dest = selected.base.pose
            if len(selected.base.path)>1:
                from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
                clear = grid.sweep_checker(selected.footprint,margin_m=selected.certificate['swept_margin_m'])
                pivot = np.r_[goal[:2],dest[2]]
                executor=BaseExecutor(ports.s,time.monotonic)
                executor.start(selected.base,goal,grid.revision,park=True,
                               camera_alignment=choice['walk_then_arm'] and not choice.get('planted_only'),
                               turn_path_free=clear)
                outgoing = dict(path=selected.base.path.tolist(),pivot_ok=clear(goal,pivot),
                                following_translation_ok=clear(pivot,dest),
                                swept_margin_m=selected.certificate['swept_margin_m'],
                                executor_first_stage=executor.stage)
            else:
                outgoing = dict(path=[goal.tolist()])
            parked = dict(snapshot,pose=dest,base=dict(pos=np.r_[dest[:2],snapshot['base']['pos'][2]],
                               rpy=np.r_[snapshot['base']['rpy'][:2],dest[2]]))
            planner.update_base(parked)
            try:
                return_ok = coll.certify_segment(choice['q'],planner.return_q)['accepted']
            finally:
                planner.update_base(snapshot)
            planner.last_search['alternate_certificate'] = dict(outgoing=outgoing,return_direct_ok=return_ok,
                compared_to_original_mm=float(1000*np.linalg.norm(
                    np.array(choice['see_proposal']['camera_xyz'])-proposal['camera_xyz'])))
            if choice.get('planted_only'):
                command=dest-goal
                direction=command/max(np.linalg.norm(command[:2]),1e-12)
                settle=[]
                for undershoot_mm in (0.,2.,5.,9.):
                    attained=dest-.001*undershoot_mm*direction
                    residual=_optical_residual(choice['see_proposal'],
                        lambda q:planner.camera_at(attained,q,snapshot),lambda:False)
                    refitted=_align_camera(planner,residual,choice['q'],planner.operating_bounds)
                    err=np.linalg.norm(residual(refitted).reshape(2,3),axis=1)
                    settle.append(dict(undershoot_mm=undershoot_mm,position_mm=float(10*err[0]),
                        aim_deg=float(np.degrees(2*np.arcsin(err[1]*np.sin(np.deg2rad(2)))))))
                planner.last_search['planted_along_path_refit'] = settle
        nominal=np.array(view['next_base_pose'])
        fitted=_align_camera(planner,_optical_residual(proposal,
            lambda q:planner.camera_at(nominal,q,snapshot),lambda:False),snapshot['joint']['q'],planner.operating_bounds)
        dest, joints, residual=_planted_camera_trim(planner,proposal,snapshot,fitted,planner.operating_bounds,lambda:False)
        stages=planner._walk_then_arm(dest,joints,snapshot,lambda:False)
        error=np.linalg.norm(residual.reshape(2,3),axis=1)
        planner.last_search['planted_trim']=dict(translation_mm=float(1000*np.linalg.norm(dest[:2]-snapshot['pose'][:2])),
            yaw_deg=float(np.degrees(dest[2]-snapshot['pose'][2])),position_error_mm=10*error[0],
            aim_error_deg=float(np.degrees(2*np.arcsin(error[1]*np.sin(np.deg2rad(2))))),
            path_ok=stages is not None,rejection=planner.last_motion_rejection)
    else:
        choice=planner.choose(observed,sensor.encoder_q,[accepted],[])
    result=dict(job=job,seconds=time.monotonic()-started,accepted=choice is not None,search=planner.last_search)
    serialized = json.dumps(result,indent=2,allow_nan=False)
    with args.output.open('x') as output:
        output.write(serialized)
    print(job, result['accepted'],result['seconds'])


if __name__=='__main__':
    main()
