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
    parser.add_argument('--predict',action='store_true')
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

    from elesim_pilot.mobile_manipulation.see_optics import _align_camera,_optical_residual,_camera_errors
    from copy import deepcopy
    truth=deepcopy(snapshot)
    if args.predict:
        snapshot['base']['pos']=snapshot['base']['pos'].copy()
        snapshot['base']['pos'][2]=.318502 # prior independent parked-physics trial
        snapshot['base']['rpy']=snapshot['base']['rpy'].copy()
        snapshot['base']['rpy'][:2]=0.
    import inspect,textwrap
    method=MobileSeePlanner._reach_candidates
    code=textwrap.dedent(inspect.getsource(method)).replace('step_limit = .50','step_limit = .26')
    cloned={};exec(code,method.__globals__,cloned)
    planner._reach_candidates=cloned['_reach_candidates'].__get__(planner)
    original_motion=planner.motion
    checked={}
    def guard_motion(base_pose,q,snap,**kw):
        plan=original_motion(base_pose,q,snap,**kw)
        if plan is None or len(plan.base.path)<=1:
            return plan
        real=deepcopy(snap)
        real['base']['pos']=np.r_[snap['pose'][:2],truth['base']['pos'][2]]
        real['base']['rpy']=np.r_[truth['base']['rpy'][:2],snap['pose'][2]]
        try:
            planner.update_base(real)
            walk=original_motion(base_pose,q,real,**kw)
            if walk is None or not planner.nominal_parking_space(walk,real):
                checked['refused']=checked.get('refused',0)+1
                return None
            checked['passed']=checked.get('passed',0)+1
        finally:
            planner.update_base(snap)
        return plan
    planner.motion=guard_motion
    choice=planner.choose(observed,sensor.encoder_q,[accepted],[])
    planner.motion=original_motion
    result=dict(selected=bool(choice),search=planner.last_search,parking_checks=checked)
    if choice:
        proposal=choice['see_proposal'];dest=choice['base_pose'];result['base']=dest.tolist()
        planner.update_base(truth)
        tq=choice.get('transport_q')
        walk_start=deepcopy(truth)
        prep=None if tq is None else planner.motion(truth['pose'],tq,truth,cancelled=lambda:False)
        if tq is not None: walk_start['joint']['q']=tq.copy()
        walk=planner.motion(dest,walk_start['joint']['q'],walk_start,cancelled=lambda:False)
        result['prepare']=tq is None or prep is not None
        result['real_start_walk']=walk is not None
        result['parking_space']=walk is not None and planner.nominal_parking_space(walk,truth)
        result['parked']=[]
        for source in ('scan-arm-paced-oJuCXzA4','scan-optical-bias-n0pvi8B8'):
            v=json.loads((args.live.parent/source/'scan.json').read_text())['views'][0]
            r=v['missed_optical_trace'][0]
            error=np.array(r['base_pose'])-v['missed_base_pose']
            for label,delta in [('accurate',np.zeros(3)),('recorded error',error)]:
                at=deepcopy(truth);at['pose']=dest+delta
                at['base']=dict(pos=np.r_[at['pose'][:2],r['body_pos'][2]],rpy=np.r_[r['body_rpy'][:2],at['pose'][2]])
                at['joint']['q']=np.asarray(tq if tq is not None else truth['joint']['q']).copy()
                planner.update_base(at)
                residual=_optical_residual(proposal,model.camera_pose,lambda:False)
                q=_align_camera(planner,residual,choice['q'],planner.operating_bounds);e=_camera_errors(residual(q))
                leg=planner.motion(at['pose'],q,at,cancelled=lambda:False)
                result['parked'].append(dict(source=source,pose=label,mm=e[0]*10,deg=np.degrees(2*np.arcsin(e[1]*np.sin(np.deg2rad(2)))),motion=leg is not None,reason='' if leg else planner.last_motion_rejection))
    args.output.write_text(json.dumps(result,indent=2,default=lambda v:v.tolist()))
if __name__=='__main__': main()
