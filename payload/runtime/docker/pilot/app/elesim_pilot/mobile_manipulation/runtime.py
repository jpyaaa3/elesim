"""Sim ports for the mobile workflow. Inference never sends actuator commands."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import dataclass
import json
import time
import uuid
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from elesim_protocol.payloads import LINEAR_VELOCITY_CAPABILITY

from elesim_pilot.reconstruction.hug import HugModel, policy_diameter
from elesim_pilot.reconstruction.models import load_model
from elesim_pilot.reconstruction.contracts import Measurement,Task
from elesim_pilot.reconstruction.scan_collision import ScanCollision
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from elesim_pilot.robot.arm.approach import JointApproach
from elesim_pilot.robot.arm.return_path import home_waypoints, retracted_return_paths
from elesim_pilot.robot.arm.iklib.kinematics import (
    _forward_link_tf,base_world_transform_from_context,with_base_world_transform,
)
from elesim_pilot.vision.partial_cloud import ArmCameraModel,SensorObservation,reconstruct_view
from elesim_pilot.vision.multiview import ViewPlanner
from elesim_pilot.vision.perception.sim_rendered_camera import SimCameraTimeout,SimRenderedCamera
from .contracts import Settings,TargetEstimate,planar,angle
from .feedback import Feedback, StaleFeedback
from elesim_pilot.arm_trajectory import StaleArmMeasurement
from .target_track import TargetTrack
from .local_map import LocalMap,transport_footprint,integrate_observed_depth
from .base_planner import BasePlanner,FloorObservationRequired,body_frame,solver_xy
from .base_executor import BaseExecutor, RestartClearanceMiss


class ArmPathBlocked(RuntimeError):
    """The current collision model rejected a complete arm segment."""


@dataclass(frozen=True)
class PreparedHug:
    row: dict
    target: TargetEstimate
    body: np.ndarray


class _SceneObservation:
    """Acquire camera observations and update the scene map and target estimate."""

    def _fused(self, op, points, observation):
        """Final observed scene, before completion. No motion or admission here."""
        if self.stopped or op is not self.operation or tuple(observation['source']) != self.scan_source:
            raise InterruptedError('mobile fusion context changed')
        frozen = np.array(points, float, copy=True)
        frozen.flags.writeable = False
        op['fused'] = (observation, frozen)
        if op['mapped_scan_views'] < 2 or observation['seq'] not in op['capture_bases']:
            return
        try:
            snap = self.feedback.snapshot(self.scan_source[:2], self.s.feedback_timeout_s, latest=True)
            joint = snap['joint']
            stamp = joint['received'] - max(0., joint['stamp'] - observation['timestamp_s'])
            track = copy(self.track)
            estimate = track.update(frozen, stamp=stamp, source=self.scan_source)
        except (ValueError, StaleFeedback):
            return
        if not self._scan_quality(estimate) or self.clock()-stamp > self.s.target_age_s:
            return
        planner = copy(self.planner)
        planner.grid = deepcopy(self.grid)
        planner.body_z = snap['base']['pos'][2]
        planner.roll_pitch = snap['base']['rpy'][:2].copy()
        planner.rows = dict(planner.rows)
        started = self.clock()
        def plan():
            goal = planner.grasp(estimate, snap['pose'], cancelled=lambda: self.stopped or self.operation is not op)
            return goal, self.clock()-started
        op['early'] = (track, planner, self._measured_body(snap), self.pool.submit(plan))

    def _mapping_required(self,exc):
        if self.grid.assume_flat_floor:
            raise RuntimeError('active floor observation is disabled in the flat-floor workflow') from exc
        self.mapping_goal_xy=exc.pose[:2].copy();self.mapping_goal_pose=exc.pose.copy()
        self.mapping_margin_m=self.planner.clearance_m
        self._summary.update(planning_reason=str(exc),mapping_goal_xy=self.mapping_goal_xy.tolist(),
            mapping_clearance_m=self.mapping_margin_m,
            map_goal=self.grid.footprint_status(exc.pose,self.footprint,margin_m=self.mapping_margin_m))
        return dict(needs_mapping=True)
    def _capture(self, *, after=None):
        self._initialize()
        if self.camera is None:
            descriptor=next(d for d in self.connection.endpoints if d['endpoint_id']==self.route()[0])
            stream=descriptor.get('streams',{}).get('rgbd',{})
            if stream.get('format')!='encoded-rgbd-v1':raise RuntimeError('encoded RGB-D required')
            self.camera=SimRenderedCamera(topic=stream['endpoint'],timeout_ms=100,
                endpoint_id=self.connection.pilot_id+'-mobile',dds_settings=self.connection.dds_settings,
                expected_source_id=self.route()[0],expected_boot_id=self.route()[1],wire_format=stream['format'])
            self.camera.start()
        deadline=self.clock()+5.;rejections={}
        def rejected(reason):
            rejections[reason]=rejections.get(reason,0)+1
            self._summary['capture_rejections']=dict(rejections)
        while self.clock()<deadline and not self.stopped:
            try:frame=self.camera.capture(retries=1,retry_sleep_s=0.)
            except SimCameraTimeout:
                rejected('no_frame');continue
            if frame.arm_q is None or frame.seq<=self.last_frame_seq:
                rejected('missing_encoder_or_replayed_frame');continue
            if after is not None and frame.ts <= after:
                rejected('before_settled_stop');continue
            try:b=self.feedback.associate(frame,self.route()[:2])
            except RuntimeError as exc:
                rejected(str(exc));continue
            current=self.feedback.snapshot(self.route()[:2])
            age=current['joint']['stamp']-frame.ts
            if not -.05<=age<=.5:
                rejected('capture/joint timestamp gap');continue
            if self.scan_source is not None and (frame.source_id,frame.source_boot_id,frame.calibration_id)!=self.scan_source:
                raise RuntimeError('camera source/calibration changed')
            self.scan_source=(frame.source_id,frame.source_boot_id,frame.calibration_id)
            mount=self.service._go2_arm_mount
            base=mount.arm_base_world_transform(b['pos'],b['rpy'])
            model=ArmCameraModel(self.scan.model_dir.parents[1]/'arm/default.json',self.scan.hand_eye,base_world_transform=base)
            pose=model.camera_pose(frame.arm_q)
            sensor=SensorObservation(frame.color_bgr,frame.depth_raw,frame.depth_scale,frame.intrinsics,
                frame.seq,frame.ts,frame.source_id,frame.source_boot_id,frame.calibration_id,tuple(frame.arm_q))
            self.last_frame_seq=frame.seq
            return Measurement(sensor,base_world_transform=base),pose,base
        if after is not None:return None
        raise RuntimeError('no fresh stationary RGB-D capture')
    def _missing_target(self,*,allow_mapping):
        if allow_mapping and hasattr(self,'mapping_goal_pose') and not self.grid.assume_flat_floor:
            status=self.grid.footprint_status(self.mapping_goal_pose,self.footprint,
                margin_m=getattr(self,'mapping_margin_m',0.))
            self._summary['map_goal']=status
            if status['unknown_cells'] and not status['blocked_cells']:
                return dict(visible=False,needs_mapping=True)
        return dict(visible=False)
    def _map_scene(self,measurement,pose,base,body):
        self.mapping_intrinsics=measurement.sensor.intrinsics
        base_xy=body['pos'][:2]
        goal_xy=getattr(self,'mapping_goal_xy',base_xy)
        self._summary['floor_cells_in_capture']=integrate_observed_depth(
            self.grid,self.collision,measurement,pose,base,body,(base_xy+goal_xy)/2)

    def _map_target(self,points):
        # The broad self-body mask must never erase an identified nearby
        # target from the collision map along with the robot's own surfaces.
        self.collision.add_observed(points)
        self.grid.observe(points)

    def _map_scan_observation(self,op,measurement,pose,target_points,*,scene_mapped=False):
        sensor=measurement.sensor
        source=(sensor.source_id,sensor.source_boot_id,sensor.calibration_id)
        if self.stopped or self.operation is not op:
            raise RuntimeError('mobile scan observation cancelled')
        if self.reconstruction_only and self.scan_source is None and source[:2]==op['grant'].route[:2]:
            self.scan_source=source
        if source!=self.scan_source or source[:2]!=op['grant'].route[:2]:
            raise RuntimeError('mobile scan source/calibration changed')
        if sensor.seq<=self.last_frame_seq:
            raise RuntimeError('replayed mobile scan observation')
        self.last_frame_seq=sensor.seq
        self.last_target_q=np.array(sensor.encoder_q,float)
        if scene_mapped:
            body=self._captured_body(measurement.base_world_transform)
        else:
            try:
                body=self.feedback.associate(sensor,source[:2])
            except RuntimeError as exc:
                # Standalone acquisition may still fuse the view, but floor
                # mapping requires its capture-time body evidence.
                op['unmapped_scan_reason']=str(exc)
                return
            self._map_scene(measurement,pose,measurement.base_world_transform,body)
        self._map_target(target_points)
        op['mapped_scan_views']+=1
        op['capture_bases'][sensor.seq]=np.r_[body['pos'][:2],body['rpy'][2]]

    def _observe(self,allow_prediction=False,*,after=None):
        generation=self.generation
        capture = self._capture() if after is None else self._capture(after=after)
        if capture is None:return dict(visible=False,reason='capture_timeout')
        measurement,pose,base=capture
        if self.stopped or generation!=self.generation:raise RuntimeError('observation cancelled')
        config=yaml.safe_load(self.scan.models_path.read_text())
        segmenter=load_model('segmenter',config['models']['segmenter'],self.scan.models_path.parent).implementation
        masks=segmenter.segment(measurement,Task('mobile',self.target_id))
        if self.stopped or generation!=self.generation:raise RuntimeError('observation cancelled')
        body=self._captured_body(base)
        self._map_scene(measurement,pose,base,body)
        mask=next((item.mask for item in masks if item.object_id==self.target_id),None)
        if mask is None:
            if after is not None:return dict(visible=False,reason='target_not_visible')
            missing=self._missing_target(allow_mapping=not allow_prediction)
            if missing.get('needs_mapping'):return missing
            if allow_prediction and self.track.estimate is not None and self.last_observation_base is not None:
                snap=self.feedback.snapshot(self.route()[:2]);previous=self.last_observation_base
                distance=np.linalg.norm(snap['pose'][:2]-previous[:2]);turn=angle(snap['pose'][2]-previous[2])
                err=self.track.error_after_motion(distance,turn,self.s)
                if self.clock()-self.track.estimate.stamp<=self.s.target_age_s:
                    report=self.planner.robust_solution(self.track.estimate,snap['pose'],err+self.s.hug_drift_error_m,self._measured_body(snap))
                    if report is not None:
                        self._summary.update(predicted_target=True,target_error_m=err,reused_target_views=False)
                        self.predicted_error=err;return dict(visible=True,predicted=True)
            if (not allow_prediction and self.track.estimate is not None
                    and self.clock()-self.track.estimate.stamp<=self.s.target_age_s):
                # A deliberate floor look can temporarily hide a previously
                # acquired stationary target. It may guide observation planning
                # but never passes the stricter final grasp handoff above.
                return dict(visible=True,observation_only=True)
            return missing
        cloud=reconstruct_view(measurement.sensor,mask,pose).points_before
        if len(cloud)<60:
            return self._missing_target(allow_mapping=not allow_prediction)
        self._map_target(cloud)
        try:
            latest=self.feedback.snapshot(self.route()[:2])['joint']
            estimate=self.track.update(cloud,stamp=latest['received']-max(0.,latest['stamp']-measurement.sensor.ts),
                source=self.scan_source,reuse_previous=allow_prediction)
        except ValueError as exc:
            if self.track.estimate is not None:
                self._summary['observation_reason']=str(exc)
                return self._missing_target(allow_mapping=not allow_prediction)
            # A partial first view can locate the task's known cylinder before
            # its diameter is measurable. This prior only guides observation;
            # the post-scan fitted diameter/error gates the actual grasp.
            center=np.median(cloud,axis=0)
            toward=center-pose[:3,3];toward[2]=0
            toward/=max(np.linalg.norm(toward),1e-9)
            center+=toward*.05
            estimate=TargetEstimate(self.target_id,center,np.array([0.,0.,1.]),.1,.05,
                self.clock(),1,self.scan_source,cloud)
            self.track.estimate=estimate
            self._summary['diameter_prior_only']=True
        self.last_observation_base=np.r_[body['pos'][:2],body['rpy'][2]]
        self.last_target_q=np.array(measurement.sensor.encoder_q,float)
        self.predicted_error=estimate.error_m
        self._summary.update(target_world_m=estimate.origin.tolist(),diameter_mm=estimate.diameter*1000,
            target_error_m=estimate.error_m,predicted_target=False,observed_points=len(cloud),
            reused_target_views=self.track.reused_views)
        return dict(visible=True)


class _ObservationPlanning:
    """Choose target and floor views under the current map and motion budget."""

    def _observation_goal(self):
        generation=self.generation
        def cooperate():
            # Small NumPy/SciPy FK calls can retain the GIL across the whole
            # batch. Give the DDS thread a turn; never relax feedback age.
            time.sleep(.001)
            if self.stopped or generation!=self.generation:raise RuntimeError('observation planning cancelled')
        # FK cache in arm-base coordinates; transformed per candidate body pose.
        if not hasattr(self,'camera_cache'):
            local_model=ArmCameraModel(self.scan.model_dir.parents[1]/'arm/default.json',self.scan.hand_eye,
                base_world_transform=np.eye(4))
            views=ViewPlanner(local_model,collision_checker=self.collision,candidates=12000,
                operating_bounds=self.arm.bounds,cancelled=lambda:self.stopped or generation!=self.generation)
            self.camera_q,self.camera_cache=views.q,views.poses
        snapshot=self.feedback.snapshot(self.route()[:2]);current=snapshot['pose']
        self.planner.body_z=snapshot['base']['pos'][2]
        self.planner.roll_pitch=snapshot['base']['rpy'][:2].copy()
        diagnostics=dict(current_footprint_free=self.grid.footprint_free(current,self.footprint),
            free_cells=len(self.grid.free),blocked_cells=len(self.grid.blocked),
            sampled_camera_poses=len(self.camera_q),evaluated=[])
        def evaluate(pose,target):
            cooperate()
            body=body_frame(pose,self.planner.body_z,self.planner.roll_pitch);base=body@self.arm_in_body
            center=target.at_height(self.planner.frame(pose)[2,3])
            poses=base[None]@self.camera_cache
            v=center-poses[:,:3,3];camera=np.einsum('nji,nj->ni',poses[:,:3,:3],v)
            uv=abs(camera[:,:2])/np.maximum(camera[:,2:3],1e-9)
            ids=np.flatnonzero((camera[:,2]>.25)&(camera[:,2]<1.)&(uv[:,0]<.4)&(uv[:,1]<.25))
            accepted=[];directions=[]
            tested=dict(pose=pose.tolist(),in_view=len(ids),accepted=0,rejections={})
            diagnostics['evaluated'].append(tested)
            collision=ScanCollision(self.arm,base,reserve_tracking=True);collision.cloud=self.collision.cloud;collision.tree=self.collision.tree
            for i in ids[np.argsort(np.linalg.norm(uv[ids],axis=1))]:
                cooperate()
                direction=v[i]/np.linalg.norm(v[i])
                if directions and max(float(direction@d) for d in directions)>np.cos(np.deg2rad(10)):continue
                q=self.camera_q[i]
                if not collision.configuration_free(q):
                    reason='arrival_tracking_margin'
                    tested['rejections'][reason]=tested['rejections'].get(reason,0)+1
                    continue
                certificate=collision.certify_segment(np.array(self.model.meta['home']),q)
                if not certificate['accepted']:
                    reason=certificate.get('reason','collision')
                    tested['rejections'][reason]=tested['rejections'].get(reason,0)+1
                    continue
                # ROI corners, not a hallucinated full 1.1 m object, must fit.
                offsets=np.array([[x,y,z] for x in [-.06,.06] for y in [-.06,.06] for z in [-self.s.scan_roi_height_m/2,self.s.scan_roi_height_m/2]])
                roi=(center+offsets-poses[i,:3,3])@poses[i,:3,:3]
                if np.any(roi[:,2]<.1) or np.any(abs(roi[:,:2])/roi[:,2:3]>[.65,.45]):continue
                accepted.append(i);directions.append(direction)
                tested['accepted']=len(accepted)
                if len(accepted)>=4:break
            if len(accepted)<3:return None
            return dict(views=len(accepted),camera_q=self.camera_q[accepted[0]].tolist())
        try:result=dict(goal=self.planner.observation(self.track.estimate,current,evaluate))
        except FloorObservationRequired as exc:result=self._mapping_required(exc)
        except ValueError as exc:
            self._summary['planning_reason']=str(exc)
            if self.grid.assume_flat_floor:
                raise
            result=dict(needs_mapping=True)
        self._summary['observation_planning']=diagnostics
        return result
    def _refine_floor_prepare(self,current,probes,model,seeds):
        from elesim_pilot.robot.arm.view_refinement import refine_view,frustum_clearances
        from elesim_pilot.arm_trajectory import (arm_base_pose_delta,require_stable_arm_base,
            arm_base_clearance_reserve)
        general = getattr(self, 'reconstruction_only', False)
        position_limit, angle_limit = arm_base_clearance_reserve(reconstruction_only=general)
        intr=getattr(self,'mapping_intrinsics',None)
        if intr is None or not len(probes):return None
        half=self.grid.resolution*.5
        low,high=np.min(probes[:,:2],axis=0)-half,np.max(probes[:,:2],axis=0)+half
        # A camera frustum is convex. Covering this rectangle also covers
        # every requested floor point without an unbounded constraint array.
        points=np.array([[x,y,0.] for x in (low[0],high[0]) for y in (low[1],high[1])])
        bounds=self.arm.bounds.copy()
        bounds[:,0]+=self.arm.uncertainty;bounds[:,1]-=self.arm.uncertainty
        anchor=np.clip(current,bounds[:,0],bounds[:,1])
        starts=np.asarray([row[1] for row in seeds[:64]],float).reshape(-1,4)
        starts=np.clip(starts,bounds[:,0],bounds[:,1])
        intrinsic=np.array([intr.fx,intr.fy,intr.cx,intr.cy,intr.width,intr.height])
        def admissible(q,pose):
            direction=pose[:3,2]
            if direction[2]>=-.2:return False
            floor=pose[:3,3]-direction*(pose[2,3]/direction[2])
            if not .25<np.linalg.norm(floor[:2]-self.collision.base[:2,3])<1.2:return False
            return not any(np.linalg.norm(pose[:3,3]-p[:3,3])<.03
                and direction@p[:3,2]>np.cos(np.deg2rad(10)) for p in self.mapping_views)
        generation=self.generation
        reference_base=self.collision.base.copy()
        def margins(q):
            return self.collision.configuration_margins(q,
                base_position_error_m=position_limit,
                base_angle_error_rad=angle_limit)
        q,report=refine_view(anchor,points,bounds,model.camera_pose,
            margins,intrinsic,motion_rates=JointApproach.rates,
            seeds=starts,admissible=admissible,
            cancelled=lambda:self.stopped or self.generation!=generation)
        self._summary['floor_search']['view_refinement']=report
        if q is None:return None
        report['target_q']=q.tolist()
        try:result=self._arm_prepare([q])
        except ArmPathBlocked as exc:
            report.update(path_accepted=False,path_reason=str(exc));return None
        # The body can move slightly during optimization. Recheck the same
        # endpoint reserve and original frustum at the freshly measured base.
        live=ArmCameraModel(self.scan.model_dir.parents[1]/'arm/default.json',self.scan.hand_eye,
            base_world_transform=self.collision.base)
        pose=live.camera_pose(q)
        position_delta,angle_delta=arm_base_pose_delta(reference_base,self.collision.base)
        try:require_stable_arm_base(reference_base,self.collision.base,reconstruction_only=general);stable=True
        except RuntimeError:stable=False
        endpoint=bool(self.collision.configuration_free(q));view=bool(admissible(q,pose))
        frustum=float(np.min(frustum_clearances(pose,points,intrinsic,padding_fraction=.05)))
        margin=float(np.min(self.collision.configuration_margins(q)))
        report.update(base_position_delta_m=position_delta,base_rotation_delta_rad=angle_delta,
            base_stable=stable,endpoint_admitted=endpoint,view_admitted=view,
            live_frustum_margin_m=frustum,live_minimum_clearance_m=margin if np.isfinite(margin) else None)
        failed=[name for name,ok in [('base',stable),('endpoint',endpoint),('view',view),('frustum',frustum>=0)] if not ok]
        if failed:
            report.update(path_accepted=False,path_reason='refined live admission failed: '+', '.join(failed))
            return None
        report['path_accepted']=True
        self._summary['floor_search']['path_strategy']='refined_direct'
        self.mapping_views.append(pose.copy());return result
    def _map_search_prepare(self,index):
        from scipy.stats import qmc
        host=self.connection.state_sink.get_state()
        base=base_world_transform_from_context(self.service._ik_context_for_host(host))
        self.collision.base=base.copy()
        model=ArmCameraModel(self.scan.model_dir.parents[1]/'arm/default.json',self.scan.hand_eye,base_world_transform=base)
        cached=hasattr(self,'camera_cache')
        if cached:
            qs=self.camera_q;poses=base[None]@self.camera_cache
        else:
            sample=qmc.Halton(4,scramble=True,seed=17).random(256)
            qs=sample*(self.arm.bounds[:,1]-self.arm.bounds[:,0])+self.arm.bounds[:,0]
            poses=None
        snapshot=self.feedback.snapshot(self.route()[:2]);current=snapshot['joint']['q']
        start=snapshot['pose'][:2];goal=getattr(self,'mapping_goal_xy',start)
        lo=np.minimum(start,goal)-.45;hi=np.maximum(start,goal)+.45
        xy=np.array(np.meshgrid(*[np.arange(a,b,self.grid.resolution) for a,b in zip(lo,hi)])).reshape(2,-1).T
        unknown=np.array([p for p in xy if self.grid.cell(p) not in self.grid.free
            and self.grid.cell(p) not in self.grid.blocked]).reshape(-1,2)
        focus=False
        if hasattr(self,'mapping_goal_pose'):
            cells=self.grid._footprint_cells(self.mapping_goal_pose,getattr(self,'mapping_goal_footprint',self.footprint),
                margin_m=getattr(self,'mapping_margin_m',0.))
            missing=[c for c in cells if c not in self.grid.free and c not in self.grid.blocked]
            if missing:
                unknown=self.grid.cell_centers(missing);focus=True
        probes=np.column_stack([unknown,np.zeros(len(unknown))])
        intr=getattr(self,'mapping_intrinsics',None)
        # Keep the proven exploration order until only a small gap remains.
        targeted=focus and len(probes)<=6
        offsets=np.zeros((1,3))
        if targeted:
            offsets=np.array([[-1,-1,0],[-1,1,0],[1,-1,0],[1,1,0]])*self.grid.resolution*.5
        cell_points=probes[:,None,:]+offsets
        candidates=[]
        for i,q in enumerate(qs):
            if i%16==0:time.sleep(.001)
            t=model.camera_pose(q) if poses is None else poses[i];direction=t[:3,2]
            if direction[2]>=-.2:continue
            # A floor look that did not reveal the needed cells must not win
            # repeatedly on its predicted field of view alone.
            if any(np.linalg.norm(t[:3,3]-p[:3,3])<.03
                   and direction@p[:3,2]>np.cos(np.deg2rad(10))
                   for p in self.mapping_views):continue
            floor=t[:3,3]-direction*(t[2,3]/direction[2])
            distance=np.linalg.norm(floor[:2]-base[:2,3])
            if not .25<distance<1.2:continue
            # Certify visibility of the whole map cell, with an image border
            # for arrival/calibration variation, rather than its centre alone.
            local=(cell_points-t[:3,3])@t[:3,:3]
            normalized=local[:,:,:2]/np.maximum(local[:,:,2:3],1e-9)
            visible=(local[:,:,2]>.1)&(local[:,:,2]<2.)
            if intr is None:
                visible&=np.all(abs(normalized)<([.60,.40] if targeted else [.65,.45]),axis=2)
            else:
                uv=normalized*[intr.fx,intr.fy]+[intr.cx,intr.cy]
                size=np.array([intr.width,intr.height])
                border=size*.05 if targeted else np.zeros(2)
                visible&=np.all((uv>=border)&(uv<size-border),axis=2)
            visible=np.all(visible,axis=1)
            if not np.any(visible):continue
            duration=np.max(abs(q-current)/[.005,.04,.04,.04])
            score=float(visible.sum())/(1.+duration*.03)
            candidates.append((score,q,t,i,int(visible.sum())))
        candidates.sort(key=lambda row: (-row[4] if targeted else 0,-row[0]))
        self._summary['floor_search']=dict(cached=cached,sampled=len(qs),
            goal_footprint_focus=focus,unknown_probes=len(probes),candidates=len(candidates),blocked_paths=0,
            arrival_rejections=0,detour_attempts=0,targeted_coverage=targeted)
        audit=dict(job_id=getattr(self.scan,'_job_id',''),attempt=index,candidates=len(candidates),
            unknown_probes=len(probes),unknown_xy_m=probes[:4096,:2].tolist(),
            unknown_xy_truncated=len(probes)>4096,base_world_transform=base.tolist(),
            current_q=current.tolist(),previous_views=[p.tolist() for p in self.mapping_views])
        print('MOBILE_FLOOR_SEARCH '+json.dumps(audit,separators=(',',':'),allow_nan=False),flush=True)
        generation=getattr(self,'generation',0)
        cancelled=lambda:getattr(self,'stopped',False) or getattr(self,'generation',0)!=generation
        def log_candidate(row,rank,stage,outcome,endpoint,**extra):
            score,q,_,candidate_index,visible=row
            record=dict(job_id=getattr(self.scan,'_job_id',''),attempt=index,rank=rank,
                candidate_index=candidate_index,q=q.tolist(),score=score,visible_cells=visible,
                stage=stage,outcome=outcome,endpoint=endpoint,**extra)
            print('MOBILE_FLOOR_CANDIDATE '+json.dumps(record,separators=(',',':'),allow_nan=False),flush=True)
        def live_endpoint(q):
            # _arm_prepare/_return_prepare refresh the measured base. Recheck
            # both the unchanged scene gate and the full reserved self box.
            return self.collision.floor_endpoint(q,refine=True,max_boxes=512,
                deadline=time.monotonic()+2.,cancelled=cancelled)
        joint_budget=dict(seconds=30.,checks=1024)
        def try_detours(detours):
            if not detours:return None
            goals=detours[:64]
            # Preserve the original direct/simple/history/search order for
            # ordinary admissions before adding any refined endpoint roots.
            for q,t,rank,row in goals:
                time.sleep(.001)
                self._summary['floor_search']['detour_attempts']+=1
                try:result=self._return_prepare(q,use_history=False)
                except ArmPathBlocked as exc:
                    log_candidate(row,rank,'detour','rejected_detour',None,path_reason=str(exc))
                    continue
                endpoint=live_endpoint(q)
                if not endpoint['accepted']:
                    log_candidate(row,rank,'live_recheck','rejected_endpoint',endpoint)
                    continue
                self._summary['floor_search']['path_strategy']=self._summary['arm_return']['strategy']
                log_candidate(row,rank,'detour','selected_detour',endpoint)
                self.mapping_views.append(t.copy());return result
            q,t,rank,row=detours[0]
            self._summary['floor_search']['detour_attempts']+=1
            try:result=self._return_prepare(q)
            except ArmPathBlocked as exc:
                self._summary['floor_search']['last_rejection']=str(exc)
                log_candidate(row,rank,'history','rejected_detour',None,path_reason=str(exc))
            else:
                endpoint=live_endpoint(q)
                if endpoint['accepted']:
                    self._summary['floor_search']['path_strategy']=self._summary['arm_return']['strategy']
                    log_candidate(row,rank,'history','selected_detour',endpoint)
                    self.mapping_views.append(t.copy());return result
                log_candidate(row,rank,'live_recheck','rejected_endpoint',endpoint)
            if joint_budget['seconds']<=0 or joint_budget['checks']<1:
                for _,_,rank,row in goals:
                    log_candidate(row,rank,'joint_search','not_run_budget_exhausted',None)
                return None
            from elesim_pilot.robot.arm.joint_path import connect_joint_path
            retracted=current.copy()
            retracted[0]=min(current[0],self.arm.bounds[0,0]+self.arm.uncertainty[0])
            began=time.monotonic()
            path,report=connect_joint_path(current,[q for q,t,_,_ in goals],self.arm.bounds,
                self.collision.certify_segment,samples=qs,seeds=[retracted,*self.history[:1]],
                cancelled=cancelled,max_seconds=joint_budget['seconds'],max_checks=joint_budget['checks'])
            joint_budget['seconds']=max(0.,joint_budget['seconds']-max(
                time.monotonic()-began,report.get('elapsed_s',0.)))
            joint_budget['checks']=max(0,joint_budget['checks']-report.get('edge_checks',0))
            self._summary['floor_search']['joint_search']=report
            if path is None:
                for _,_,rank,row in goals:
                    log_candidate(row,rank,'joint_search','not_found_within_budget',None,
                        search_status=report.get('status','unknown'))
                return None
            # Search uses a stationary snapshot: recertify against live state.
            result=self._arm_prepare(path[1:])
            endpoint=live_endpoint(path[-1])
            if not endpoint['accepted']:
                raise ArmPathBlocked('floor observation endpoint lost its tracking reserve')
            self._summary['floor_search']['path_strategy']='certified_joint_search'
            _,_,rank,row=goals[report['goal_index']]
            log_candidate(row,rank,'joint_search','selected_detour',endpoint)
            self.mapping_views.append(goals[report['goal_index']][1].copy());return result
        detours=[];pending=[]
        for rank,row in enumerate(candidates,1):
            _,q,t,_,_=row
            time.sleep(.001)
            endpoint=self.collision.floor_endpoint(q)
            if not endpoint['accepted']:
                self._summary['floor_search']['arrival_rejections']+=1
                if endpoint['reason']=='self_margin':pending.append((rank,row))
                log_candidate(row,rank,'fast','rejected_endpoint',endpoint)
                continue
            try:result=self._arm_prepare([q])
            except ArmPathBlocked as exc:
                self._summary['floor_search']['blocked_paths']+=1
                self._summary['floor_search']['last_rejection']=str(exc)
                detours.append((q,t,rank,row))
                log_candidate(row,rank,'fast','rejected_direct_path',endpoint,path_reason=str(exc))
                continue
            endpoint=live_endpoint(q)
            if not endpoint['accepted']:
                self._summary['floor_search']['arrival_rejections']+=1
                log_candidate(row,rank,'live_recheck','rejected_endpoint',endpoint)
                continue
            self._summary['floor_search']['path_strategy']='direct'
            log_candidate(row,rank,'fast','selected_direct',endpoint)
            self.mapping_views.append(t.copy());return result
        result=try_detours(detours)
        if result is not None:return result
        # The ordinary admission and all its bounded path options come first.
        # Only inconclusive self-separation tests with clear observed surfaces
        # may spend this bounded second-pass budget; no margin is reduced.
        deadline=time.monotonic()+12.
        refined_detours=[]
        for rank,row in pending:
            if cancelled():raise InterruptedError('floor endpoint refinement cancelled')
            _,q,t,_,_=row
            endpoint=self.collision.floor_endpoint(q,refine=True,max_boxes=512,
                                                   deadline=deadline,cancelled=cancelled)
            if not endpoint['accepted']:
                log_candidate(row,rank,'subdivision','rejected_endpoint',endpoint)
                continue
            self._summary['floor_search']['arrival_rejections']-=1
            try:result=self._arm_prepare([q])
            except ArmPathBlocked as exc:
                self._summary['floor_search']['blocked_paths']+=1
                self._summary['floor_search']['last_rejection']=str(exc)
                refined_detours.append((q,t,rank,row))
                log_candidate(row,rank,'subdivision','rejected_direct_path',endpoint,path_reason=str(exc))
                continue
            endpoint=live_endpoint(q)
            if not endpoint['accepted']:
                log_candidate(row,rank,'live_recheck','rejected_endpoint',endpoint)
                self._summary['floor_search']['arrival_rejections']+=1
                continue
            self._summary['floor_search']['path_strategy']='direct'
            log_candidate(row,rank,'subdivision','selected_direct',endpoint)
            self.mapping_views.append(t.copy());return result
        result=try_detours(refined_detours)
        if result is not None:return result
        if targeted or (not detours and not refined_detours):
            result=self._refine_floor_prepare(current,probes,model,candidates)
            if result is not None:return result
        raise RuntimeError('floor observation arm paths are blocked' if candidates
            else 'no downward camera pose for local floor mapping')
    def reserve_floor_view(self):
        if self.grid.assume_flat_floor:
            raise RuntimeError('active floor observation is disabled in the flat-floor workflow')
        remaining=self._summary.get('map_goal',{}).get('unknown_cells')
        goal=self._summary.get('mapping_goal_xy')
        previous=getattr(self,'_floor_progress',None)
        progress=(isinstance(remaining,int) and remaining>0 and goal is not None
            and previous is not None and previous[0]==tuple(goal) and remaining<previous[1])
        if (self.floor_attempts>=2*self.s.search_limit or
                (self.floor_attempts>=self.s.search_limit and not progress)):
            raise RuntimeError('floor observation budget exhausted')
        if isinstance(remaining,int) and goal is not None:
            self._floor_progress=(tuple(goal),remaining)
        self.floor_attempts+=1
        self._summary['mapping_attempts']=self.floor_attempts
        return self.floor_attempts


class _GraspPlanning:
    """Select grasp goals and check the current target before starting Hug."""

    def _reuse_goal(self, preview, snapshot, cancelled=lambda: False, *, replan_endpoint=False):
        from ..robot.arm.timed_home import moved
        track, planner, body, future = preview
        target = self.track.estimate
        changed = moved(body, self._measured_body(snapshot))
        if changed and not replan_endpoint:
            return None
        if (track.estimate is not target or self.clock()-target.stamp > self.s.target_age_s
                or self.grid.revision != planner.grid.revision
                or planner.rejected_goal is not self.planner.rejected_goal or self.restart_margin):
            return None
        try:
            goal, elapsed = future.result()
        except (ValueError, FloorObservationRequired, InterruptedError):
            return None
        if (goal.report.get('stationary_capture') or len(goal.path) != 2
                or getattr(self.model, 'capture', None) is None
                or self.planner.rejected(target, goal.pose)):
            return None
        # The old route (including a possible pivot) is never executable here.
        # Rebuild it from the latest body, using just the proposed endpoint.
        current = snapshot['pose']
        self.planner._require_current_clearance(current)
        if self.planner.robust_solution(target, current, target.error_m + self.s.hug_drift_error_m):
            return None  # Standard planner gives stationary pickup precedence.
        if hasattr(planner, '_entry_disks'):
            self.planner._entry_disks = planner._entry_disks
        self.planner.last_grasp_report = dict(planner.last_grasp_report, overlap_s=elapsed,
            recertified_after_motion=changed)
        fresh = self.planner._route_grasp(target, current, [(0., goal.pose)], direct=True,
                                          cancelled=cancelled)
        if (fresh is None or fresh.report.get('point') != goal.report.get('point')
                or self.clock()-target.stamp > self.s.target_age_s):
            return None
        return fresh

    def _grasp_goal(self):
        generation=self.generation
        def cancelled():return self.stopped or generation!=self.generation
        snapshot=self.feedback.snapshot(self.route()[:2])
        self.planner.body_z=snapshot['base']['pos'][2]
        self.planner.roll_pitch=snapshot['base']['rpy'][:2].copy()
        self._summary['map_current']=self.grid.footprint_status(snapshot['pose'],self.footprint,
            margin_m=self.planner.clearance_m)
        try:
            preview = getattr(self, '_early_plan', None)
            self._early_plan = None
            if preview is not None:
                goal = self._reuse_goal(preview, snapshot, cancelled,
                    replan_endpoint=bool(self.operation.get('returned_during_scan')))
                if goal is not None:
                    return dict(goal=goal)
            margin = getattr(self, 'restart_margin', 0.)
            return dict(goal=self.planner.grasp(self.track.estimate,snapshot['pose'],cancelled=cancelled,
                                               **({'restart_margin': margin} if margin else {})))
        except FloorObservationRequired as exc:
            return self._mapping_required(exc)
        finally:
            self._summary['grasp_planning']=dict(self.planner.last_grasp_report)

    def _check_grasp(self, original=None, previous_body=None, trims=0):
        snap = self.feedback.snapshot(self.route()[:2])
        target = self.track.estimate
        reason, report = self._home_state(snap)
        age = None if target is None else self.clock() - target.stamp
        report.update(target_age_s=age, body_pos=np.asarray(snap['base']['pos']).tolist(),
                      body_rpy=np.asarray(snap['base']['rpy']).tolist())
        if target is not None:
            report.update(target_origin=np.asarray(target.origin).tolist(), target_axis=np.asarray(target.axis).tolist())
        if age is None or age > self.s.target_age_s:
            reason = 'target_expired'
        elif reason is None:
            body = self._measured_body(snap)
            allowance = getattr(self, 'predicted_error', target.error_m) + self.s.hug_drift_error_m
            row = self.planner.robust_solution(target, snap['pose'], allowance, body, diagnostic=report)
            reason = report.get('reason')
        report['reason'] = reason or 'accepted'
        self._summary['grasp_admission'] = report
        if reason:
            self._summary['last_grasp_rejection'] = report
            if original is not None and reason in {'unsupported_probe', 'mixed_contact_branches', 'outside_capture', 'extend_collision', 'self_collision', 'object_collision', 'housing_collision'}:
                self.planner.rejected_goal = (target.revision, self.grid.revision, original.pose.copy())
            if (original is not None and trims < 2 and
                    reason in {'unsupported_probe', 'mixed_contact_branches'}):
                branch = (original.report['feature'], original.report['root'])
                def support(diag):
                    return sum(r is not None and (r['feature'], r['root']) == branch
                               for r in (p['solution'] for p in diag['probes']))
                if previous_body is not None:
                    prior = {}
                    self.planner.robust_solution(target, snap['pose'], allowance, previous_body,
                                                 diagnostic=prior)
                    if support(report) <= support(prior):
                        report['trim_outcome'] = 'no_progress'
                        return dict(accepted=False, reason=reason)
                goal = self.planner.local_grasp_goal(target, snap['pose'], body, original, allowance)
                if goal is not None:
                    if self.track.estimate is not target or self.clock()-target.stamp > self.s.target_age_s:
                        return dict(accepted=False, reason='target_expired')
                    report['trim_goal'] = goal.pose.tolist()
                    return dict(accepted=False, reason=reason, trim_goal=goal, measured_body=body)
            return dict(accepted=False, reason=reason)
        self._summary.update(solver_xy_mm=row.get('measured_xy_mm', row['xy_mm']),
                             policy_xy_mm=row['xy_mm'], policy_diameter_mm=row.get('diameter_mm',100),
                             hug_strategy=row.get('strategy','d100'), q_deg=row['q_deg'], weights=row['weights'])
        return dict(accepted=True,prepared=PreparedHug(row,target,body))


class SimPorts(_SceneObservation, _ObservationPlanning, _GraspPlanning):
    def __init__(self,connection,service,state,scan,*,simulation_status,model_root,settings=None,clock=time.monotonic):
        self.connection,self.service,self.state,self.scan=connection,service,state,scan
        self.simulation_status=simulation_status;self.model_root=Path(model_root)
        self.s=settings or Settings();self.clock=clock;self.feedback=Feedback(clock)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mobile-plan')
        self.camera=None;self.model=None;self.grid=None;self.track=None;self.last_send=0.;self.operation=None
        self.generation=0;self.history=[];self.scan_return_via=None;self.last_observation_base=None;self.scan_source=None
        self.last_command=None;self.stopped=False;self._summary={};self._latest={}
        self.last_target_q=None;self.mapping_views=[];self.mapping_intrinsics=None
        self.mapping_margin_m=0.
        self.floor_attempts=0;self._floor_progress=None
        self.reconstruction_only=False
        self.home_gait_available = False
        self.return_linear_assist=False
        self.home_executor=None
        self.prepare_home=None
        self.home_pool=ThreadPoolExecutor(max_workers=1, thread_name_prefix='home-proof')
    def route(self):return self.scan.route()
    def scan_feedback(self,source):
        snapshot=self.feedback.snapshot(source)
        joint,body=snapshot['joint'],snapshot['base']
        base=self.service._go2_arm_mount.arm_base_world_transform(body['pos'],body['rpy'])
        return dict(joint,identity=source,wall=joint['stamp']),body,base
    def context(self):
        s=self.simulation_status()
        if s is None:raise RuntimeError('no live Sim scene')
        return (self.route()[:2],s.epoch)
    def accept_telemetry(self,payload,**source):
        route=self.connection.motion_route()
        identity=(source['source_id'],source['source_boot_id'])
        if identity!=route[:2]:return
        if identity!=self.feedback.source:self._latest.clear()
        self.feedback.accept(payload,identity);self._latest.update(payload)
    def preflight(self,target_id,*,reconstruction_views=None):
        from elesim_protocol.scene_artifact import identifier
        identifier(target_id)
        if self.operation and self.operation.get('future') and not self.operation['future'].done():
            raise RuntimeError('previous mobile worker is still stopping')
        descriptor=next(d for d in self.connection.endpoints if d.get('endpoint_id')==self.route()[0])
        from elesim_protocol.messages import HOME_GAIT_CAPABILITY, HOME_DIAGONAL_CAPABILITY, HOME_LOCAL_BRAKE_CAPABILITY
        self.local_brake_available = HOME_LOCAL_BRAKE_CAPABILITY in descriptor.get("capabilities", ())
        self.diagonal_available = HOME_DIAGONAL_CAPABILITY in descriptor.get("capabilities", ())
        self.home_gait_available = HOME_GAIT_CAPABILITY in descriptor.get('capabilities', ())
        self.return_linear_assist=LINEAR_VELOCITY_CAPABILITY in descriptor.get('capabilities',())
        from elesim_protocol.timed_arm import CAPABILITY, HUG_CAPABILITY
        if reconstruction_views is None and not {CAPABILITY, HUG_CAPABILITY}.issubset(descriptor.get('capabilities', ())):
            raise RuntimeError('Update Sim for timed arm and hug contact control')
        if getattr(self.service,'_go2_arm_mount',None) is None:raise RuntimeError('mobile task needs a mounted Go2 arm')
        scan_status=(self.scan.status(paired_feedback=self.scan_feedback)
            if reconstruction_views is not None or self.s.scan_view_policy=='see' else self.scan.status())
        if not scan_status['can_start']:
            raise RuntimeError(scan_status['blocked_reason'] or 'stop competing arm workflows')
        self.guard()
        snapshot=self.feedback.snapshot(self.route()[:2]);q=snapshot['joint']['q']
        self.reconstruction_only=reconstruction_views is not None
        self.model=None
        if self.reconstruction_only:
            if type(reconstruction_views) is not int or not 2<=reconstruction_views<=24:
                raise ValueError('scan view budget must be 2..24')
            self.reconstruction_views=reconstruction_views
            self.reconstruction_start_q=q.copy()
        else:
            self.model=HugModel(self.model_root);self.model.validate_robot(self.scan.model_dir/'arm.urdf')
            self.model.validate_physics(self._latest.get('physics_profile'))
            self._require_home_start(q)
        self.target_id=target_id;self.stopped=False
        self.transport_recovered=False
        self._early_plan = self._home_proof = None
        self.grid=None;self.track=None;self.history=[];self.scan_return_via=None;self.last_observation_base=None
        self.scan_source=None;self._summary={};self.operation=None;self.last_frame_seq=-1
        self.last_target_q=None;self.mapping_views=[];self.mapping_intrinsics=None
        self.mapping_margin_m=0.
        self.floor_attempts=0;self._floor_progress=None
        if hasattr(self,'mapping_goal_xy'):del self.mapping_goal_xy
        if hasattr(self,'mapping_goal_pose'):del self.mapping_goal_pose
        if hasattr(self,'mapping_goal_footprint'):del self.mapping_goal_footprint
        if hasattr(self,'camera_cache'):del self.camera_cache
        if self.camera is not None:self.camera.stop();self.camera=None
    def _require_home_start(self,q):
        from elesim_protocol import ControlU,control_u_to_sim_q
        offsets=self.state.offset_values()[:4]
        display=control_u_to_sim_q(ControlU(*(v+o for v,o in
            zip((240.,180.,10.,10.),offsets))),self.service.control_mapping())
        calibrated=np.array([display.linear_m,display.roll_rad,display.theta1_rad,display.theta2_rad])
        # The UI Home preset includes operator calibration. It is a valid
        # initial view; transport still certifies every segment back to the
        # policy's exact canonical Home before any base move or learned path.
        if not any(np.all(abs(q-home)<=[.001,.015,.015,.015])
                   for home in (self.model.meta['home'],calibrated)):
            raise RuntimeError('Start mobile task at measured Home')
    def guard(self):
        host=self.connection.state_sink.get_state();s=self.simulation_status()
        if s is None or s.paused or not host.connected or not host.torque_enabled or host.claw_closed is not False:
            raise RuntimeError('running Sim, torque ON and open claws required')
        if host.safety_fault or not host.reply_ok:raise RuntimeError(host.safety_fault or host.reply_reason or 'Sim rejected command')
        if self._latest.get('go2_controller_fault'):raise RuntimeError(self._latest['go2_controller_fault'])
        if self.model is not None and self.operation is not None and not self.stopped:
            self.model.validate_physics(self._latest.get('physics_profile'))
        if self.operation is not None and 'home_execution' in self.operation:
            # Let the executor observe a stale pair, cancel the exact motion ID,
            # and consume its stop acknowledgement even while feedback is stale.
            if self.feedback.source != self.route()[:2]:
                raise RuntimeError('missing source-matched Home feedback')
            return
        try:
            self.feedback.snapshot(self.route()[:2], self.s.feedback_timeout_s)
        except StaleFeedback:
            motion = (self.operation or {}).get('scan_motion')
            if motion is None or self.stopped or not self.scan.active or not motion.stop_for_feedback():
                raise
            return False

    def _home_snapshot(self, op):
        now = self.clock()
        try:
            snap = self.feedback.snapshot(self.route()[:2], self.s.feedback_timeout_s, latest=True)
            received = self.connection.telemetry_received_at
            if received is None or now - min(received, snap['joint']['received']) > .35:
                raise StaleFeedback('waiting for fresh Home encoder feedback')
        except StaleFeedback as exc:
            if now - op.setdefault('feedback_wait', now) > 2.:
                raise RuntimeError('timed Home feedback unavailable for 2 seconds') from exc
            raise StaleArmMeasurement(str(exc)) from exc
        op.pop('feedback_wait', None)
        return snap

    def summary(self):return dict(self._summary)
    def _send(self,grant,ownership,**body):
        channels=set()
        if 'q' in body or 'timed_arm' in body:channels.add('arm')
        if 'go2_vel' in body:channels.add('base')
        if not channels:raise ValueError('mobile command has no motion channel')
        for channel in channels:
            ownership.require(grant,self.route(),channel)
        self.connection.send_workflow_motion(dict(command='target',source='mobile_manipulation',**body),self.route())
    def _initialize(self):
        if self.grid is not None:return
        snap=self.feedback.snapshot(self.route()[:2]);b=snap['base'];body=self._measured_body(snap)
        self.base=self.service._go2_arm_mount.arm_base_world_transform(b['pos'],b['rpy'])
        context=with_base_world_transform(self.service._ik_context_for_host(),self.base)
        self.arm=ArmSelfCollision(self.scan.model_dir,joint_uncertainty=[.001,.015,.015,.015])
        self.collision=ScanCollision(self.arm,self.base,reserve_tracking=True)
        self.camera_model=ArmCameraModel(self.scan.model_dir.parents[1]/'arm/default.json',self.scan.hand_eye,
            base_world_transform=self.base)
        node_pos,node_rot=_forward_link_tf(context,[0.,0.,0.,0.])['node0']
        node=np.eye(4);node[:3,3]=node_pos;node[:3,:3]=node_rot
        self.node_in_body=np.linalg.inv(body)@node;self.arm_in_body=np.linalg.inv(body)@self.base
        map_resolution=.01
        # This workflow is restricted to the flat cylinder Sim profile.
        self.grid=LocalMap(resolution=map_resolution,origin_xy=b['pos'][:2]-map_resolution/2,
                           assume_flat_floor=True)
        self.grid.recenter(b['pos'][:2])
        self.track=None if self.reconstruction_only else TargetTrack(self.target_id,self.s.min_position_error_m)
        # Conservative 3D spheres projected with the actual transport posture,
        # plus GO2 body/leg sweep envelope from this flat-floor task profile.
        home=(self.reconstruction_start_q if self.reconstruction_only else np.asarray(self.model.meta['home']))
        centers=self.collision._centers(home)
        centers=(centers-b['pos'])@body[:3,:3]
        radii=self.collision._radii
        spacing=self.grid.resolution/2
        self.footprint=transport_footprint(centers,radii,spacing=spacing)
        if not self.reconstruction_only:
            self.planner=BasePlanner(self.model,self.grid,self.footprint,self.node_in_body,b['pos'][2],self.s)
            self.planner.roll_pitch=b['rpy'][:2].copy()
            self.transport_clearance_m=self.planner.clearance_m
            self.restart_margin=0.
        start=snap['joint']['q'].copy()
        self.last_command=start.copy();self.history=[start.copy()]
    def _measured_body(self,snapshot):
        b=snapshot['base']
        return body_frame(snapshot['pose'],b['pos'][2],b['rpy'][:2])
    def _captured_body(self,arm_base):
        body=arm_base @ np.linalg.inv(self.arm_in_body)
        return dict(pos=body[:3,3],rpy=Rotation.from_matrix(body[:3,:3]).as_euler('xyz'))
    def _arm_prepare(self,waypoints):
        # Recheck each segment at the current base and observed scene.
        base=base_world_transform_from_context(self.service._ik_context_for_host(self.connection.state_sink.get_state()))
        self.collision.base=base.copy()
        start=self.feedback.snapshot(self.route()[:2])['joint']['q']
        targets = [np.asarray(q, float) for q in waypoints]
        points = [start.copy()]
        if targets:
            points.extend(home_waypoints(start, targets[:-1], targets[-1]))
        for a,b in zip(points,points[1:]):
            report=self.collision.certify_segment(a,b)
            if not report['accepted']:raise ArmPathBlocked('arm transport/search path blocked: '+report.get('reason','collision'))
        return points
    def _return_prepare(self,goal,*,use_history=True,scan_return_via=None):
        began=time.monotonic()
        history=list(reversed(self.history))
        current=self.feedback.snapshot(self.route()[:2])['joint']['q'].copy()
        def candidates():
            if scan_return_via is not None:
                yield 'parked_capture_posture', [scan_return_via, goal]
            yield 'direct', [goal]
            yield from retracted_return_paths(current, goal, self.arm.bounds[0,0]+self.arm.uncertainty[0])
            if use_history:
                for count in range(1, len(history)+1):
                    yield 'history_prefix', history[:count]+[goal]
        for index,(strategy,waypoints) in enumerate(candidates()):
            if index:time.sleep(.001)
            try:points=self._arm_prepare(waypoints)
            except ArmPathBlocked:continue
            shortening=None
            remaining=30.-(time.monotonic()-began)
            if strategy=='history_prefix' and len(points)>3 and remaining>0:
                from elesim_pilot.robot.arm.joint_path import shorten_joint_path
                generation=getattr(self,'generation',None)
                shorter,shortening=shorten_joint_path(points,self.collision.certify_segment,
                    max_seconds=remaining,cancelled=lambda:getattr(self,'stopped',False)
                        or getattr(self,'generation',None)!=generation)
                if len(shorter)<len(points):
                    try:points=self._arm_prepare(shorter[1:])
                    except ArmPathBlocked:
                        # A live base change can invalidate a proposed shortcut.
                        # Revalidate the original too before retaining it.
                        points=self._arm_prepare(points[1:])
            self._summary['arm_return']=dict(strategy=strategy,
                segments=len(points)-1,goal_q=np.asarray(goal).tolist())
            if shortening is not None:self._summary['arm_return']['shortening']=shortening
            return points
        raise ArmPathBlocked('arm transport/search path blocked')
    def _start_home(self, op, *, concurrent=False):
        grant, ownership = op['grant'], op['ownership']
        def send(command):
            if command['operation']=='start_home':
                op['timed_id']=command['id']
                op.pop('home_cancel_sent', None)
            self._send(grant,ownership,timed_arm=command)
            if command['operation']=='cancel':
                op.pop('timed_id', None)
                op['home_cancel_sent']=True
        goal=np.asarray(self.model.meta['home'])
        warm = getattr(self, '_home_proof', None)
        self._home_proof = None
        proofs = {}
        if warm and warm[0] is self.collision.tree and warm[1].done():
            try:
                proofs = warm[1].result()
            except (RuntimeError, ValueError):
                pass  # Ordinary execution still requires a full certificate.
        self._summary['home_prepared_edges'] = len(proofs)
        op['home_execution']=self.home_executor(goal, send, observed=self.collision,
                                               pool=self.home_pool if concurrent else self.pool, return_via=self.scan_return_via,
                                               mobile_snapshot=lambda: self._home_snapshot(op),
                                               **({'proofs': proofs} if proofs else {}))
        self._summary['arm_return']=dict(strategy='continuous_home',goal_q=goal.tolist())
        self.scan_return_via=None

    def _advance_scan_home(self, op, now):
        # The same Sim executor and stop protocol own the arm until measured
        # arrival. Reconstruction may complete or fail on any of these ticks.
        status = self.scan.status()
        if status['job_id'] != op['scan_job_id'] or (not status['active'] and status['phase'] != 'completed'):
            raise RuntimeError(status.get('reason') or 'scan changed during return')
        try:
            next(op['home_execution'])
        except StopIteration:
            del op['home_execution']
            op.pop('timed_id', None)
            home = np.asarray(self.model.meta['home'])
            self.history = [home.copy()]
            op.update(returned_during_scan=True, capture_hold_q=home, hold_q=home)
            self.last_command = home.copy()
            self._summary['arm_return']['duration_s'] = now - op['return_started']

    def begin(self,phase,grant,ownership,**args):
        self.generation+=1;self.stopped=False
        op=dict(phase=phase,grant=grant,ownership=ownership,args=args,started=self.clock())
        previous = getattr(self, 'operation', None)
        self.operation=op
        if phase in {'plan_observation','plan_grasp'}:
            for field in ('mapping_goal_pose','mapping_goal_xy','mapping_goal_footprint'):
                if hasattr(self,field):delattr(self,field)
        timed_home = phase == 'transport' and self.home_executor is not None and self.can_time_home(self.route())
        if not timed_home and phase in {'acquire','reacquire','post_scan_acquire','plan_observation','plan_grasp',
                'transport','search','aim_observation','map_search','check_grasp','prepare_scan'}:
            if (phase in {'post_scan_acquire', 'plan_grasp'} and previous is not None
                    and 'capture_hold_q' in previous):
                if previous.get('returned_during_scan'):
                    op['returned_during_scan'] = True
                op['capture_hold_q'] = previous['capture_hold_q'].copy()
                op['hold_q'] = op['capture_hold_q']
            else:
                op['hold_q']=self.feedback.snapshot(self.route()[:2])['joint']['q'].copy()
        if phase in {'acquire','reacquire','post_scan_acquire'}:op['future']=self.pool.submit(self._observe,phase=='reacquire')
        elif phase=='plan_observation':op['future']=self.pool.submit(self._observation_goal)
        elif phase=='plan_grasp':op['future']=self.pool.submit(self._grasp_goal)
        elif phase in {'transport','search','aim_observation','map_search'}:
            self._initialize()
            if phase=='map_search':
                index=self.reserve_floor_view()
                op['future']=self.pool.submit(self._map_search_prepare,index)
                return op
            if phase=='transport':
                if timed_home:
                    if (args.get('purpose') == 'grasp' and previous is not None
                            and previous.get('returned_during_scan')
                            and self._stationary_at_home(self._home_snapshot(op))):
                        op['result'] = dict(purpose='grasp')
                    else:
                        self._start_home(op)
                    return op
                op['future']=self.pool.submit(self._return_prepare,np.array(self.model.meta['home']),
                    scan_return_via=self.scan_return_via)
                self.scan_return_via=None
                return op
            elif phase=='aim_observation':waypoints=[args['goal'].report['camera_q']]
            else:
                q=self.feedback.snapshot(self.route()[:2])['joint']['q'].copy()
                last_seen=getattr(self,'last_target_q',None)
                if last_seen is not None and np.any(abs(q-last_seen)>[.001,.015,.015,.015]):
                    # A floor look can hide the target for longer than its
                    # prediction budget. Recheck the return route and look
                    # from the last successful view before blind perturbations.
                    op['future']=self.pool.submit(self._return_prepare,last_seen.copy())
                    return op
                else:
                    q[1]=np.clip(q[1]+(.18 if args['index']%2 else -.36),self.arm.bounds[1,0],self.arm.bounds[1,1])
                    q[2]+=(-1 if args['index']%2 else 1)*.06
                    waypoints=[np.clip(q,self.arm.bounds[:,0],self.arm.bounds[:,1])]
            op['future']=self.pool.submit(self._arm_prepare,waypoints)
        elif phase in {'move_observation','move_grasp'}:
            if phase == 'move_grasp' and args['goal'].report.get('stationary_capture'):
                # No base command. Still reacquire and select again after the arm returns Home.
                self._summary['parking_skipped'] = True
                op['result'] = {}
                return op
            self._summary['base_goal']=dict(pose=args['goal'].pose.tolist(),kind=args['goal'].report['kind'],
                path=args['goal'].path.tolist())
            op['executor']=BaseExecutor(self.s,self.clock)
            snap=self.feedback.snapshot(self.route()[:2])
            if snap['base'].get('locomotion_stage','unknown')=='unknown':
                raise RuntimeError('Update Sim: measured Go2 locomotion stage required')
            goal = args['goal']
            turn_options = {}
            if phase == 'move_grasp' and 'base_clearance_m' in goal.report and not goal.report.get('planted_only'):
                def turn_path_free(a, b):
                    return self.grid.segment_free(a, b, self.footprint, margin_m=goal.report['base_clearance_m'])
                turn_options['turn_path_free'] = turn_path_free
            op['executor'].start(goal,snap['pose'],self.grid.revision,**turn_options)
            if phase == 'move_grasp' and not goal.report.get('planted_only') and getattr(self,'restart_margin',0.):
                op['executor'].walk_reserve_m = self.restart_margin - self.transport_clearance_m
                self.restart_margin = 0.
        elif phase=='prepare_scan':
            op['future']=self.pool.submit(self._initialize_scan)
        elif phase=='scan':
            op['mapped_scan_views']=0
            op['capture_bases']={}
            mobility=None
            if self.reconstruction_only or self.s.scan_view_policy=='see':
                from .scan_motion import ScanMotion
                mobility=ScanMotion(self,op)
                op["scan_motion"] = mobility
            general=self.reconstruction_only
            status=self.scan.start(self.target_id,self.reconstruction_views if general else self.s.max_views,
                roi_height_m=None if general else self.s.scan_roi_height_m,
                retain_lease=True,tracking_uncertainty=[.001,.015,.015,.015],
                finish_drift_bounds=None if general else (self.s.hug_body_position_tolerance_m,self.s.hug_body_rotation_tolerance_rad),
                finish_when=None if general else self._scan_observation_ready,
                on_fused=None if general else lambda points, obs: self._fused(op, points, obs),
                shared_camera=getattr(self,'camera',None),
                minimum_fused_views=1 if general else 2,
                view_policy='see' if general else self.s.scan_view_policy,
                return_q=self.reconstruction_start_q if general else self.model.meta['home'],
                scene_points=self.collision.cloud.points(),
                on_observation=lambda *capture:self._map_scan_observation(op,*capture,
                    scene_mapped=mobility is not None),mobility=mobility,general_object=general)
            op['scan_job_id']=status['job_id']
        elif phase=='check_grasp':op['future']=self.pool.submit(self._check_grasp, **args)
        elif phase=='hug':
            self._start_hug(op,args['prepared'])
        elif phase=='verify':
            op['result']=args['result']
            self._summary['hold_evaluation']=op['result']['evidence']
        else:raise RuntimeError('unknown mobile operation')
        return op

    def _initialize_scan(self):
        self._initialize()
        return {}

    def _home_state(self, snap):
        body = snap['base']
        error = np.abs(snap['joint']['q'] - self.model.meta['home'])
        state = dict(stage=body['locomotion_stage'], speed_mps=float(np.linalg.norm(body['velocity'])),
                     angular_radps=float(np.linalg.norm(body['angular'])), tilt_rad=np.asarray(body['rpy'][:2]).tolist(),
                     home_error=error.tolist())
        if not np.all(error <= [.001, .015, .015, .015]):
            return 'arm_outside_home', state
        if not (state['stage'] == 'stand' and state['speed_mps'] < .01 and state['angular_radps'] < .05
                and np.max(np.abs(state['tilt_rad'])) <= self.s.standing_tilt_tolerance_rad):
            return 'body_unsettled', state
        return None, state

    def _stationary_at_home(self, snap):
        return self._home_state(snap)[0] is None

    def _observe_brake(self, stamp):
        # Require an independent sighting, allowing the same checked multiview
        # refit as final reacquisition. Never authorize from a prediction.
        observed = self._observe(True, after=stamp)
        if not observed['visible'] or observed.get('predicted'):
            return dict(accepted=False, reason=observed.get('reason', 'no_measured_fit'))
        return self._check_grasp()

    def _start_hug(self,op,prepared):
        self.model.validate_robot(self.scan.model_dir/'arm.urdf')
        self.model.validate_physics(self._latest.get('physics_profile'))
        commands=self.model.commands(prepared.row)
        # The learned path ends on a fixed position. Keep that exact command
        # under the same physical evaluation while the loaded arm settles.
        from elesim_protocol.timed_arm import MAX_SAMPLES
        dt = self.model.meta['dt_s']
        end = min(MAX_SAMPLES, 1 + int(24. / dt), len(commands) + int(np.ceil(5. / dt)))
        if end > len(commands) and "commands_sha256" not in prepared.row:
            commands = np.concatenate((commands, np.repeat(commands[-1:], end-len(commands), axis=0)))
        snap=self.feedback.snapshot(self.route()[:2])
        if (prepared.target is not self.track.estimate
                or self.clock()-prepared.target.stamp>self.s.target_age_s
                or not self._stationary_at_home(snap)):
            raise RuntimeError('measured grasp handoff changed after preparation')
        op.update(body_frame=prepared.body,target=prepared.target,
                  solver_xy=solver_xy(prepared.target, prepared.body@self.node_in_body, self.planner.offset),
                  final_tick=len(commands)-1)
        self._check_hug_body(op,snap)
        op['timed_id']=uuid.uuid4().hex
        self._send_timed(op,'start_hug',dt_s=self.model.meta['dt_s'],q=commands.tolist())
        op['sent_at']=self.last_send

    def _send_timed(self,op,operation,**body):
        self._send(op['grant'],op['ownership'],timed_arm=dict(id=op['timed_id'],operation=operation,**body))
        self.last_send=self.clock()

    def _check_hug_body(self,op,snap):
        measured=self._measured_body(snap);initial=op['body_frame']
        movement=np.linalg.norm(measured[:3,3]-initial[:3,3])
        turn=Rotation.from_matrix(initial[:3,:3].T@measured[:3,:3]).magnitude()
        xy=solver_xy(op['target'],measured@self.node_in_body,self.planner.offset)
        drift=float(np.linalg.norm(xy-op['solver_xy'])/1000)
        self._summary.update(hug_solver_drift_m=drift,hug_body_translation_m=float(movement),
                             hug_body_rotation_rad=float(turn))
        if movement>self.s.hug_body_position_tolerance_m or turn>self.s.hug_body_rotation_tolerance_rad:
            raise RuntimeError('body moved beyond the stationary hug allowance')
        if drift>self.s.hug_drift_error_m:
            raise RuntimeError('body used the reserved solver-coordinate drift allowance')

    def _poll_hug(self,op,snap,now):
        self._check_hug_body(op,snap)
        report=self._latest.get('timed_arm',{})
        if report.get('id')!=op['timed_id']:
            # KEEP_LAST=1 can discard the start if a keepalive follows it
            # before Sim accepts it. Wait for a source-matched acknowledgement.
            if now-op['sent_at']>1.:
                raise RuntimeError('timed arm start was not acknowledged')
            return None
        state=report['state']
        if state=='completed' and report['tick']!=op['final_tick']:
            raise RuntimeError('timed arm completed at an unexpected tick')
        hold=op.get('verified_hold')
        if state=='cancelled' and (hold is None or report.get('reason')!='operator_cancelled'):
            raise RuntimeError('timed arm: '+report.get('reason','cancelled'))
        if hold is None and state in {'executing','completed'}:
            evidence=self._latest.get('manipulation_evaluation',{})
            matching=(evidence.get('id')==op['timed_id'] and evidence.get('tick')==report['tick'])
            if matching and evidence.get('success') is True and evidence.get('hold_s',0.)>=5.:
                hold=op['verified_hold']=dict(evidence)
                self._summary['verified_hold_tick']=report['tick']
                if state=='executing':
                    self._send_timed(op,'cancel')
                    return None
            elif state=='completed':
                finished=op.setdefault('finished_at',now)
                if matching or now-finished>1.:
                    return dict(verified=False,evaluated_failure=matching,
                        reason='Physical five-second hold was not verified',evidence=dict(evidence) if matching else {})
        if hold is not None and state in {'completed','cancelled'}:
            return dict(verified=True,evaluated_failure=False,reason='',evidence=hold)
        if state in {'pending','executing'} and now-self.last_send>.1:
            # Keep the timed grant until Sim proves it stopped. Subsequent
            # ordinary motion must not overwrite the cancel.
            self._send_timed(op,'cancel' if hold is not None else 'keepalive')
        return None
    @staticmethod
    def _scan_quality(estimate):
        return estimate.error_m<=.012 and policy_diameter(estimate.diameter*1000) is not None
    def _scan_observation_ready(self,points):
        try:
            temporary = TargetTrack(self.target_id)
            estimate=temporary.update(points,stamp=self.clock(),source=self.scan_source)
            if self.track is not None:
                self.track._last_fit = temporary._last_fit
        except ValueError:return False
        return self._scan_quality(estimate)

    def _finish_scan(self,op,status):
        self.history.extend(np.asarray(q,float) for q in status.get('return_q_path',()))
        views=status['accepted_views']
        summary=dict(policy=status['view_policy'], selected=status.get('selected_view_policies',[]),
            accepted_views=views,mapped_views=op['mapped_scan_views'],stop_reason=status['stop_reason'])
        if op.get('unmapped_scan_reason'):
            summary['unmapped_reason']=op['unmapped_scan_reason']
        self._summary['scan_handoff']=summary
        if views<2:
            summary['reason']='fewer than two registered scan views'
            return dict(quality_ok=False)
        observation=status['last_observation']
        source=tuple(observation['source'])
        if source!=self.scan_source or source[:2]!=op['grant'].route[:2]:
            raise RuntimeError('scan result source/calibration changed')
        if 'fused' in op:
            metadata, points = op.pop('fused')
            if metadata != observation:
                raise RuntimeError('fused observation identity changed')
        else:
            root=Path(status['scene_manifest']).parent
            with np.load(root/(self.target_id+'.npz'),allow_pickle=False) as data:
                points=data['observed'].copy()
        snap=self.feedback.snapshot(source[:2])
        joint=snap['joint']
        stamp=joint['received']-max(0.,joint['stamp']-observation['timestamp_s'])
        if self.stopped or self.operation is not op:
            raise RuntimeError('mobile scan handoff cancelled')
        try:
            if 'early' in op:
                self._early_plan = op.pop('early')
                self.track = self._early_plan[0]
                estimate = self.track.estimate
                stamp = estimate.stamp
            else:
                estimate=self.track.update(points,stamp=stamp,source=source)
        except ValueError as exc:
            summary['reason']=str(exc)
            return dict(quality_ok=False)
        self.last_frame_seq=max(self.last_frame_seq,observation['seq'])
        self.last_observation_base=op['capture_bases'].get(observation['seq'])
        self.predicted_error=estimate.error_m
        self._summary.update(target_world_m=estimate.origin.tolist(),diameter_mm=estimate.diameter*1000,
            target_error_m=estimate.error_m,predicted_target=False,observed_points=len(points),
            reused_target_views=False)
        self._summary.pop('diameter_prior_only',None)
        ready=self._scan_quality(estimate)
        # Inference can outlast the target age allowance. In that case the
        # existing post-scan reacquisition remains the next operation.
        fresh=self.clock()-stamp<=self.s.target_age_s
        summary.update(fresh=fresh,quality_ok=ready)
        return dict(quality_ok=ready,mapped_scan=ready and fresh and op['mapped_scan_views']>=2
                    and self.last_observation_base is not None)

    def _recover_transport_arm(self, op, snap, home):
        """Brake first; only command Home after a stationary, measured certificate."""
        q = snap['joint']['q']
        zero = [0., 0., 0.]
        body = snap['base']
        state = op.get('transport_recovery')
        if state is None:
            self._send(op['grant'], op['ownership'], q=q.tolist(), go2_vel=zero)
            if self.transport_recovered:
                raise RuntimeError('repeated transport arm tracking loss')
            self.transport_recovered = True
            state = op['transport_recovery'] = dict(phase='stopping', since=None, hold_q=q.copy())
            self._summary['transport_arm_recovery'] = dict(entry_error=(q-home).tolist())
            return None
        # Wall time spent polling the same sample is not measured settling.
        # Compare each channel against its own receipt clock, including for
        # coherent pairs assembled from different history entries.
        measured = (snap['joint']['received'], body['received'])
        def settled():
            since = state['since']
            if since is None or any(t < start for t, start in zip(measured, since)):
                state['since'] = measured
                return False
            return all(t - start >= self.s.settle_s for t, start in zip(measured, since))

        quiet = (body['locomotion_stage']=='stand' and np.linalg.norm(body['velocity'])<.01
                 and np.linalg.norm(body['angular'])<.05
                 and np.max(abs(body['rpy'][:2]))<=self.s.standing_tilt_tolerance_rad)
        if not quiet and state['phase'] == 'returning':
            self._send(op['grant'], op['ownership'], q=q.tolist(), go2_vel=zero)
            raise RuntimeError('base lost stance during transport arm recovery')
        if state['phase'] == 'stopping':
            if not quiet:
                state['since']=None
            if not quiet or not settled():
                self._send(op['grant'], op['ownership'], q=state['hold_q'].tolist(), go2_vel=zero)
                return None
        # Bound each sphere's displacement from the Home footprint throughout
        # the direct joint segment; include the actual body tilt and height.
        self.collision.base = self.service._go2_arm_mount.arm_base_world_transform(body['pos'],body['rpy'])
        centers = self.collision._centers(home)
        flat = planar(snap['pose'])
        local = (centers - flat[:3,3]) @ flat[:3,:3]
        growth = self.collision._lipschitz @ abs(q-home)
        footprint = transport_footprint(local, self.collision._radii+growth, spacing=self.grid.resolution/2)
        # While braking, keep the entry target under load. Once a certified
        # return is underway, a rejection freezes the current position instead.
        stop_q = state['hold_q'] if state['phase'] == 'stopping' else q
        if not self.grid.footprint_free(snap['pose'], footprint, margin_m=self.planner.clearance_m):
            self._send(op['grant'], op['ownership'], q=stop_q.tolist(), go2_vel=zero)
            home_footprint = transport_footprint(local, self.collision._radii, spacing=self.grid.resolution/2)
            self._summary['transport_arm_recovery']['footprint_rejection'] = dict(
                pose=snap['pose'].tolist(), measured_q=q.tolist(), margin_m=self.planner.clearance_m,
                home=self.grid.footprint_status(snap['pose'], home_footprint, margin_m=self.planner.clearance_m),
                swept=self.grid.footprint_status(snap['pose'], footprint, margin_m=self.planner.clearance_m))
            raise RuntimeError('transport recovery footprint blocked')
        if not self.collision.certify_segment(q,home)['accepted']:
            self._send(op['grant'], op['ownership'], q=stop_q.tolist(), go2_vel=zero)
            raise ArmPathBlocked('measured transport recovery to Home blocked')
        if state['phase']=='stopping':
            state.update(phase='returning', since=None)
        self._send(op['grant'], op['ownership'], q=home.tolist(), go2_vel=zero)
        if np.any(abs(q-home)>[.001,.015,.015,.015]):
            state['since']=None
            return None
        if settled():
            self._summary['transport_arm_recovery']['result']='home_restored'
            return dict(replan_transport=True)
        return None

    def poll(self,op):
        if op is not self.operation:raise RuntimeError('stale mobile operation')
        phase=op['phase'];now=self.clock()
        grant,ownership=op['grant'],op['ownership']
        if now-op['started']>180 and phase!='scan':raise RuntimeError('mobile phase timeout')
        if phase == 'scan' and 'home_execution' in op:
            self._advance_scan_home(op, now)
            return None
        if 'home_execution' in op:
            try:next(op['home_execution'])
            except StopIteration:
                op.pop('timed_id', None)
                self.history=[np.asarray(self.model.meta['home'])]
                return dict(purpose=op['args'].get('purpose',''))
            return None
        snap=self.feedback.snapshot(self.route()[:2])
        if 'settle_recheck' in op:
            self._hold(op, op['hold_q'])
            if now < op['settle_recheck']: return None
            del op['settle_recheck']
            op['future'] = self.pool.submit(self._check_grasp, **op.get('args', {}))
        if 'result' in op:return op['result']
        if 'future' in op and phase != 'move_grasp':
            if not op['future'].done():
                self._hold(op,op['hold_q']);return None
            result=op['future'].result();op.pop('future')
            if phase == 'check_grasp' and result.get('reason') == 'body_unsettled':
                op['settle_recheck'] = now + self.s.settle_s
                return None
            if phase not in {'transport','search','aim_observation','map_search'}:return result
            if snap['joint']['sim_time'] is None:raise RuntimeError('arm approach requires Sim-time feedback')
            # The Sim position actuator can assist the slider on every certified
            # Home leg. JointApproach still clamps each target to measured feedback.
            assisted = phase == 'transport' and self.return_linear_assist
            op.update(path=result,index=1,approach=JointApproach(result[0],result[1],
                      rates=JointApproach.return_rates if assisted else None),
                stable=None,last_at=snap['joint']['sim_time'])
            op['return_linear_assist'] = assisted
        if phase in {'transport','search','aim_observation','map_search'}:
            path=op['path'];i=op['index'];goal=path[i]
            sim_time=snap['joint']['sim_time']
            if sim_time is None or sim_time<op['last_at']:raise RuntimeError('arm approach Sim clock changed')
            dt=min(.1,max(0.,sim_time-op['last_at']));op['last_at']=sim_time
            q=op['approach'].step(snap['joint']['q'],dt)
            if self.last_command is None or not np.array_equal(q,self.last_command) or now-self.last_send>=.08:
                body=dict(q=q.tolist())
                if op.get('return_linear_assist'):
                    body['linear_velocity_m_s']=op['approach'].linear_velocity_reference()
                self._send(grant,ownership,**body);self.last_command=q;self.last_send=now
                if 'linear_velocity_m_s' in body:
                    report=self._summary['arm_return']
                    report['peak_linear_reference_m_s']=max(report.get('peak_linear_reference_m_s',0.),
                        abs(body['linear_velocity_m_s']))
            close=np.all(abs(snap['joint']['q']-goal)<[.001,.015,.015,.015]) and np.allclose(q,goal,atol=1e-8)
            if close:
                if op['stable'] is None:op['stable']=now
                if now-op['stable']>.3:
                    if i<len(path)-1:
                        op['index']+=1;op['stable']=None
                        op['approach']=JointApproach(goal,path[i+1],
                            rates=JointApproach.return_rates if op.get('return_linear_assist') else None)
                    else:
                        if phase=='transport':self.history=[np.array(self.model.meta['home'])]
                        else:self.history.extend(q.copy() for q in path[1:])
                        return dict(purpose=op['args'].get('purpose',''))
            else:op['stable']=None
        elif phase.startswith('move_'):
            home=np.asarray(self.model.meta['home'])
            outside=np.any(abs(snap['joint']['q']-home)>[.001,.015,.015,.015])
            if phase=='move_grasp' and (outside or 'transport_recovery' in op):
                return self._recover_transport_arm(op,snap,home)
            verdict = None
            if phase == 'move_grasp' and 'future' in op and op['future'].done():
                verdict = op.pop('future').result()
                # Observation integrates new obstacles. Do not reuse the walk snapshot.
                op.pop('first_unsafe', None)
            if "first_unsafe" not in op:
                op["first_unsafe"] = self.grid.sweep_snapshot(self.footprint)
            first_unsafe = op["first_unsafe"]
            def segment_free(a,b):
                executor = op['executor']
                options = ({'margin_m': executor.goal.report['base_clearance_m']}
                           if getattr(executor, 'stage', None) in {'turn_before_translation', 'turn_and_approach', 'brake_before_turn'}
                           and 'grasp_pivot_pose' in executor.goal.report else {})
                if getattr(executor, 'goal', None) and executor.goal.report.get('planted_only'):
                    options = {'margin_m': executor.goal.report['base_clearance_m']}
                reserve = getattr(executor, 'walk_reserve_m', 0.)
                if reserve:
                    options = dict(margin_m=max(executor.goal.report['base_clearance_m'],
                        self.transport_clearance_m + reserve))
                hit=first_unsafe(a,b,**options)
                if hit is not None:
                    self._summary['base_path_check']=dict(pose=np.asarray(a).tolist(),
                        goal=np.asarray(b).tolist(),first_unsafe_pose=hit.tolist(),
                        first_unsafe=self.grid.footprint_status(hit,self.footprint,**options),
                        current=self.grid.footprint_status(a,self.footprint,**options),
                        next=self.grid.footprint_status(b,self.footprint,**options))
                return hit is None
            b=snap['base'];stage=b.get('locomotion_stage','unknown')
            self._summary.pop('base_path_check',None)
            options = {}
            if (phase == 'move_grasp' and getattr(self.model, 'capture', None) is not None
                    and op.get('observed_event', False) is not op['executor'].brake_event
                    and op.get('observation_count', 0) < 1 + self.s.max_corrections
                    and not op['executor'].goal.report.get('planted_only')):
                options['observe_stop'] = True
                report = op['executor'].goal.report
                if 'capture_margin_mm' in report:
                    def entry_check(pose, coast, horizon):
                        return self.planner.capture_brake(self.track.estimate, pose, coast,
                            horizon*b['angular'][2], report['error_allowance_m'] + self.s.base_position_tolerance_m)
                    options['entry_check'] = entry_check
            try:
                velocity,done=op['executor'].step(snap['pose'],np.linalg.norm(b['velocity']),np.linalg.norm(b['angular']),
                    segment_free,posture_ready=(stage=='stand'
                        and np.max(abs(b['rpy'][:2]))<=self.s.standing_tilt_tolerance_rad),
                    body_velocity=b['velocity'],measurement_time=snap['joint'].get('sim_time'), **options)
            except RestartClearanceMiss:
                self._send(grant,ownership,q=home.tolist(),go2_vel=[0.,0.,0.])
                self.restart_margin = max(getattr(self, 'restart_margin', 0.),
                    self.transport_clearance_m + op['executor'].walk_reserve_m)
                self._summary['restart_clearance_m'] = self.restart_margin
                return dict(replan_transport=True)
            if phase == 'move_grasp' and op['executor'].stage == 'capture_observation':
                if verdict is not None:
                    done = op['executor'].finish_observation(verdict['accepted'], snap['pose'], segment_free)
                    self._summary['brake_capture'] = dict(self._summary['brake_capture'],
                        elapsed_s=now-op['brake_started'], frame_seq=self.last_frame_seq,
                        skipped_trim=done, reason=verdict.get('reason', 'accepted' if done else 'body_moved'))
                elif 'future' not in op:
                    stamp = snap['joint']['stamp']
                    op.update(observed_event=op['executor'].brake_event, brake_started=now,
                              observation_count=op.get('observation_count', 0)+1)
                    self._summary['brake_capture'] = dict(stamp=stamp, pose=snap['pose'].tolist(),
                        residual_mm=float(np.linalg.norm(op['executor'].goal.pose[:2]-snap['pose'][:2])*1000))
                    op['future'] = self.pool.submit(self._observe_brake, stamp)
            if getattr(op['executor'], 'brake_event', None):
                self._summary['base_brake'] = dict(op['executor'].brake_event,
                    coast_reapproached=op['executor'].coast_reapproached)
            self._summary['base_execution']=dict(stage=op['executor'].stage,
                locomotion_stage=stage,roll_pitch_rad=b['rpy'][:2].tolist())
            home=np.array(self.model.meta['home'])
            if np.any(abs(snap['joint']['q']-home)>[.001,.015,.015,.015]):
                raise RuntimeError('arm did not hold its checked posture')
            # Both channels share KEEP_LAST=1. A following arm-only hold
            # could overwrite the velocity before Sim takes either sample.
            target = dict(q=home.tolist(), go2_vel=velocity.tolist())
            if phase == 'move_grasp' and getattr(self, 'home_gait_available', False) and self.grid.assume_flat_floor:
                # Keep the original MPC command on the wire. Reserve a wider
                # swept footprint for policy tracking and brake drift.
                def gait_corridor_free(start, end):
                    margin = max(op['executor'].goal.report['base_clearance_m'],
                                 self.transport_clearance_m + op['executor'].walk_reserve_m)
                    return first_unsafe(start, end, margin_m=margin+.10) is None
                target['home_gait'] = op['executor'].home_gait_request(snap['pose'],velocity,gait_corridor_free,
                    diagonal=getattr(self, 'diagonal_available', False),
                    local_brake=getattr(self, 'local_brake_available', False))
                ready = self._latest.get('home_gait_status')
                direction = target['home_gait']
                if direction != 'brake' and op.get('gait_direction') != direction:
                    # Bound every Home sphere over the authorized 30 mm / 0.05 rad
                    # planted change (including tilt about the body origin).
                    base = self.service._go2_arm_mount.arm_base_world_transform(b['pos'], b['rpy'])
                    points = self.arm.link_poses(home)
                    centers = np.concatenate([self.arm.local[name] @ points[name][:3,:3].T +
                                              points[name][:3,3] for name in self.arm.names])
                    world = centers @ base[:3,:3].T + base[:3,3]
                    reserve = .03 + .05*np.linalg.norm(world-b['pos'],axis=1)
                    radii = self.collision._radii + self.collision._tracking_margin + reserve
                    tree = self.collision.tree
                    if (not ready or tree is None or np.any(world[:,2] <= radii+self.collision.margin_m)
                            or np.any(tree.query(world)[0] <= radii+self.collision.margin_m)):
                        direction = 'brake'
                target['home_gait'] = direction
                if direction != op.get('gait_direction'):
                    op['gait_direction'] = direction
                    op['gait_segment'] = uuid.uuid4().hex
                    op['gait_brake_circle'] = (op['executor'].gait_brake_circle if direction != 'brake' else None)
                if op.get('gait_brake_circle') is not None:
                    target['home_gait_brake_circle'] = op['gait_brake_circle']
                    self._summary['base_execution']['home_gait_brake_circle'] = op['gait_brake_circle']
                target['home_gait_segment'] = op['gait_segment']
                self._summary['base_execution'].update(home_gait_request=direction,
                    segment=op['gait_segment'], sim_home_gait=self._latest.get('home_gait_status'))
            self._send(grant,ownership,**target)
            self._summary['base_execution']['pilot_command_body_vx_vy_yaw_rate'] = velocity.tolist()
            self.last_send=now
            if done:return verdict if verdict is not None else dict()
        elif phase=='scan':
            if op.get('returned_during_scan'):
                self._hold(op, op['hold_q'])
            elif ('early' in op and 'scan_motion' in op and self.home_executor is not None
                    and self.can_time_home(self.route()) and not op.get('timed_id')
                    and self.scan.handoff_fused_arm(op['scan_job_id'], op['scan_motion'])):
                op['return_started'] = now
                self._start_home(op, concurrent=True)
                self._summary['arm_return']['during_scan'] = True
                return None
            elif ('fused' in op and not op.get('proof_requested') and self.prepare_home is not None
                    and self.can_time_home(self.route()) and not op.get('timed_id')):
                op['proof_requested'] = True
                try:
                    proof = self.prepare_home(self.home_pool, self._home_snapshot(op),
                                              np.asarray(self.model.meta['home']), self.collision)
                    self._home_proof = self.collision.tree, proof
                except (StaleArmMeasurement, RuntimeError):
                    self._home_proof = None
            status=self.scan.status()
            if status['job_id']!=op['scan_job_id']:raise RuntimeError('scan job changed')
            if status['active']:return None
            if self.scan.finalizing:
                if now-op.setdefault('finalizing_since',now)>10.:
                    raise RuntimeError('scan did not release its worker and motion hold')
                return None
            if status['phase']=='observation_incomplete' and not self.reconstruction_only and status['accepted_views']<2:
                return self._finish_scan(op,status)
            if status['phase']!='completed':raise RuntimeError(status.get('reason','scan failed'))
            if self.reconstruction_only:
                return dict(reconstruction_complete=True)
            if op.get('returned_during_scan'):
                status = dict(status, return_q_path=[op['hold_q'].tolist()])
            elif status.get('view_policy') == 'see' and status['accepted_views'] >= 2:
                # Mobile SEE publishes the final commanded capture pose in return_q_path.
                # Holding a measured deflection as a new target adds the load bias again.
                q = np.asarray(status['return_q_path'][-1], dtype=float)
                if q.shape != (4,) or not np.all(np.isfinite(q)):
                    raise RuntimeError('invalid mobile scan capture hold target')
                op['capture_hold_q'] = q.copy()
                op['hold_q'] = op['capture_hold_q']
                self._summary['capture_hold_q'] = q.tolist()
            else:
                op['hold_q']=snap['joint']['q'].copy()
            op['future']=self.pool.submit(self._finish_scan,op,status)
        elif phase=='hug':
            return self._poll_hug(op,snap,now)
        return None
    def _hold(self,op,q):
        if self.clock()-self.last_send<.08:return
        actual=self.feedback.snapshot(self.route()[:2])['joint']['q']
        if np.any(abs(actual-q)>[.001,.015,.015,.015]):raise RuntimeError('arm did not hold its checked posture')
        self._send(op['grant'],op['ownership'],q=np.asarray(q).tolist());self.last_send=self.clock()
    def stop(self,reason):
        self.stopped=True;self.generation+=1
        op=self.operation
        if op is None:return
        try:
            if op['phase']=='scan':self.scan.request_cancel(reason)
            if 'home_execution' in op:
                op['home_execution'].close()
                if op.get('home_cancel_sent'):
                    # The generator already sent the exclusive cancel.
                    return
            if op.get('timed_id'):
                # Timed execution exclusively owns motion and admits only a
                # stopped base. Do not overwrite its cancel with a second
                # latest-only frame; q/velocity cannot share timed commands.
                command=dict(command='target',timed_arm=dict(id=op['timed_id'],operation='cancel'))
            else:
                command=dict(command='target',go2_vel=[0.,0.,0.])
                if op.get('return_linear_assist') and self.last_command is not None:
                    # An ordinary position hold clears the Sim velocity reference immediately.
                    command['q']=self.last_command.tolist()
            self.connection.send_workflow_motion(command,op['grant'].route)
        finally:
            if self.connection.motion_route()==op['grant'].route:self.connection.clear_pending_motion()
    def close(self):
        self.stopped=True;self.pool.shutdown(wait=True,cancel_futures=True)
        self.home_pool.shutdown(wait=True,cancel_futures=True)
        if self.camera is not None:self.camera.stop()
