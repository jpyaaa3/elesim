"""Active static-object acquisition using model slots and measured capture callbacks.

This module has no DDS, simulator or actuator imports. The acquisition adapter
must execute the requested certified joint segment, settle, and return a fresh
source-fenced Measurement. Hidden surface completeness is never inferred from
scan saturation or a frame budget.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
import json
import time
from pathlib import Path

import numpy as np
import cv2
from scipy.spatial import cKDTree

from elesim_pilot.vision.multiview import ScanMap, refine_joint_scan, transform
from elesim_pilot.vision.partial_cloud import VoxelCloud, reconstruct_view
from .artifacts import export_result
from .contracts import Measurement, ObjectCloud
from .pipeline import ObservationPending, PipelineCancelled
from .preview import append_cloud_points, mesh_preview


class AcquisitionLimit(RuntimeError):
    """Stop acquiring; only already accepted, coherent views may be finished."""


class ViewParkingMiss(AcquisitionLimit):
    """A stopped scan base can support a newly certified stationary view."""


class ParkedOpticalMiss(ViewParkingMiss):
    """All admitted corrections for this SEE proposal have been exhausted at rest."""


class ParkedReturnMiss(ViewParkingMiss):
    """The parked observation-to-return arm segment failed certification."""


def save_observation(sensor, path):
    np.savez_compressed(path, schema_version=1, color_bgr=sensor.color_bgr,
        depth_raw=sensor.depth_raw, depth_scale=sensor.depth_scale,
        intrinsics=[sensor.intrinsics.fx, sensor.intrinsics.fy, sensor.intrinsics.cx,
                    sensor.intrinsics.cy, sensor.intrinsics.width, sensor.intrinsics.height],
        seq=sensor.seq, ts=sensor.ts, source_id=sensor.source_id,
        source_boot_id=sensor.source_boot_id, calibration_id=sensor.calibration_id,
        encoder_q=sensor.encoder_q)


class ActiveScan:
    def __init__(self, pipeline, camera_model, planner, *, max_views=12, general_object=False,
                 minimum_fused_views=1):
        if type(max_views) is not int or not 2 <= max_views <= 24:
            raise ValueError('scan view budget must be 2..24')
        if type(minimum_fused_views) is not int or not 1 <= minimum_fused_views <= max_views:
            raise ValueError('required fused views must fit scan view budget')
        self.pipeline, self.camera_model, self.planner = pipeline, camera_model, planner
        self.general_object = general_object
        self.max_views = max_views
        self.minimum_fused_views = minimum_fused_views

    def run(self, acquire, start_q, task, output, *, cancelled=lambda: False, progress=lambda event: None,
            finish_when=None, on_observation=None, relocate=None, scene_observer=None, on_preview=None, on_fused=None):
        if finish_when is not None and not callable(finish_when):
            raise ValueError('scan readiness must be a callable')
        if on_observation is not None and not callable(on_observation):
            raise ValueError('scan observation sink must be a callable')
        if relocate is not None and not callable(relocate):
            raise ValueError('scan relocation must be a callable')
        if scene_observer is not None and not callable(scene_observer):
            raise ValueError('scan scene observer must be a callable')
        root = Path(output)
        root.mkdir(parents=True, exist_ok=False)
        (root/'frames').mkdir()
        (root/'silhouettes').mkdir()
        (root/'calibration').mkdir()
        report = {'schema_version': 1, 'phase': 'acquiring', 'scene_id': task.scene_id,
                  'target_id': task.target_id, 'geometry_complete_claimed': False, 'views': [],
                  'view_policy': getattr(self.planner, 'policy', 'information')}
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan-prepare")
        stop_prepare = threading.Event()
        pending = None
        def start_prepare():
            nonlocal pending
            if pending is None and self.minimum_fused_views > 1 and on_fused is not None:
                # No user frames cross this boundary. Only the completion
                # subprocess and CPU mesher dependencies are initialized here.
                pending = pool.submit(self.pipeline.prepare, stages=('completion', 'mesher'),
                    cancelled=lambda: stop_prepare.is_set() or cancelled())
        def finish_prepare(callbacks):
            if pending is not None:
                pending.result()
            stages = ('planner',) if pending is not None else ('completion', 'mesher', 'planner')
            self.pipeline.prepare(stages=stages, **callbacks)
        try:
            result = self._run(acquire, start_q, task, root, report, cancelled, progress,
                               finish_when, on_observation, relocate, scene_observer, on_preview, on_fused, start_prepare, finish_prepare)
            report['phase'] = 'observation_incomplete' if result is None else 'completed'
            return result, report
        except BaseException as exc:
            report['phase'] = 'cancelled' if isinstance(exc, (PipelineCancelled, InterruptedError)) else 'failed'
            report['error'] = str(exc)[:512]
            raise
        finally:
            stop_prepare.set()
            pool.shutdown(wait=True, cancel_futures=True)
            (root/'scan.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')

    def _run(self, acquire, start_q, task, root, report, cancelled, progress, finish_when,
             on_observation, relocate, scene_observer, on_preview, on_fused, start_prepare, finish_prepare):
        mapper = ScanMap(max_views=self.max_views)
        current = np.array(start_q, dtype=float)
        attempted, accepted_poses, captures, labels = [], [], [], {}
        incremental_poses = {}
        last_accepted_sensor = None
        identity, imu_calibration, last_seq, last_ts = None, None, -1, 0.
        fused, stalls = np.empty((0, 3)), 0
        fit = None
        finished_scene = None
        stop = 'view_budget'
        # Shared bend-offset fitting assumes one fixed base. Mobile observations
        # instead retain their individual measured transforms and overlap fits.
        nominal_fit = relocate is None and not self.general_object
        segment_start = current.copy()
        callbacks = dict(cancelled=cancelled, progress=progress)
        preview = {}
        def preview_capture(index, clouds, world_from_camera):
            if on_preview is None or cancelled():
                return
            for key, points in clouds.items():
                published = preview.get(key, {}).get('points', [])
                samples = append_cloud_points(transform(points, world_from_camera), published,
                    remaining_views=self.max_views-index-1)
                if samples:
                    preview[key] = dict(id=key, points=samples)
            on_preview(list(preview.values()))

        def preview_mesh(mesh):
            if on_preview is not None and not cancelled():
                geometry=mesh_preview(mesh)
                preview[mesh.object_id]=geometry
                on_preview(list(preview.values()))
        def accepted_transforms():
            return (incremental_poses if fit is None else
                {i:mapper.reference_pose@fit['camera_in_reference'][i] for i in fit['used_frames']})
        def scene_clouds(poses):
            clouds={}
            for i,(_,by_object,_) in enumerate(captures):
                if i not in poses:continue
                for key,values in by_object.items():
                    if len(values):
                        if key not in clouds:
                            clouds[key] = VoxelCloud(voxel_m=self.pipeline.voxel_m)
                        clouds[key].add(transform(values, poses[i]))
            return [ObjectCloud(key,labels[key],task.role(key),task.frame_id,cloud.points())
                    for key,cloud in clouds.items()]
        for attempt in range(self.max_views):
            index = len(captures)
            if cancelled():
                raise PipelineCancelled('scan cancelled')
            certificate = self.planner.collision_checker.certify_segment(
                segment_start, current)
            if not certificate['accepted']:
                raise ValueError('unsafe scan segment: '+certificate['reason'])
            progress({'stage': 'moving', 'view': index, 'views': self.max_views})
            measurement=None
            capture_started=time.monotonic()
            for calibration_attempt in range(8):
                if cancelled():
                    raise PipelineCancelled('scan cancelled during calibration')
                try:
                    measurement = acquire(current.copy(), certificate)
                except AcquisitionLimit as exc:
                    if len(accepted_poses)<2:raise
                    measurement=None;stop=str(exc);break
                if not isinstance(measurement, Measurement):
                    raise TypeError('scan acquisition must return Measurement')
                measurement = measurement.validated()
                sensor = measurement.sensor
                source = (sensor.source_id, sensor.source_boot_id, sensor.calibration_id)
                if identity is not None and identity != source:
                    raise ValueError('source boot/calibration changed during scan')
                if sensor.seq <= last_seq or sensor.ts < last_ts:
                    raise ValueError('replayed or reordered scan frame')
                if not np.allclose(sensor.encoder_q, current, rtol=0., atol=[.001, .015, .015, .015]):
                    raise ValueError('capture does not match settled scan posture')
                if measurement.imu is not None:
                    if imu_calibration is not None and imu_calibration != measurement.imu.calibration_id:
                        raise ValueError('IMU calibration changed during scan')
                    imu_calibration = measurement.imu.calibration_id
                identity, last_seq, last_ts = source, sensor.seq, sensor.ts
                try:
                    measurement, pose, instances = self.pipeline.observe(measurement, task, **callbacks)
                    break
                except ObservationPending as error:
                    name = f'view-{index:03d}-{calibration_attempt:02d}.npz'
                    save_observation(sensor, root/'calibration'/name)
                    report.setdefault('calibration_observations', []).append(dict(view=index,
                        seq=sensor.seq, file=name, reason=str(error), diagnostics=self.pipeline.diagnostics(),
                        base_world_transform=(None if measurement.base_world_transform is None
                                              else measurement.base_world_transform.tolist())))
                    progress({'stage': 'calibrating', 'view': index, 'reason': str(error)})
                    if calibration_attempt == 7:
                        raise RuntimeError('scan calibration unavailable after 8 coherent captures: '+str(error)) from error
            if measurement is None:break
            observe_scene = (scene_observer if scene_observer is not None else
                             getattr(self.planner.collision_checker, 'observe', None))
            if observe_scene is not None:
                observe_scene(measurement, pose.world_from_camera)
            if nominal_fit:
                nominal_fit = np.allclose(pose.world_from_camera,
                    self.camera_model.camera_pose(sensor.encoder_q), atol=1e-7)
            points = {}
            target_mask = None
            for instance in instances:
                if labels.get(instance.object_id, instance.label) != instance.label:
                    raise ValueError('object identity changed label across views')
                labels[instance.object_id] = instance.label
                if len(labels) > 16:
                    raise ValueError('scan object budget exceeded')
                partial = reconstruct_view(sensor, instance.mask, pose.world_from_camera,
                    max_points=min(20_000, 100_000//max(1, len(instances))))
                points[instance.object_id] = partial.points_camera
                if instance.object_id == task.target_id:
                    target_mask = instance.mask
            if target_mask is None or len(points[task.target_id]) < 60:
                if self.general_object and accepted_poses:
                    stop='target_lost_after_observation'
                    if relocate is not None and hasattr(self.planner,'recover_view'):
                        failures = report.setdefault('reacquisitions', [])
                        entry = dict(sequence=sensor.seq, attempt=attempt, outcome='exhausted',
                                     camera_pose=pose.world_from_camera.tolist())
                        failures.append(entry)
                        if attempt+1 >= self.max_views or len(failures)>2:
                            stop='reacquisition_budget_exhausted'
                            break
                        last = max(incremental_poses)
                        missed = dict(q=np.asarray(captures[last][0]), pose=incremental_poses[last],
                                      policy='reacquire',expected_visibility_gain=0.)
                        failed_poses = [np.asarray(item['camera_pose']) for item in failures]
                        choice = self.planner.recover_view(missed, placed, [*accepted_poses,*failed_poses],
                                                           cancelled=cancelled)
                        if choice is None:
                            stop='no_safe_reacquisition_view'
                            break
                        try:
                            current = np.asarray(relocate(choice),float)
                        except AcquisitionLimit as exc:
                            stop=str(exc)
                            break
                        segment_start=current.copy()
                        entry['outcome']=choice['recovery']
                        entry['see_proposal']=choice.get('see_proposal')
                        stop='view_budget'
                        continue
                    break
                raise ValueError('selected instance is not visible with sufficient depth; re-aim or rescan')
            # Each acquisition is recorded before any registration/model completion.
            save_observation(sensor, root/'frames'/f'{index:03d}.npz')
            np.savez_compressed(root/'silhouettes'/f'{index:03d}.npz', mask=target_mask,
                seq=sensor.seq, estimated_world_from_camera=pose.world_from_camera,
                base_world_transform=(np.empty((0, 4)) if measurement.base_world_transform is None
                                      else measurement.base_world_transform),
                observed_camera=points[task.target_id])
            if not cv2.imwrite(str(root/'silhouettes'/f'{index:03d}.png'), target_mask.astype(np.uint8)*255):
                raise OSError('could not save silhouette image')
            result = mapper.add(points[task.target_id], pose.world_from_camera,
                identity=source, seq=sensor.seq)
            row = {'view': index, 'seq': sensor.seq, 'timestamp_s': sensor.ts, 'q': list(sensor.encoder_q),
                   'accepted': bool(result['accepted']), 'reason': result['reason'],
                   'observed_points': len(points[task.target_id]), 'path_certificate': certificate,
                   'base_world_transform': (None if measurement.base_world_transform is None
                                            else measurement.base_world_transform.tolist()),
                   'pose_corrections': self.pipeline.diagnostics()['pose_corrections']}
            row['capture_and_fuse_s']=time.monotonic()-capture_started
            row['new_voxels']=result.get('new_voxels',0)
            report['views'].append(row)
            attempted.append(current.copy())
            captures.append((sensor.encoder_q, points, index))
            previous = fused
            if result['accepted']:
                last_accepted_sensor = sensor
                incremental_poses[index] = mapper.reference_pose@result['camera_in_reference']
                if self.general_object:
                    self.pipeline.models['segmenter'].implementation.remember(
                        transform(points[task.target_id],pose.world_from_camera))
                if on_observation is not None:
                    # Map evidence uses the measured camera pose before any
                    # target-only registration and before model completion.
                    if cancelled():
                        raise PipelineCancelled('scan cancelled')
                    on_observation(measurement, pose.world_from_camera,
                                   transform(points[task.target_id], pose.world_from_camera))
            accepted_poses = list(incremental_poses.values())
            fused = mapper.points()
            if not len(fused):
                raise ValueError('first scan observation rejected')
            if len(captures) >= 4 and nominal_fit:
                progress({'stage': 'registering', 'view': index})
                candidate = refine_joint_scan(self.camera_model,
                    [(q, p[task.target_id]) for q, p, _ in captures])
                if candidate['accepted']:
                    fit = candidate
            if not nominal_fit:
                fit = None
            if fit is not None:
                fused = fit['points']
                accepted_poses = [mapper.reference_pose@fit['camera_in_reference'][i]
                                  for i in fit['used_frames']]
            if len(previous):
                fresh = float(np.mean(cKDTree(previous).query(fused)[0] > .006))
                extent = float(np.max(np.abs(np.percentile(fused, [2,98], axis=0)
                                           -np.percentile(previous, [2,98], axis=0))))
                stalls = stalls+1 if fresh < .06 and extent < .003 else 0
                row.update(new_geometry_fraction=fresh, extent_change_m=extent)
            placed = transform(fused, mapper.reference_pose)
            report['coverage'] = self.planner.coverage(placed, accepted_poses)
            report['accepted_views'] = len(accepted_poses)
            report['observed_points'] = len(fused)
            progress({'stage': 'observed', 'view': index, 'accepted': row['accepted'],
                'accepted_views': len(accepted_poses), 'observed_points': len(fused),
                'coverage': report['coverage']})
            if row['accepted']:
                preview_capture(index, points, incremental_poses[index])
            if finish_when is not None and len(accepted_poses)>=2:
                # Test exactly the observed cloud that would be published,
                # before any completion model adds unobserved geometry.
                poses = accepted_transforms()
                clouds = scene_clouds(poses)
                target=next(c.observed for c in clouds if c.object_id==task.target_id)
                if finish_when(target):
                    finished_scene = poses, clouds
                    stop = 'task_observation_ready'
                    break
            if attempt == self.max_views-1:
                break
            if accepted_poses:
                start_prepare()
            progress({'stage': 'choosing_view', 'view': index})
            planning_started=time.monotonic()
            if hasattr(self.planner, 'set_observations'):
                poses = accepted_transforms()
                self.planner.set_observations([(captures[i][1][task.target_id], poses[i])
                    for i in sorted(poses)], sensor.intrinsics)
            if self.general_object and hasattr(self.planner,'recover_view'):
                offsets = np.asarray(accepted_poses)[:,:3,3]-np.mean(np.percentile(placed,[2,98],axis=0),axis=0)
                row['observed_directions'] = np.column_stack((
                    np.rad2deg(np.arctan2(offsets[:,1],offsets[:,0])),
                    np.rad2deg(np.arctan2(offsets[:,2],np.linalg.norm(offsets[:,:2],axis=1))),
                    np.linalg.norm(offsets,axis=1))).tolist()
            if hasattr(self.planner, 'set_transport_postures'):
                self.planner.set_transport_postures([captures[i][0] for i in sorted(accepted_transforms())
                                                     if i < index])
            choice = self.planner.choose(placed, sensor.encoder_q, accepted_poses, attempted,
                cancelled=cancelled)
            row['view_planning_s']=time.monotonic()-planning_started
            row['view_search'] = dict(getattr(self.planner, 'last_search', {}))
            if choice is None:
                stop = 'no_safe_distinct_view'
                break
            if choice.get('policy') != 'see' and len(accepted_poses) >= 4 and stalls >= 2 and choice['expected_visibility_gain'] < .015:
                stop = 'information_saturated'
                break
            row['next_expected_visibility_gain'] = float(choice['expected_visibility_gain'])
            row['next_view_policy'] = choice.get('policy', 'information')
            segment_start = sensor.encoder_q
            if relocate is None:
                current = choice['q']
            else:
                # The mobile adapter certifies and executes the complete base /
                # arm motion, then returns the measured, settled joints. The
                # next acquire is stationary at that new base, not an invented
                # joint segment from the previous base's observation.
                row['next_base_pose'] = np.asarray(choice['base_pose'], float).tolist()
                progress({'stage':'relocating','view':index})
                if not self.general_object and choice.get('policy') == 'see':
                    choice['consider_parked_view'] = True
                try:
                    try:
                        current = np.asarray(relocate(choice), dtype=float)
                    except ViewParkingMiss as exc:
                        row["parking_miss_reason"] = str(exc)
                        if not self.general_object and not isinstance(exc, (ParkedOpticalMiss, ParkedReturnMiss)):
                            raise
                        row['missed_optical_trace'] = choice.get('optical_trace', [])
                        row['missed_trim_checks'] = choice.get('trim_checks', [])
                        row['missed_base_pose'] = row['next_base_pose']
                        missed = choice
                        choice = self.planner.recover_view(missed, placed, accepted_poses, cancelled=cancelled)
                        row['recovery_search'] = dict(getattr(self.planner, 'last_search', {}))
                        if choice is None and 'nominal_motion' in missed:
                            choice = dict(missed, motion=missed['nominal_motion'], transport_q=None,
                                          walk_then_arm=True, consider_parked_view=False,
                                          recovery='nominal_see_reposition')
                        if choice is None:
                            raise AcquisitionLimit('no_safe_view_after_parking_miss')
                        row.update(next_base_pose=choice['base_pose'].tolist(),
                                   next_view_policy=choice['policy'],
                                   next_expected_visibility_gain=float(choice['expected_visibility_gain']),
                                   parking_recovery=choice['recovery'], recovery_proposal=choice.get('see_proposal'))
                        current = np.asarray(relocate(choice), dtype=float)
                except AcquisitionLimit as exc:
                    if not self.general_object or len(accepted_poses) < 2:
                        raise
                    row['relocation_stop'] = str(exc)
                    stop = str(exc)
                    break
                finally:
                    if choice and 'trim_checks' in choice:
                        row['trim_checks'] = choice['trim_checks']
                    if choice and 'optical_trace' in choice:
                        row['optical_trace'] = choice['optical_trace']
                if 'relocation_timing' in choice:
                    row['relocation_timing'] = choice['relocation_timing']
                if current.shape != (4,) or not np.isfinite(current).all():
                    raise ValueError('invalid measured relocation result')
                segment_start = current.copy()
        if cancelled():
            raise PipelineCancelled('scan cancelled')
        if finished_scene is None:
            poses = accepted_transforms()
            final_clouds = scene_clouds(poses)
        else:
            poses, final_clouds = finished_scene
        target_points = next(cloud.observed for cloud in final_clouds if cloud.object_id == task.target_id)
        report['accepted_views'] = len(poses)
        report['observed_points'] = len(target_points)
        report['coverage'] = self.planner.coverage(target_points, list(poses.values()))
        for i, row in enumerate(report['views']):
            row['fusion_used'] = i in poses
        last_used = report['views'][max(poses)]
        report['last_observation'] = {'seq': last_used['seq'], 'timestamp_s': last_used['timestamp_s'],
                                      'source': list(identity)}
        report['selected_view_policies'] = [row['next_view_policy'] for row in report['views'][:-1]
                                            if 'next_view_policy' in row]
        report.update(stop_reason=stop, needs_more_observation=True,
            world_placement_independently_verified=False,
            joint_fit=None if fit is None else {k:v for k,v in fit.items()
                if k not in {'points', 'camera_in_reference'}})
        if len(poses) < self.minimum_fused_views:
            report.update(required_fused_views=self.minimum_fused_views, predicted_points=0)
            return None
        if on_fused is not None:
            on_fused(target_points, dict(report['last_observation']))
        if self.minimum_fused_views > 1:
            finish_prepare(callbacks)
        progress({'stage': 'reconstructing', 'stop_reason': stop})
        preview_callbacks = dict(on_mesh=preview_mesh) if on_preview is not None else {}
        final_sensor = last_accepted_sensor if self.general_object else sensor
        result = self.pipeline.finish(final_clouds, task, final_sensor, views=len(captures),
            extra_provenance={'scan': {'stop_reason': stop, 'geometry_complete_claimed': False,
                'coverage': report['coverage'], 'reference': 'first accepted estimated camera frame'},
                'imu_calibration_id': imu_calibration}, **callbacks, **preview_callbacks)
        report['predicted_points'] = sum(len(obj.shape.predicted) for obj in result.objects)
        report['model_execution'] = result.provenance['model_execution']
        grasp_sections = None
        if self.general_object:
            from .grasp_section import grasp_section_preview, select_grasp_sections
            progress({'stage':'selecting_section'})
            target = next(item for item in result.objects if item.mesh.object_id == task.target_id)
            grasp_sections = select_grasp_sections(target.mesh,target.shape.cloud.observed,
                                                    cancelled=cancelled)
            report['grasp_sections'] = grasp_section_preview(grasp_sections)
        if cancelled():
            raise PipelineCancelled('scan cancelled')
        progress({'stage': 'exporting'})
        manifest = export_result(result, root/'scene', grasp_sections=grasp_sections)
        if cancelled():
            raise PipelineCancelled('scan cancelled during export')
        report['scene_manifest'] = str(manifest)
        return result
