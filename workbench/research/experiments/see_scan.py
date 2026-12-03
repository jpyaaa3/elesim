"""Render the next view chosen by each planner in a fixed Genesis arm scene."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import uuid

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from elesim_pilot.mobile_manipulation.contracts import Settings
from elesim_pilot.mobile_manipulation.runtime import SimPorts
from elesim_pilot.mobile_manipulation.target_track import TargetTrack
from elesim_pilot.reconstruction import Measurement, Pipeline, Task
from elesim_pilot.reconstruction.models import load_model, load_models
from elesim_pilot.reconstruction.scan import ActiveScan
from elesim_pilot.reconstruction.scan_collision import ScanCollision
from elesim_pilot.robot.arm.approach import JointApproach
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from elesim_pilot.vision.multiview import ViewPlanner, transform
from elesim_pilot.vision.partial_cloud import ArmCameraModel, SensorObservation, VoxelCloud
from elesim_pilot.vision.perception.depth_pose import CameraIntrinsics
from elesim_pilot.vision.see import LIBRARY
from elesim_pilot.vision.see_planner import SeeViewPlanner
from elesim_sim.vision.render_device import check_camera_renderer
from elesim_sim.vision.sim_camera.mount import Node9EyeInHandCamera
from workbench.research.support.output import fresh_directory
from .arm_scan_evaluate import sample_shape, surface_distance
from .vision_arm_scene import ArmUrdf


# Identical start, two views, and mobile tracking tube for each policy.
CENTERS = ((.7, .15, .55), (.7, .175, .55))
TRACKING = (.001, .015, .015, .015)
ROI_HEIGHT = Settings().scan_roi_height_m


def _metrics(points, shape, roi_z):
    samples = sample_shape(shape, count=96_000)
    samples = samples[abs(samples[:, 2]-roi_z) <= ROI_HEIGHT/2]
    in_band = points[abs(points[:, 2]-roi_z) <= ROI_HEIGHT/2]
    result = {
        'points': len(points),
        'roi_surface_recall_5mm': float(np.mean(cKDTree(points).query(samples)[0] <= .005)),
        'roi_surface_p95_mm': (float(np.percentile(surface_distance(in_band, shape), 95)*1000)
                              if len(in_band) else None),
        'd100_ready': False,
    }
    try:
        estimate = TargetTrack().update(points, stamp=1., source=('sim', 'bench', 'zed'))
    except ValueError as exc:
        return {**result, 'fit_error': str(exc)}
    center = estimate.at_height(roi_z)
    return {**result, 'd100_ready': SimPorts._scan_quality(estimate),
            'diameter_mm': estimate.diameter*1000,
            'center_error_mm': float(np.linalg.norm(center[:2]-np.asarray(shape['center'])[:2])*1000),
            'fit_allowance_mm': estimate.error_m*1000}


def _trial(policy, model, data, config, acquire, start, base, output):
    safety = ScanCollision(ArmSelfCollision(data/'models/planning/zed-mini',
                           joint_uncertainty=TRACKING), base, reserve_tracking=True)
    planner_class = SeeViewPlanner if policy == 'see' else ViewPlanner
    began = time.monotonic()
    planner = planner_class(model, collision_checker=safety, roi_height_m=ROI_HEIGHT)
    prepare_s = time.monotonic()-began
    capture_s = 0.
    timing = {}

    def capture(q, certificate):
        nonlocal capture_s
        if not certificate['accepted']:
            raise RuntimeError('uncertified capture posture')
        stamp = time.monotonic()
        measurement = acquire(q)
        capture_s += time.monotonic()-stamp
        return measurement

    def progress(event):
        stage = event['stage']
        timing[stage] = time.monotonic()
        if stage in ('moving', 'calibrating', 'observed', 'choosing_view', 'reconstructing'):
            print(json.dumps({'policy': policy, 'case': output.parent.name,
                              **{k: v for k, v in event.items() if k != 'coverage'}}), flush=True)

    # Match the live segmentation and pose corrections. The example completion
    # and mesher preserve observed points without loading a learned shape prior.
    models, _ = load_models(config/'scan.example.yaml')
    specs = yaml.safe_load((config/'scan.integrated.yaml').read_text())['models']
    models['segmenter'] = load_model('segmenter', specs['segmenter'], config)
    corrections = [load_model('pose_correction', spec, config)
                   for spec in specs['pose_corrections']]
    with Pipeline(models, corrections) as pipeline:
        result, scan = ActiveScan(pipeline, model, planner, max_views=2).run(
            capture, start, Task(f'{output.parent.name}-{policy}', 'target'), output,
            progress=progress)
    points = result.objects[0].shape.cloud.observed
    row = {'views': scan['views'], 'calibration_retry_frames': len(scan.get('calibration_observations', ())),
           'stop_reason': scan['stop_reason'],
           'accepted_views': scan['accepted_views'], 'prepare_s': prepare_s,
           'capture_s': capture_s, 'fusion_voxel_m': pipeline.voxel_m}
    if len(scan['views']) == 2:
        goal = scan['views'][1]['q']
        outbound = JointApproach(start, goal).duration
        row.update(nominal_outbound_s=outbound,
                   nominal_round_trip_s=outbound+JointApproach(goal, start).duration,
                   planning_s=timing['moving']-timing['choosing_view'],
                   return_certificate=safety.certify_segment(goal, start))
    return points, row


def _recorded_setup(reference):
    # Use only the measured first robot pose and lens calibration from replay.
    sensor = SensorObservation.load(reference/'frames/000.npz')
    with np.load(reference/'silhouettes/000.npz', allow_pickle=False) as raw:
        base = raw['base_world_transform']
    intr = sensor.intrinsics
    fov = float(np.degrees(2*np.arctan(intr.height/(2*intr.fy))))
    start = np.asarray(sensor.encoder_q)
    return start, base, (intr.width, intr.height), fov


def compare(reference, data, config, output, report):
    import genesis as gs
    import torch

    start, base, resolution, fov = _recorded_setup(reference)
    hand_eye = data/'calibration/cameras/zed_mini.hand_eye.json'
    arm_model = data/'models/arm/default.json'
    urdf = data/'models/assemblies/zed-mini/arm.urdf'
    mesh = data/'models/objects/cylinder_100mm.obj'
    model = ArmCameraModel(arm_model, hand_eye, base_world_transform=base)
    arm = ArmUrdf(urdf, hand_eye)
    report.update(genesis=gs.__version__, start_q=start.tolist(), base=base.tolist(),
        resolution=list(resolution), vertical_fov_deg=fov, tracking=list(TRACKING),
        input_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (reference/'frames/000.npz', reference/'silhouettes/000.npz',
                         urdf, arm_model, hand_eye, mesh, config/'scan.example.yaml',
                         config/'scan.integrated.yaml', LIBRARY)})

    # This is the same hand-eye renderer as Sim, with a fixed base and direct q placement.
    gs.init(backend=gs.cpu, logging_level='warning')
    scene = gs.Scene(show_viewer=False,
        rigid_options=gs.options.RigidOptions(enable_collision=False, enable_self_collision=False,
            enable_joint_limit=False, disable_constraint=True))
    scene.add_entity(gs.morphs.Plane())
    target = scene.add_entity(gs.morphs.Mesh(file=str(mesh), pos=CENTERS[0], fixed=True),
        surface=gs.surfaces.Rough(color=(.85, .15, .15, 1.)))
    xyzw = Rotation.from_matrix(base[:3, :3]).as_quat()
    entity = scene.add_entity(gs.morphs.URDF(file=str(urdf), fixed=True, merge_fixed_links=False,
        pos=tuple(base[:3, 3]), quat=tuple(xyzw[[3, 0, 1, 2]])))
    eye = Node9EyeInHandCamera.create(scene, res=resolution, fov_deg=fov)
    scene.build()
    try:
        check_camera_renderer(scene.visualizer.rasterizer._renderer, use_gpu=False, label='see-scan')
        eye.bind(entity, hand_eye_path=str(hand_eye), parent_link=arm.parent)
        names = list(arm.joint_values(start))
        indices = [int(np.asarray(entity.get_joint(name).dofs_idx_local).reshape(-1)[0]) for name in names]
        intr = eye.intrinsics
        calib = CameraIntrinsics(intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height)

        def render(q, boot):
            values = arm.joint_values(q)
            entity.set_dofs_position(torch.tensor([values[n] for n in names], dtype=gs.tc_float),
                                     dofs_idx_local=indices)
            measured = entity.get_dofs_position(dofs_idx_local=indices).detach().cpu().numpy()
            measured_q = np.array([measured[0], measured[1], measured[2:7].mean(), measured[7:].mean()])
            np.testing.assert_allclose(measured_q, q, atol=2e-6, rtol=0.)
            frame = eye.capture(arm_q=tuple(measured_q), prefer_gpu=False, force_render=True)
            expected = model.camera_pose(measured_q)
            np.testing.assert_allclose(frame.camera_world_origin, expected[:3, 3], atol=2e-5, rtol=0.)
            np.testing.assert_allclose(frame.camera_world_look, .08*expected[:3, 2], atol=2e-5, rtol=0.)
            np.testing.assert_allclose(frame.camera_world_right, .08*expected[:3, 0], atol=2e-5, rtol=0.)
            sensor = SensorObservation(frame.color_bgr, frame.depth_raw, frame.depth_scale, calib,
                                      frame.seq, frame.ts, 'genesis-see', boot, 'zed', tuple(measured_q))
            return Measurement(sensor, base_world_transform=base)

        for index, center in enumerate(CENTERS):
            case = output/f'case-{index+1}'
            case.mkdir()
            target.set_pos(center)
            boot = uuid.uuid4().hex
            # Both policies need the same fresh frames at the initial posture,
            # including the frames used to establish the floor-plane reference.
            shared_start_frames = []
            shape = {'center': center, 'size': (.1, .1, 1.1), 'rotation': np.eye(3), 'kind': 'cylinder'}
            row = {'target_center_m': list(center), 'policies': {}}
            report['cases'].append(row)
            for policy in ('information', 'see'):
                start_reads = 0

                def acquire(q):
                    nonlocal start_reads
                    if not np.array_equal(q, start):
                        return render(q, boot)
                    if start_reads == len(shared_start_frames):
                        shared_start_frames.append(render(q, boot))
                    frame = shared_start_frames[start_reads]
                    start_reads += 1
                    return frame

                path = case/policy
                try:
                    points, trial = _trial(policy, model, data, config, acquire, start, base, path)
                    if 'first' not in row:
                        with np.load(path/'silhouettes/000.npz', allow_pickle=False) as raw:
                            world = transform(raw['observed_camera'], raw['estimated_world_from_camera'])
                        row['roi_center_z_m'] = float(np.mean(np.percentile(world[:, 2], [5, 95])))
                        first_cloud = VoxelCloud(voxel_m=trial['fusion_voxel_m'])
                        first_cloud.add(world)
                        row['first'] = _metrics(first_cloud.points(), shape, row['roi_center_z_m'])
                    trial['fused'] = _metrics(points, shape, row['roi_center_z_m'])
                    row['policies'][policy] = trial
                except (RuntimeError, ValueError) as exc:
                    row['policies'][policy] = {'error': str(exc)}
                    print(f'{case.name}/{policy}: {exc}', flush=True)
    finally:
        scene.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('payload/data'))
    parser.add_argument('--pilot-config', type=Path, default=Path('payload/config/pilot'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = fresh_directory(args.output)
    report = {'scope': 'Kinematic Genesis RGB-D capture with measured URDF joint positions',
              'max_views': 2, 'roi_height_m': ROI_HEIGHT, 'complete': False, 'cases': []}
    try:
        compare(args.reference, args.data, args.pilot_config, root, report)
        report['d100_two_view_gate'] = all(
            trial.get('accepted_views') == 2 and trial['return_certificate']['accepted']
            and trial['fused']['d100_ready']
            for case in report['cases'] for trial in case['policies'].values())
        report['complete'] = True
    finally:
        (root/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(root/'report.json')
    if not report['d100_two_view_gate']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
