from dataclasses import replace
import json
from types import SimpleNamespace as NS

import numpy as np
import cv2
import pytest
import yaml

from elesim_pilot.reconstruction import Measurement, Pipeline, PipelineCancelled, Task
from elesim_pilot.reconstruction.contracts import Pose
from elesim_pilot.reconstruction.scan import ActiveScan
from elesim_pilot.vision.partial_cloud import SensorObservation
from elesim_pilot.vision.partial_cloud import VoxelCloud, reconstruct_view
from elesim_pilot.vision.perception.depth_pose import CameraIntrinsics
from elesim_protocol.scene_artifact import SceneArtifact


class CameraModel:
    def camera_pose(self, q):
        pose = np.eye(4)
        pose[0, 3] = q[0]
        return pose


class Planner:
    def __init__(self, choices=2, safe=True):
        self.choices, self.safe = choices, safe
        self.collision_checker = NS(certify_segment=lambda a, b:
            {'accepted': self.safe, 'reason': 'test-path'})

    def choose(self, points, q, poses, attempted, **kw):
        if len(attempted) > self.choices:
            return None
        return {'q': np.array(q)+[-.001, 0., 0., 0.], 'expected_visibility_gain': .2}

    def coverage(self, points, poses):
        return {'kind': 'view_direction_proxy', 'fraction': .5, 'unobserved_directions': [[0., 0., -1.]],
                'probe_count': 2, 'geometry_complete_claimed': False}


def sensor(q, seq):
    image = np.zeros((30, 60, 3), np.uint8)
    image[5:25, 5:25, 1] = 255
    image[5:25, 35:55, 2] = 255
    return SensorObservation(image, np.full((30, 60), .8, np.float32), 1.,
        CameraIntrinsics(100., 100., 30., 15., 60, 30), seq, 100.+seq,
        'sim', 'boot', 'calibration', tuple(q))


def pipeline(tmp_path):
    factory = lambda cls: {'factory': 'pilot.reconstruction_fixtures:'+cls}
    config = {'schema_version': 1, 'models': {'pose': factory('ScanPose'),
        'segmenter': factory('Segmenter'), 'completion': factory('Completion'),
        'mesher': {'factory': 'elesim_pilot.reconstruction.providers:VoxelSurface'}}}
    path = tmp_path/'models.yaml'
    path.write_text(yaml.safe_dump(config))
    return Pipeline.from_config(path)


def test_flat_scene_foreground_tracks_the_aimed_shape_from_rgbd_without_a_class():
    from elesim_pilot.reconstruction.foreground import FlatFloorForeground
    from elesim_pilot.vision.partial_cloud import reconstruct_view

    task=Task('arbitrary','selected')
    selector=FlatFloorForeground(options={},assets={})
    t=np.eye(4)
    t[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
    t[:3,3]=[0,0,.6]
    raw=sensor(np.zeros(4),1)
    depth=np.zeros(raw.depth_raw.shape,dtype=np.float32)
    depth[8:24,20:38]=.6
    depth[8:24,47:55]=.8
    frame=replace(raw,depth_raw=depth,color_bgr=np.zeros_like(raw.color_bgr))
    first=selector.segment_with_pose(Measurement(frame),Pose('world',t),task)[0]
    assert first.object_id=='selected' and first.label=='object'
    assert first.mask[10,30] and not first.mask[10,50]
    selector.remember(reconstruct_view(frame,first.mask,t).points_before)
    # The operator's original object remains selected once it leaves centre.
    moved=t.copy();moved[1,3]=.06
    frame=replace(frame,depth_raw=np.roll(depth,10,axis=1))
    following=selector.segment_with_pose(Measurement(frame),Pose('world',moved),task)[0]
    assert following.mask[10,42] and not following.mask[10,3]


def test_active_acquisition_records_silhouettes_and_exports_separate_scene_objects(tmp_path):
    engine = ActiveScan(pipeline(tmp_path), CameraModel(), Planner(), max_views=3)
    acquired, events, previews = [], [], []
    def capture(q, certificate):
        assert certificate['accepted']
        acquired.append(q.copy())
        return Measurement(sensor(q, len(acquired)))
    result, report = engine.run(capture, np.zeros(4), Task('orchard', 'apple-1'),
        tmp_path/'scan', progress=events.append, on_preview=previews.append)
    assert len(acquired) == 3
    assert not np.array_equal(acquired[0], acquired[1])
    assert report['phase'] == 'completed' and report['stop_reason'] == 'view_budget'
    assert report['geometry_complete_claimed'] is False
    assert report['coverage']['fraction'] == .5
    for index in range(3):
        raw = SensorObservation.load(tmp_path/'scan/frames'/f'{index:03d}.npz')
        assert raw.seq == index+1
        with np.load(tmp_path/'scan/silhouettes'/f'{index:03d}.npz', allow_pickle=False) as data:
            assert data['mask'].dtype == bool and data['mask'].sum() == 400
            png = cv2.imread(str(tmp_path/'scan/silhouettes'/f'{index:03d}.png'), cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(png > 0, data['mask'])
    artifact = SceneArtifact.load(report['scene_manifest'])
    assert [o.object_id for o in artifact.objects] == ['apple-1', 'tree-1']
    assert [o.role for o in artifact.objects] == ['target', 'obstacle']
    assert result.objects[0].shape.cloud.observed[:, 0].max() < result.objects[1].shape.cloud.observed[:, 0].min()
    assert result.objects[0].shape.predicted.shape == (1, 3)
    initial, partial, final = previews[0], previews[-2], previews[-1]
    assert {o['id'] for o in initial if 'points' in o} == {'apple-1', 'tree-1'}
    capture_previews = previews[:-2]
    assert len(capture_previews) == 3
    for older, newer in zip(capture_previews, capture_previews[1:]):
        assert [obj['id'] for obj in newer] == [obj['id'] for obj in older]
        for before, after in zip(older, newer):
            assert before['id'] == after['id']
            assert after['points'][:len(before['points'])] == before['points']
            assert len(before['points']) < len(after['points']) <= 192
    assert {o['id'] for o in partial if 'triangles' in o} == {'apple-1'}
    assert {o['id'] for o in partial if 'points' in o} == {'tree-1'}
    tree_points = next(o['points'] for o in capture_previews[-1] if o['id'] == 'tree-1')
    assert next(o['points'] for o in partial if o['id'] == 'tree-1') == tree_points
    assert {o['id'] for o in final if 'triangles' in o} == {'apple-1', 'tree-1'}
    for obj in final:
        assert 'points' not in obj
        assert len(obj['triangles']) <= 384 and len(obj['vertices']) <= 384
        assert 0 <= np.min(obj['triangles']) <= np.max(obj['triangles']) < len(obj['vertices'])


def test_mobile_scan_retains_observations_across_measured_base_relocations(tmp_path,monkeypatch):
    p=pipeline(tmp_path);view_planner=Planner(choices=4);base=np.eye(4)
    certificates=[];poses=[];captures=[];relocations=[];scene_poses=[]
    def certify(a,b):
        certificates.append((np.array(a),np.array(b)))
        return dict(accepted=True)
    view_planner.collision_checker.certify_segment=certify
    original_choose=view_planner.choose
    def choose(*args,**kwargs):
        result=original_choose(*args,**kwargs)
        if result is not None:result['base_pose']=np.array([base[0,3]+.004,0.,0.])
        return result
    view_planner.choose=choose
    def estimate(measurement,task):
        camera=CameraModel().camera_pose(measurement.sensor.encoder_q)
        return Pose(task.frame_id,measurement.base_world_transform@camera)
    p.models['pose'].implementation.estimate=estimate
    def forbidden(*args,**kwargs):raise AssertionError('fixed-base fitting used for mobile scan')
    monkeypatch.setattr('elesim_pilot.reconstruction.scan.refine_joint_scan',forbidden)
    view_planner.collision_checker.observe=forbidden
    def acquire(q,certificate):
        captures.append(q.copy())
        return Measurement(sensor(q,len(captures)),base_world_transform=base.copy())
    def relocate(choice):
        relocations.append(choice)
        base[0,3]=choice['base_pose'][0]
        return choice['q'].copy()
    engine=ActiveScan(p,CameraModel(),view_planner,max_views=5)
    _,report=engine.run(acquire,np.zeros(4),Task('mobile','apple-1'),tmp_path/'mobile',
        relocate=relocate,on_observation=lambda measurement,pose,points:poses.append(pose.copy()),
        scene_observer=lambda measurement,pose:scene_poses.append(pose.copy()))
    assert len(captures)==5 and len(relocations)==4 and report['accepted_views']==5
    assert report['joint_fit'] is None
    np.testing.assert_allclose(scene_poses,poses)
    assert poses[0][0,3]==0. and poses[-1][0,3]==pytest.approx(.012)
    assert len(certificates) == len(captures)
    for index, ((start, end), measured) in enumerate(zip(certificates, captures)):
        np.testing.assert_array_equal(start, measured, err_msg=f"stationary scan {index} start")
        np.testing.assert_array_equal(end, measured, err_msg=f"stationary scan {index} end")
    for index in range(5):
        with np.load(tmp_path/f'mobile/silhouettes/{index:03d}.npz') as raw:
            assert raw['base_world_transform'][0,3]==pytest.approx(.004*index)


@pytest.mark.parametrize('ready',[False,True])
def test_task_readiness_uses_two_accepted_views_and_the_exact_published_observed_cloud(tmp_path,ready):
    engine=ActiveScan(pipeline(tmp_path),CameraModel(),Planner(),max_views=3)
    acquired=[];checked=[]
    def capture(q,certificate):
        acquired.append(q.copy());return Measurement(sensor(q,len(acquired)))
    def finish(points):
        checked.append((len(acquired),points));return ready
    result,report=engine.run(capture,np.zeros(4),Task('orchard','apple-1'),tmp_path/'scan',finish_when=finish)
    assert len(acquired)==(2 if ready else 3)
    assert checked[0][0]==2
    if ready:
        assert report['stop_reason']=='task_observation_ready'
        target=next(o for o in result.objects if o.shape.cloud.object_id=='apple-1')
        assert checked[-1][1] is target.shape.cloud.observed
    else:assert report['stop_reason']=='view_budget'
    assert not report['geometry_complete_claimed'] and report['needs_more_observation']


def test_task_readiness_failure_cannot_publish_a_successful_scene(tmp_path):
    count=[0]
    def capture(q,certificate):
        count[0]+=1;return Measurement(sensor(q,count[0]))
    def failing(points):raise RuntimeError('task readiness failed')
    engine=ActiveScan(pipeline(tmp_path),CameraModel(),Planner(),max_views=3)
    with pytest.raises(RuntimeError,match='task readiness failed'):
        engine.run(capture,np.zeros(4),Task('orchard','apple-1'),tmp_path/'scan',finish_when=failing)
    assert not (tmp_path/'scan/scene/scene.json').exists()


def test_handoff_uses_rgbd_observations_before_completion(tmp_path):
    engine = ActiveScan(pipeline(tmp_path), CameraModel(), Planner(), max_views=2)
    emitted = []
    at_completion = []
    model = engine.pipeline.models["completion"].implementation
    complete = model.complete

    def record_completion(cloud, task):
        at_completion.append((cloud.object_id, len(emitted)))
        return complete(cloud, task)

    model.complete = record_completion
    attempts = iter(range(1, 3))

    def acquire(q, certificate):
        return Measurement(sensor(q, next(attempts)))

    result, report = engine.run(acquire, np.zeros(4), Task('orchard', 'apple-1'), tmp_path/'scan',
        on_observation=lambda measurement, pose, points: emitted.append((measurement, pose, points)))
    assert [m.sensor.seq for m, _, _ in emitted] == [1, 2]
    assert all(len(points) == 400 for _, _, points in emitted)
    assert sorted(at_completion) == [("apple-1", 2), ("tree-1", 2)]
    assert report['last_observation'] == {
        'seq': 2, 'timestamp_s': 102., 'source': ['sim', 'boot', 'calibration']}
    assert sum(len(obj.shape.predicted) for obj in result.objects) > 0


@pytest.mark.parametrize('limit',[0,1,2])
def test_acquisition_budget_finishes_only_two_or_more_already_accepted_views(tmp_path,limit):
    from elesim_pilot.reconstruction.scan import AcquisitionLimit
    count=[0]
    def acquire(q,certificate):
        if count[0]==limit:raise AcquisitionLimit('base_pose_budget_reached')
        count[0]+=1
        return Measurement(sensor(q,count[0]))
    engine=ActiveScan(pipeline(tmp_path),CameraModel(),Planner(),max_views=3)
    if limit<2:
        with pytest.raises(AcquisitionLimit):
            engine.run(acquire,np.zeros(4),Task('orchard','apple-1'),tmp_path/'scan')
        assert not (tmp_path/'scan/scene/scene.json').exists()
    else:
        _,report=engine.run(acquire,np.zeros(4),Task('orchard','apple-1'),tmp_path/'scan')
        assert report['accepted_views']==2 and len(report['views'])==2
        assert report['stop_reason']=='base_pose_budget_reached'
        assert report['geometry_complete_claimed'] is False
        assert len(list((tmp_path/'scan/frames').glob('*.npz')))==2


def test_general_scan_finishes_from_confirmed_captures_after_unsafe_relocation(tmp_path):
    from elesim_pilot.reconstruction.scan import AcquisitionLimit

    p = pipeline(tmp_path)
    p.models['segmenter'].implementation.remember = lambda points: None
    planner = Planner()
    choose = planner.choose
    planner.choose = lambda *args, **kwargs: dict(choose(*args, **kwargs), base_pose=np.zeros(3))
    captured = []
    moves = []

    def acquire(q, certificate):
        captured.append(q)
        return Measurement(sensor(q, len(captured)))

    def relocate(choice):
        moves.append(choice)
        if len(moves) == 2:
            raise AcquisitionLimit('mobile_sweep_blocked')
        return choice['q']

    engine = ActiveScan(p, CameraModel(), planner, max_views=3, general_object=True)
    _, report = engine.run(acquire, np.zeros(4), Task('orchard', 'apple-1'),
                            tmp_path/'scan', relocate=relocate)
    assert len(captured) == report['accepted_views'] == 2
    assert report['stop_reason'] == report['views'][-1]['relocation_stop'] == 'mobile_sweep_blocked'
    assert report['last_observation']['seq'] == 2
    assert report['geometry_complete_claimed'] is False


@pytest.mark.parametrize('alternative', [True, False])
def test_general_scan_recovers_or_finishes_after_stopped_parking_miss(tmp_path, alternative):
    from elesim_pilot.reconstruction.scan import ViewParkingMiss

    p = pipeline(tmp_path)
    p.models['segmenter'].implementation.remember = lambda points: None
    planner = Planner()
    choose = planner.choose
    planner.choose = lambda *args, **kw: dict(choose(*args, **kw), base_pose=np.zeros(3))
    planner.recover_view = lambda missed, *args, **kw: (
        dict(missed, policy='information', recovery='alternative_stationary_view') if alternative else None)
    frames, moves = [], []

    def acquire(q, certificate):
        frames.append(q)
        return Measurement(sensor(q, len(frames)))

    def relocate(choice):
        moves.append(choice)
        if len(moves) == 2:
            raise ViewParkingMiss('stopped outside trim reach')
        return choice['q']

    engine = ActiveScan(p, CameraModel(), planner, max_views=3, general_object=True)
    _, report = engine.run(acquire, np.zeros(4), Task('orchard', 'apple-1'),
                           tmp_path/'scan', relocate=relocate)
    assert report['accepted_views'] == len(frames) == (3 if alternative else 2)
    if alternative:
        assert report['views'][1]['parking_recovery'] == 'alternative_stationary_view'
    else:
        assert report['stop_reason'] == 'no_safe_view_after_parking_miss'


@pytest.mark.parametrize('alternative', [True, False])
@pytest.mark.parametrize('return_miss', [True, False])
def test_task_scan_reselects_once_after_parked_miss(tmp_path, alternative, return_miss):
    from elesim_pilot.reconstruction.scan import AcquisitionLimit, ParkedOpticalMiss, ParkedReturnMiss

    planner = Planner()
    choose = planner.choose
    planner.choose = lambda *a, **kw: dict(choose(*a, **kw), policy='see', base_pose=np.zeros(3))
    planner.recover_view = lambda missed, *a, **kw: (
        dict(missed, recovery='stationary_see_view', see_proposal={'camera_xyz': [1, 2, 3]})
        if alternative else None)
    moves = []
    frames = []

    def relocate(choice):
        moves.append(choice)
        if len(moves) == 1:
            choice['trim_checks'] = [dict(path_checked=False)]
            if return_miss:
                raise ParkedReturnMiss('return_segment')
            raise ParkedOpticalMiss('optical fit outside tolerance')
        return choice['q']

    def acquire(q, certificate):
        frames.append(q)
        return Measurement(sensor(q, len(frames)))

    engine = ActiveScan(pipeline(tmp_path), CameraModel(), planner, max_views=2)
    if not alternative:
        with pytest.raises(AcquisitionLimit, match='no_safe_view'):
            engine.run(acquire, np.zeros(4), Task('orchard','apple-1'), tmp_path/'scan', relocate=relocate)
        assert len(frames) == len(moves) == 1
        return
    _, report = engine.run(acquire, np.zeros(4), Task('orchard','apple-1'), tmp_path/'scan', relocate=relocate)
    assert report['views'][0]['parking_recovery'] == 'stationary_see_view'
    assert report['views'][0]['missed_trim_checks'] == [dict(path_checked=False)]
    assert len(frames) == len(moves) == 2


@pytest.mark.parametrize('returns', [True, False])
def test_second_gait_for_same_see_pose_is_last_choice(tmp_path, returns):
    from elesim_pilot.reconstruction.scan import ParkedOpticalMiss

    planner = Planner()
    choose = planner.choose
    planner.choose = lambda *a, **kw: dict(choose(*a, **kw), policy='see', base_pose=np.zeros(3))
    moves, captures = [], []
    nominal_motion = object()

    def recover(missed, *_args, **_kw):
        assert missed['nominal_motion'] is nominal_motion and len(captures) == 1
        if returns:
            return dict(missed, recovery='planted_see_view', planted_only=True)
        return None

    def relocate(choice):
        moves.append(choice)
        if len(moves) == 1:
            assert choice['consider_parked_view']
            choice['nominal_motion'] = nominal_motion
            raise ParkedOpticalMiss('nominal correction requires another walk')
        if returns:
            assert choice['planted_only']
        else:
            assert choice['motion'] is nominal_motion and not choice['consider_parked_view']
            assert choice['transport_q'] is None
        return choice['q']

    def acquire(q, certificate):
        captures.append(q)
        return Measurement(sensor(q, len(captures)))

    planner.recover_view = recover
    engine = ActiveScan(pipeline(tmp_path), CameraModel(), planner, max_views=2)
    _, report = engine.run(acquire, np.zeros(4), Task('orchard','apple-1'), tmp_path/'scan', relocate=relocate)
    assert len(moves) == len(captures) == 2
    assert report['views'][0]['parking_recovery'] == ('planted_see_view' if returns else 'nominal_see_reposition')


@pytest.mark.parametrize('returns', [True, False])
def test_general_scan_reacquires_without_fusing_lost_frames(tmp_path, returns):
    p = pipeline(tmp_path)
    p.models['segmenter'].implementation.remember = lambda points: None
    planner = Planner(choices=10)
    choose = planner.choose
    planner.choose = lambda *args, **kw: dict(choose(*args, **kw), base_pose=np.zeros(3))
    planner.recover_view = lambda missed, *args, **kw: dict(missed, recovery='same_camera_view')
    frames = []

    def acquire(q, certificate):
        frames.append(q)
        sample = sensor(q, len(frames))
        if len(frames)==3 or (not returns and len(frames)>3):
            sample.color_bgr[:, :, 1] = 0
        return Measurement(sample)

    engine = ActiveScan(p, CameraModel(), planner, max_views=5, general_object=True)
    _, report = engine.run(acquire, np.zeros(4), Task('orchard', 'apple-1'),
                           tmp_path/'scan', relocate=lambda choice: choice['q'])
    assert len(frames) == 5
    assert [v['seq'] for v in report['views']] == ([1,2,4,5] if returns else [1,2])
    assert report['stop_reason'] == ('view_budget' if returns else 'reacquisition_budget_exhausted')


def test_pending_calibration_collects_new_frames_before_accepting_a_view(tmp_path):
    from elesim_pilot.reconstruction.models import Model
    from elesim_pilot.reconstruction.pipeline import ObservationPending
    class Correction:
        calls = 0
        def correct(self, measurement, pose, task):
            self.calls += 1
            if self.calls < 3:
                raise ObservationPending('waiting for stable floor')
            return pose
    p = pipeline(tmp_path)
    p.corrections = (Model('pose_correction', Correction(), {'factory': 'test:Correction'}),)
    acquired = []
    base = np.eye(4)
    base[2, 3] = .8
    def capture(q, cert):
        acquired.append(q.copy())
        return Measurement(sensor(q, len(acquired)), base_world_transform=base)
    _, report = ActiveScan(p, CameraModel(), Planner(), max_views=3).run(
        capture, np.zeros(4), Task('orchard', 'apple-1'), tmp_path/'scan')
    assert len(acquired) == 5 and report['accepted_views'] == 3
    np.testing.assert_array_equal(acquired[0], acquired[2])
    assert len(report['calibration_observations']) == 2
    assert SensorObservation.load(tmp_path/'scan/frames/000.npz').seq == 3
    assert len(list((tmp_path/'scan/calibration').glob('*.npz'))) == 2
    from elesim_pilot.reconstruction.cli import load_measurements
    replay = list(load_measurements(tmp_path/'scan'))
    assert [sample.sensor.seq for sample in replay] == [1, 2, 3, 4, 5]
    for sample in replay:
        np.testing.assert_array_equal(sample.base_world_transform, base)


def test_unsupported_calibration_is_bounded_and_does_not_publish_a_scene(tmp_path):
    from elesim_pilot.reconstruction.models import Model
    from elesim_pilot.reconstruction.pipeline import ObservationPending
    class Correction:
        def correct(self, *args):
            raise ObservationPending('no supported floor')
    p = pipeline(tmp_path)
    p.corrections = (Model('pose_correction', Correction(), {'factory': 'test:Correction'}),)
    calls = []
    def capture(q, cert):
        calls.append(q)
        return Measurement(sensor(q, len(calls)))
    with pytest.raises(RuntimeError, match='calibration'):
        ActiveScan(p, CameraModel(), Planner(), max_views=3).run(
            capture, np.zeros(4), Task('orchard', 'apple-1'), tmp_path/'scan')
    assert len(calls) == 8
    assert not (tmp_path/'scan/scene/scene.json').exists()


def test_retained_joint_fit_uses_one_camera_transform_set_for_every_object(tmp_path, monkeypatch):
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, 0, 3] = -np.arange(4)*.001
    poses[:, 1, 3] = np.arange(4)*.03
    calls = []
    def fit(model, frames):
        calls.append(len(frames))
        if len(frames) != 4:
            return {'accepted': False, 'reason': 'insufficient_new_overlap'}
        return {'accepted': True, 'used_frames': [0, 1, 2, 3], 'camera_in_reference': poses,
            'points': np.concatenate([p@t[:3,:3].T+t[:3,3] for (_, p), t in zip(frames, poses)])}
    monkeypatch.setattr('elesim_pilot.reconstruction.scan.refine_joint_scan', fit)
    sequence = []
    def capture(q, cert):
        sequence.append(q)
        return Measurement(sensor(q, len(sequence)))
    engine = ActiveScan(pipeline(tmp_path), CameraModel(), Planner(choices=4), max_views=5)
    result, report = engine.run(capture, np.zeros(4), Task('orchard', 'apple-1'), tmp_path/'scan')
    assert calls == [4, 5]
    assert [item.shape.cloud.object_id for item in result.objects] == ["apple-1", "tree-1"]
    assert report['accepted_views'] == 4
    assert [v['fusion_used'] for v in report['views']] == [True]*4+[False]
    for item, channel in zip(result.objects, [1, 2]):
        expected = VoxelCloud(voxel_m=engine.pipeline.voxel_m)
        for i, pose in enumerate(poses):
            raw = SensorObservation.load(tmp_path/'scan/frames'/f'{i:03d}.npz')
            expected.add(reconstruct_view(raw, raw.color_bgr[:, :, channel] > 0, pose).points_before)
        np.testing.assert_allclose(item.shape.cloud.observed, expected.points(), atol=1e-10)


def test_view_exhaustion_preserves_partial_result_and_reports_reason(tmp_path):
    engine = ActiveScan(pipeline(tmp_path), CameraModel(), Planner(choices=0), max_views=4)
    _, report = engine.run(lambda q, cert: Measurement(sensor(q, 1)), np.zeros(4),
        Task('s', 'apple-1'), tmp_path/'scan')
    assert report['stop_reason'] == 'no_safe_distinct_view'
    assert report['needs_more_observation'] and not report['geometry_complete_claimed']
    assert report['accepted_views'] == 1
    assert report['phase'] == 'completed' and (tmp_path/'scan/scene/scene.json').is_file()


@pytest.mark.parametrize('choices', [0, 1])
def test_mobile_completion_prepares_and_runs_only_after_two_fused_views(tmp_path, choices):
    p = pipeline(tmp_path)
    prepared = []
    p.models['completion'].implementation.prepare = lambda: prepared.append('completion')
    p.prepare(stages=('pose', 'segmenter'))
    engine = ActiveScan(p, CameraModel(), Planner(choices=choices), minimum_fused_views=2)
    sequence = iter([1, 2])
    capture = lambda q, cert: Measurement(sensor(q, next(sequence)))
    result, report = engine.run(capture, np.zeros(4), Task('s', 'apple-1'), tmp_path/'scan')
    assert (tmp_path/'scan/frames/000.npz').is_file()
    assert report['accepted_views'] == 1 + choices
    if choices:
        assert prepared == ['completion']
        assert result is not None and report['predicted_points'] > 0
        assert report['phase'] == 'completed'
    else:
        assert prepared == [] and result is None
        assert report['phase'] == 'observation_incomplete'
        assert report['stop_reason'] == 'no_safe_distinct_view'
        assert report['required_fused_views'] == 2 and report['predicted_points'] == 0
        assert report['views'][0]['fusion_used'] and report['last_observation']['seq'] == 1
        assert not (tmp_path/'scan/scene').exists()


@pytest.mark.parametrize('change,reason', [
    ({'source_boot_id': 'other'}, 'source boot/calibration'),
    ({'calibration_id': 'other'}, 'source boot/calibration'),
    ({'seq': 1}, 'replayed or reordered'),
    ({'encoder_q': (.03, 0., 0., 0.)}, 'settled scan posture'),
])
def test_mixed_or_stale_acquisition_never_publishes_scene(tmp_path, change, reason):
    calls = []
    def capture(q, cert):
        calls.append(q)
        frame = sensor(q, len(calls))
        return Measurement(replace(frame, **change) if len(calls) == 2 else frame)
    engine = ActiveScan(pipeline(tmp_path), CameraModel(), Planner(), max_views=3)
    with pytest.raises(ValueError, match=reason):
        engine.run(capture, np.zeros(4), Task('s', 'apple-1'), tmp_path/'scan')
    assert not (tmp_path/'scan/scene/scene.json').exists()
    assert json.loads((tmp_path/'scan/scan.json').read_text())['phase'] == 'failed'


def test_rejected_path_never_calls_acquisition(tmp_path):
    called = []
    engine = ActiveScan(pipeline(tmp_path), CameraModel(), Planner(safe=False))
    with pytest.raises(ValueError, match='unsafe scan segment'):
        engine.run(lambda *args: called.append(args), np.zeros(4), Task('s', 'apple-1'), tmp_path/'scan')
    assert not called


def test_cancellation_stops_next_movement_and_keeps_a_diagnostic(tmp_path):
    called = []
    def capture(q, cert):
        called.append(q)
        return Measurement(sensor(q, 1))
    engine = ActiveScan(pipeline(tmp_path), CameraModel(), Planner())
    with pytest.raises(PipelineCancelled):
        engine.run(capture, np.zeros(4), Task('s', 'apple-1'), tmp_path/'scan', cancelled=lambda: bool(called))
    assert len(called) == 1
    assert not (tmp_path/'scan/scene').exists()
    assert json.loads((tmp_path/'scan/scan.json').read_text())['phase'] == 'cancelled'
