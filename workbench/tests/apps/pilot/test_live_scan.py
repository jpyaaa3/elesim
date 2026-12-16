import threading
import time
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from elesim_pilot.reconstruction import PipelineCancelled
from elesim_pilot.reconstruction.live_scan import LiveScan
from elesim_pilot.vision.perception.depth_pose import CameraIntrinsics
from elesim_pilot.vision.perception.realsense_camera import RealSenseFrame
from elesim_protocol import SimMappingConfig, SimQ


@pytest.fixture
def rig(tmp_path):
    now, sent, released, frames = [10.], [], [], []
    host = NS(connected=True, q=SimQ(0., 0., 0., 0.), safety_fault='', reply_ok=True,
        reply_reason='', torque_enabled=True, claw_closed=False, go2_vel=(0., 0., 0.),
        go2_base_lin_vel_body=None, go2_base_ang_vel=None)
    state = NS(ik_running=False, set_q=lambda *q: None)
    c = NS(pilot_id='pilot', active_target='sim', desired_target='sim', lease_id='lease',
        mapping=SimMappingConfig(), dds_settings=None, state_sink=NS(get_state=lambda: host),
        endpoints=[{'endpoint_id': 'sim', 'instance_id': 'boot', 'role': 'sim', 'streams': {
            'rgbd': {'format': 'encoded-rgbd-v1', 'endpoint': '/sim/rgbd'}}}],
        clear_pending_motion=lambda: None,
        release_trajectory_route=lambda route: released.append(route))
    c.motion_targets = c.endpoints
    def send(q, route, **kw):
        sent.append((list(q), route, threading.get_ident(), kw))
        host.q = SimQ(*q)
    c.send_trajectory_q = send
    s = NS(_visual_busy=lambda: False, _pick_busy=lambda: False, _gaze_busy=lambda: False,
        pick_e2e_running=lambda: False, wrap_grasp_running=lambda: False,
        sim_reset_in_progress=False, _ik_context_for_host=lambda host: {'base_world_T': np.eye(4)})
    sim = NS(epoch=1, paused=False)
    class Camera:
        def __init__(self, **kw):
            self.kw, self.sequence = kw, 0
        def start(self): pass
        def stop(self): pass
        def capture(self, **kw):
            self.sequence += 1
            q = list(vars(host.q).values())
            frame = RealSenseFrame(np.zeros((10, 10, 3), np.uint8), np.ones((10,10), np.float32),
                1., CameraIntrinsics(20.,20.,5.,5.,10,10), seq=self.sequence, ts=1000.+now[0],
                source_id='sim', source_boot_id='boot', calibration_id='calibration', arm_q=q)
            frames.append(frame)
            return frame
    class Engine:
        def run(self, acquire, start, task, output, **kw):
            for step in range(2):
                sample = acquire(start+[-.001*step, 0., 0., 0.], {'accepted': True})
                assert sample.sensor.source_id == 'sim'
                np.testing.assert_allclose(sample.base_world_transform, np.eye(4))
            return None, {'stop_reason': 'view_budget', 'accepted_views': 2, 'geometry_complete_claimed': False}
    config = tmp_path/'models.yaml'
    config.write_text('test fixture')
    scan = LiveScan(c, s, state, simulation_status=lambda: sim, models_path=config,
        model_dir=tmp_path, hand_eye=tmp_path/'hand_eye.json', output_root=tmp_path/'scans',
        clock=lambda: now[0], camera_factory=Camera, engine_factory=lambda *a: Engine())
    def feedback(advance=True):
        now[0] += .05 if advance else 0.
        scan.accept_telemetry({'q_source': 'simulated', 'q': list(vars(host.q).values()),
            'measurement_time_s': 1000.+now[0], 'measurement_monotonic_s': now[0],'sim_time_s':now[0]},
            source_id='sim', source_boot_id='boot')
    def pump(predicate=lambda: not scan.active, timeout=4.):
        deadline = time.monotonic()+timeout
        while not predicate() and time.monotonic() < deadline:
            feedback()
            scan.tick()
            time.sleep(.002)
        assert predicate(), scan.status()
    feedback()
    yield NS(scan=scan, c=c, service=s, state=state, host=host, sim=sim, now=now, sent=sent,
        released=released, frames=frames, feedback=feedback, pump=pump, camera=Camera, engine=Engine)
    scan.close()


def test_worker_acquires_after_settling_and_only_tick_sends_motion(rig):
    tick_thread = threading.get_ident()
    rig.scan.start(max_views=2)
    rig.pump()
    rig.scan.tick()
    status = rig.scan.status()
    assert status['phase'] == 'completed' and status['accepted_views'] == 2
    assert len(rig.frames) == 2 and rig.sent
    assert {row[2] for row in rig.sent} == {tick_thread}
    assert all(row[3]['source'] == 'object_scan' for row in rig.sent)
    assert rig.released == [('sim', 'boot', 'lease')]
    assert not status['geometry_complete_claimed']


def test_mobile_scan_reanchors_after_commanded_motion_and_uses_capture_base(rig):
    base=np.eye(4);moved=threading.Event();cancelled=[];bases=[]
    rig.service._ik_context_for_host=lambda host:{'base_world_T':base.copy()}
    class Mobility:
        last_q=np.zeros(4)
        last_send=rig.now[0]
        steps=0
        measurements=0
        walking=False
        def paired_feedback(self,source):
            assert source==('sim','boot')
            return rig.scan._feedback, dict(velocity=rig.host.go2_vel,angular=np.zeros(3)), base.copy()
        def tick(self):
            self.last_send=rig.now[0]
            if self.walking:
                self.steps+=1
                base[0,3]=.04*self.steps
                if self.steps==3:
                    self.walking=False;rig.host.go2_vel=(0.,0.,0.);moved.set()
        def settle(self,goal,*,cancelled):return rig.scan._feedback['wall']
        def measurement(self,frame):
            from elesim_pilot.reconstruction.contracts import Measurement
            from elesim_pilot.reconstruction.pipeline import ObservationPending
            from elesim_pilot.vision.partial_cloud import SensorObservation
            self.measurements+=1
            if self.measurements==1:raise ObservationPending('capture-time base feedback unavailable')
            sensor=SensorObservation(frame.color_bgr,frame.depth_raw,frame.depth_scale,frame.intrinsics,
                frame.seq,frame.ts,frame.source_id,frame.source_boot_id,frame.calibration_id,tuple(frame.arm_q))
            return Measurement(sensor,base_world_transform=base.copy()).validated()
        def observe_scene(self,measurement,pose):pass
        def relocate(self,choice,*,cancelled):
            self.walking=True;rig.host.go2_vel=(.08,0.,0.)
            assert moved.wait(2.)
            return self.last_q.copy()
        def cancel(self,reason):cancelled.append(reason);rig.host.go2_vel=(0.,0.,0.)
    class Engine:
        def run(self,acquire,start,task,output,**kwargs):
            for index in range(2):
                if index:kwargs['relocate'](dict(q=start,base_pose=[.12,0.,0.]))
                sample=acquire(start,dict(accepted=True));bases.append(sample.base_world_transform)
            return None,dict(accepted_views=2,stop_reason='task_observation_ready',
                views=[dict(q=start.tolist()),dict(q=start.tolist())])
    rig.scan.engine_factory=lambda *_:Engine()
    mobility=Mobility()
    rig.scan.start(max_views=2,view_policy='see',mobility=mobility,retain_lease=True)
    rig.pump();rig.scan.tick()
    assert rig.scan.status()['phase']=='completed'
    assert [value[0,3] for value in bases]==pytest.approx([0.,.12])
    assert rig.scan._base[0,3]==pytest.approx(.12)
    assert rig.scan.status()['return_q_path']==[mobility.last_q.tolist()]
    assert mobility.steps==3 and cancelled==['scan finished']
    assert mobility.measurements==3
    assert rig.released==[] and rig.sent==[]


def test_mobile_tick_authority_does_not_allow_captures_while_walking(rig):
    rig.host.go2_vel=(.08,0.,0.)
    assert rig.scan._checked_feedback(stationary=False)
    with pytest.raises(RuntimeError,match='stationary'):
        rig.scan._checked_feedback()


def test_mobile_scan_uses_fresh_coherent_pair_when_latest_arm_arrives_first(rig):
    from elesim_pilot.mobile_manipulation.feedback import Feedback
    from elesim_pilot.mobile_manipulation.runtime import SimPorts

    source=('sim','boot')
    ports=SimPorts.__new__(SimPorts)
    ports.feedback=Feedback(lambda:rig.now[0])
    measured_base=np.eye(4)
    measured_base[0,3]=.12
    rig.service._go2_arm_mount=NS(arm_base_world_transform=lambda *args:measured_base)
    ports.service=rig.service
    rig.host.go2_base_pos=[.12,0,0]
    rig.host.go2_base_rpy=[0,0,0]
    rig.host.go2_base_timestamp_s=1010.
    ports.feedback.accept(dict(go2_base_pos=[.12,0,0],go2_base_rpy=[0,0,0],
                               go2_base_timestamp_s=1010.),source)
    def arm(stamp,mono,q):
        payload=dict(q_source='simulated',q=q,measurement_time_s=stamp,
                     measurement_monotonic_s=mono,sim_time_s=mono)
        ports.feedback.accept(payload,source)
        rig.scan.accept_telemetry(payload,source_id=source[0],source_boot_id=source[1])
    arm(1010.,10.,[0,0,0,0])
    rig.now[0]+=.25
    arm(1010.25,10.25,[-.01,0,0,0])
    with pytest.raises(RuntimeError,match='fresh measured Sim base pose'):
        rig.scan._checked_feedback()
    assert rig.scan.status(paired_feedback=ports.scan_feedback)['can_start']
    feedback,base,_=rig.scan._checked_feedback(paired_feedback=ports.scan_feedback)
    np.testing.assert_array_equal(feedback['q'],np.zeros(4))
    np.testing.assert_array_equal(base,measured_base)
    rig.now[0]+=.26
    with pytest.raises(RuntimeError,match='stale arm/base feedback'):
        rig.scan._checked_feedback(paired_feedback=ports.scan_feedback)
    ports.feedback.accept(dict(go2_base_pos=[0,0,0],go2_base_rpy=[0,0,0],
                               go2_base_timestamp_s=1010.5),('sim','different-boot'))
    with pytest.raises(RuntimeError,match='missing source-matched'):
        rig.scan._checked_feedback(paired_feedback=ports.scan_feedback)


def test_failed_mobile_stop_still_attempts_route_cleanup(rig):
    def failed(reason):raise RuntimeError('stop transport failed')
    rig.scan._mobility=NS(cancel=failed)
    rig.scan._route=rig.scan.route();rig.scan._release_pending=True
    rig.scan.tick()
    assert rig.released==[('sim','boot','lease')]
    assert 'stop transport failed' in rig.scan.status()['reason']


def test_capture_drift_budget_stops_motion_without_admitting_a_new_view(rig):
    from elesim_pilot.reconstruction.scan import AcquisitionLimit
    rig.scan.start(max_views=2,finish_drift_bounds=(.003,np.deg2rad(.5)))
    changed=np.eye(4);changed[0,3]=.0021
    rig.scan._check_capture_base(changed)
    assert rig.scan._capture_finish_reason=='base_pose_budget_reached'
    with pytest.raises(AcquisitionLimit,match='base_pose_budget'):
        rig.scan._move_and_wait(np.zeros(4),{'accepted':True},rig.scan._generation,lambda:False)
    assert not rig.frames and not rig.sent


def test_large_base_jump_is_still_a_failure_in_partial_finalization_mode(rig):
    rig.scan.start(max_views=2,finish_drift_bounds=(.003,np.deg2rad(.5)))
    changed=np.eye(4);changed[0,3]=.004
    with pytest.raises(RuntimeError,match='base moved'):
        rig.scan._check_capture_base(changed)
    assert rig.scan._capture_finish_reason==''


def test_robot_target_never_starts_or_sends_scan_motion(rig):
    rig.c.endpoints[0]['role'] = 'robot'
    with pytest.raises(RuntimeError, match='Robot is unsupported'):
        rig.scan.start()
    assert not rig.sent


def test_invalid_tracking_bound_does_not_leave_a_started_session(rig):
    with pytest.raises(ValueError, match='tracking uncertainty'):
        rig.scan.start(tracking_uncertainty=[.001, float('nan'), .015, .015])
    assert not rig.scan.active
    assert rig.scan._worker is None
    assert not rig.sent


@pytest.mark.parametrize('change, message', [
    (lambda r: setattr(r.host, 'torque_enabled', False), 'torque ON'),
    (lambda r: setattr(r.host, 'claw_closed', True), 'open claws'),
    (lambda r: setattr(r.sim, 'paused', True), 'resume'),
    (lambda r: r.now.__setitem__(0, r.now[0]+1.), 'fresh Sim joint'),
])
def test_preflight_failure_never_moves(rig, change, message):
    change(rig)
    with pytest.raises(RuntimeError, match=message):
        rig.scan.start()
    assert not rig.sent


@pytest.mark.parametrize('change, message', [
    (lambda r: setattr(r.c, 'lease_id', 'new-lease'), 'boot/lease'),
    (lambda r: r.c.endpoints[0].update(instance_id='new-boot'), 'fresh Sim joint'),
    (lambda r: setattr(r.sim, 'epoch', 2), 'epoch'),
    (lambda r: setattr(r.sim, 'paused', True), 'resume'),
])
def test_target_session_change_stops_before_another_command(rig, change, message):
    rig.scan.start()
    rig.pump(lambda: bool(rig.sent))
    count = len(rig.sent)
    assert {row[1] for row in rig.sent} == {('sim', 'boot', 'lease')}
    rig.feedback()  # The next tick is due to send unless ownership or status blocks it.
    change(rig)
    rig.scan.tick()
    assert rig.scan.status()['phase'] == 'failed'
    assert message in rig.scan.status()['reason']
    assert len(rig.sent) == count
    assert rig.released == [('sim', 'boot', 'lease')]


def test_cancel_releases_original_route_and_prevents_late_worker_completion(rig):
    rig.scan.start()
    rig.scan.cancel()
    worker = rig.scan._worker
    worker.join(timeout=1.)
    assert not worker.is_alive()
    assert rig.scan.status()['phase'] == 'cancelled'
    assert rig.released == [('sim', 'boot', 'lease')]
    before = len(rig.sent)
    rig.feedback()
    rig.scan.tick()
    assert len(rig.sent) == before


def test_repeated_feedback_does_not_count_as_three_settled_samples(rig):
    rig.scan.start()
    deadline = time.monotonic()+1.
    while rig.scan._motion is None and time.monotonic() < deadline:
        time.sleep(.002)
    assert rig.scan._motion is not None
    for _ in range(5):
        rig.now[0] += .05
        rig.scan.tick()  # No new source-monotonic sample.
    # Wall time alone cannot finish a motion when the Sim clock is frozen.
    motion = rig.scan._motion
    assert motion['stable'] == 0
    assert not rig.frames

    # Once the commanded pose is reached, hold the first measurement over two ticks.
    rig.pump(lambda: motion['stable'] >= 1)
    for _ in range(2):
        rig.now[0] += .05
        rig.scan.tick()
        assert motion['stable'] == 1, "reused Sim measurement counted toward scan settling"
    assert motion['settled_wall'] is None and not rig.frames
    for count in (2, 3):
        rig.feedback()
        rig.scan.tick()
        assert motion['stable'] == count
        assert (motion['settled_wall'] is not None) == (count == 3)


def test_manual_and_competing_workflows_are_blocked_until_cancelled(rig):
    rig.scan.start()
    assert not rig.scan.allow_motion({'command': 'target'})
    with pytest.raises(RuntimeError, match='cancel it'):
        rig.scan.guard_operator('service_call', 'start_wrap_grasp')
    rig.scan.guard_operator('service_call', 'reset_simulation')
    assert rig.scan.status()['phase'] == 'cancelled'


def test_control_stall_fails_without_skipping_or_bursting_waypoints(rig):
    rig.scan.start()
    rig.now[0] += .7
    rig.feedback()
    rig.scan.tick()
    assert rig.scan.status()['phase'] == 'failed'
    assert 'tick stalled' in rig.scan.status()['reason']
    assert not rig.sent


def test_async_cancellation_between_preflight_and_send_blocks_that_tick(rig):
    rig.scan.start()
    rig.pump(lambda: rig.scan._motion is not None and rig.scan._motion['goal'][0] < 0.)
    assert rig.scan._last_q[0] == 0.
    checked_feedback = rig.scan._checked_feedback
    def cancel_after_feedback():
        values = checked_feedback()
        rig.scan.request_cancel('simulation paused during tick')
        return values
    rig.scan._checked_feedback = cancel_after_feedback
    rig.feedback()
    before = len(rig.sent)
    rig.scan.tick()
    assert len(rig.sent) == before
    assert rig.scan.status()['phase'] == 'cancelled'
    assert rig.released == [('sim', 'boot', 'lease')]


def test_camera_calibration_change_fails_the_session(rig):
    original = rig.camera.capture
    def changed(camera, **kw):
        frame = original(camera, **kw)
        if camera.sequence > 1:
            frame.calibration_id = 'changed'
        return frame
    rig.camera.capture = changed
    rig.scan.start()
    rig.pump()
    assert rig.scan.status()['phase'] == 'failed'
    assert 'calibration changed' in rig.scan.status()['reason']


@pytest.mark.parametrize('cause',['empty','invalid_sample'])
def test_scan_retries_missing_frames_and_preserves_a_decoder_failure(rig,cause):
    from elesim_pilot.vision.perception.sim_rendered_camera import SimCameraTimeout
    from elesim_protocol import DdsTransportError
    original=rig.camera.capture;attempts=[]
    def capture(camera,**kwargs):
        attempts.append(1)
        if cause=='invalid_sample':
            raise DdsTransportError('invalid encoded RGB-D sample: damaged metadata')
        if len(attempts)==1:
            raise SimCameraTimeout('no DDS RGB-D sample received')
        return original(camera,**kwargs)
    rig.camera.capture=capture
    rig.scan.start(max_views=2);rig.pump()
    status=rig.scan.status()
    if cause=='empty':
        assert status['phase']=='completed' and status['accepted_views']==2
        assert len(attempts)==3
    else:
        assert status['phase']=='failed' and 'damaged metadata' in status['reason']
        assert len(attempts)==1 and not rig.frames


def test_stale_camera_frame_is_skipped_until_post_settle_capture(rig):
    original = rig.camera.capture
    def stale(camera, **kw):
        frame = original(camera, **kw)
        if camera.sequence == 1:
            frame.ts = 1.
        return frame
    rig.camera.capture = stale
    rig.scan.start()
    rig.pump()
    assert rig.scan.status()['phase'] == 'completed'
    assert len(rig.frames) == 3


def test_scan_never_sends_a_view_outside_an_operating_cap(rig):
    rig.c.mapping = replace(rig.c.mapping, linear_u_limit=0.)
    rig.scan.start()
    rig.pump()
    assert rig.scan.status()['phase'] == 'failed'
    assert 'operating bounds' in rig.scan.status()['reason']
    assert rig.sent and all(q[0] == 0. for q, *_ in rig.sent)


def test_completed_status_merges_progress_with_final_report(rig):
    class Engine:
        def run(self,*args,**kwargs):
            result,report = rig.engine().run(*args,**kwargs)
            kwargs['progress'](dict(stage='reconstructing',accepted_views=2,observed_points=25,
                coverage={'fraction':.1},stop_reason='view_budget'))
            report.update(observed_points=30,coverage={'fraction':.25})
            return result,report
    rig.scan.engine_factory = lambda *_args:Engine()
    rig.scan.start(max_views=2)
    rig.pump()
    rig.scan.tick()
    status = rig.scan.status()
    assert status['phase'] == 'completed' and not status['active']
    assert status['accepted_views'] == 2 and status['observed_points'] == 30
    assert status['coverage'] == {'fraction':.25}
    assert status['stop_reason'] == 'view_budget'


def test_short_observation_finishes_child_without_a_scene_and_can_be_retried(rig):
    class ShortObservation:
        def run(self, *_args, **kwargs):
            return None, dict(phase='observation_incomplete', accepted_views=1, required_fused_views=2,
                              stop_reason='no_safe_distinct_view', predicted_points=0)
    rig.scan.engine_factory = lambda *_: ShortObservation()
    jobs = []
    for _ in range(2):
        jobs.append(rig.scan.start(max_views=2, minimum_fused_views=2, retain_lease=True)['job_id'])
        rig.pump(lambda: not rig.scan.active and not rig.scan.finalizing)
        status = rig.scan.status()
        assert status['phase'] == 'observation_incomplete' and not status['active']
        assert status['required_fused_views'] == 2 and status['predicted_points'] == 0
        assert 'scene_manifest' not in status and 'scene_reference' not in status
    assert len(set(jobs)) == 2 and rig.released == []


def test_repeated_calibration_captures_do_not_restart_the_same_motion(rig):
    settled = []
    original = rig.scan._move_and_wait
    def settle(*args):
        settled.append(np.array(args[0]))
        return original(*args)
    rig.scan._move_and_wait = settle
    class Engine:
        def run(self, acquire, start, *args, **kwargs):
            first = [acquire(start, {'accepted': True}) for _ in range(3)]
            assert len({sample.sensor.seq for sample in first}) == 3
            acquire(start+[-.001, 0., 0., 0.], {'accepted': True})
            return None, {'accepted_views': 2, 'stop_reason': 'view_budget'}
    rig.scan.engine_factory = lambda *_args: Engine()
    rig.scan.start()
    rig.pump()
    assert rig.scan.status()['phase'] == 'completed'
    np.testing.assert_allclose(settled, [[0., 0., 0., 0.], [-.001, 0., 0., 0.]])


def test_close_keeps_a_pending_worker_owned_until_cleanup_finishes(rig):
    release = threading.Event()
    worker = threading.Thread(target=release.wait)
    rig.scan._worker = worker
    worker.start()
    try:
        with pytest.raises(TimeoutError, match='scan worker'):
            rig.scan.close(timeout_s=.001)
        assert rig.scan._worker is worker and worker.is_alive()
    finally:
        release.set()
        rig.scan.close()
    assert not worker.is_alive()


@pytest.mark.parametrize('clock_offset_s', [-.99, .5])
def test_cached_settle_requires_a_current_camera_timestamp(rig, clock_offset_s):
    accepted = []
    original = rig.camera.capture
    def capture(camera, **kwargs):
        frame = original(camera, **kwargs)
        if camera.sequence == 2:
            frame.ts = 1000.+rig.now[0]+clock_offset_s
        return frame
    rig.camera.capture = capture
    class Engine:
        def run(self, acquire, start, *args, **kwargs):
            accepted.append(acquire(start, {'accepted': True}))
            # Let the control pump advance one second with live ticks. A jump
            # from the worker races the separate 500 ms control-deadman guard.
            next_capture = rig.now[0]+1.
            while rig.now[0] < next_capture:
                if kwargs['cancelled']():
                    raise PipelineCancelled('cancelled while waiting for test source time')
                time.sleep(.001)
            accepted.append(acquire(start, {'accepted': True}))
            return None, {'accepted_views': 2, 'stop_reason': 'view_budget'}
    rig.scan.engine_factory = lambda *_args: Engine()
    rig.scan.start()
    rig.pump()
    assert rig.scan.status()['phase'] == 'completed'
    assert [sample.sensor.seq for sample in accepted] == [1, 3]


def test_borrowed_camera_remains_owned_by_mobile_task(rig):
    camera = rig.camera()
    events = []
    camera.start = lambda: events.append('start')
    camera.stop = lambda: events.append('stop')
    rig.scan.start(max_views=2, shared_camera=camera)
    rig.pump()
    rig.scan.tick()
    assert rig.scan.status()['phase'] == 'completed'
    assert camera.sequence == 2 and events == []


def test_completion_reuse_requires_matching_verified_model_and_live_worker(rig):
    released = []
    def model(key, live):
        impl = NS(can_reuse=lambda other: live,close=lambda: released.append(key))
        return NS(implementation=impl, provenance={'hash':key})
    old = model('same',True)
    rig.scan._completion = old
    pipeline = NS(models={'completion':model('same',False)})
    rig.scan._reuse_completion(pipeline)
    assert pipeline.models['completion'] is old and rig.scan._completion is None
    rig.scan._completion = old
    different = model('changed',True)
    pipeline.models['completion'] = different
    rig.scan._reuse_completion(pipeline)
    assert pipeline.models['completion'] is different
    assert released == ['same','same']


def test_frozen_scene_handoff_does_not_overwrite_home_cancel_or_keepalive(rig):
    scan = rig.scan
    motion = NS(request=None, error=None)
    scan._retain_lease = True
    scan._mobility = motion
    scan._job_id = 'fused'
    scan._progress['accepted_views'] = 2
    scan._phase = 'observed'
    scan._started = rig.now[0]
    assert not scan.handoff_fused_arm('fused', motion)
    scan._frozen = True
    assert not scan.handoff_fused_arm('stale', motion)
    motion.request = {'moving': True}
    assert not scan.handoff_fused_arm('fused', motion)
    motion.request = None
    assert scan.handoff_fused_arm('fused', motion)
    assert not scan.handoff_fused_arm('fused', motion)
    rig.c.clear_pending_motion = lambda: pytest.fail('cleared timed Home')
    scan.tick()
    scan.request_cancel('operator')
    scan.tick()
    assert not scan.active and not scan.finalizing
    assert not rig.sent and not rig.released


def test_general_scan_uses_new_measured_pose_after_drift(rig):
    base = np.eye(4)
    rig.service._ik_context_for_host = lambda host: {'base_world_T': base.copy()}
    poses = []

    class Engine:
        def run(self, acquire, start, task, output, **kwargs):
            for offset in (0., .05):
                base[0, 3] = offset
                frame = acquire(start, dict(accepted=True))
                poses.append(frame.base_world_transform[0, 3])
            return None, dict(accepted_views=2, stop_reason='view_budget')

    rig.scan.engine_factory = lambda *_: Engine()
    rig.scan.start(max_views=2, general_object=True)
    rig.pump()
    rig.scan.tick()
    assert rig.scan.status()['phase'] == 'completed', rig.scan.status()
    np.testing.assert_allclose(poses, [0., .05])
