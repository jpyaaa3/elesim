"""Exercise a passive Pilot mapping workflow without any motion port."""
from dataclasses import replace
import json
from queue import Empty, Queue
from threading import Event
import time

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.gravity import GravityPairing, leveled_from_initial
from elesim_pilot.slam.recording import Observation, read_recording
from elesim_pilot.slam.session import Route, SlamSession
from elesim_pilot.slam.tracker import Tracker
from elesim_protocol.environment_artifact import EnvironmentArtifact


class Wrist:
    digest = 'wrist'

    def __call__(self, q):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec([q[1], 0, 0]).as_matrix()
        return T


class Source:
    metadata = dict(source='camera', boot='one', calibration='wrist', baseline_m=None, T_BL=None)
    diagnostics = dict(rejected=0, gaps=0)
    camera_calibration = 'pair'

    def __init__(self):
        self.closed = Event()
        self.frames = Queue(maxsize=10)

    def start(self):
        pass

    def read(self, timeout_s):
        try:
            return self.frames.get(timeout=timeout_s)
        except Empty:
            return None

    def close(self):
        self.closed.set()


def observation(seq):
    texture = np.random.default_rng(0).integers(0, 256, (144, 192, 3), np.uint8)
    image = cv2.GaussianBlur(texture, (3, 3), .7)
    return Observation(seq, 10.+seq*.1, np.zeros(4), image,
                       np.array([[160., 0., 96.], [0., 160., 72.], [0., 0., 1.]]),
                       depth_m=np.ones(image.shape[:2], np.float32))


def wait(session, criterion, timeout=5.):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        status = session.status()
        if criterion(status):
            return status
        if status['phase'] == 'failed':
            pytest.fail(status.get('reason'))
        time.sleep(.01)
    pytest.fail(str({k: v for k, v in session.status().items() if k not in ('points', 'path')}))


def test_passive_camera_workflow_reintegrates_and_publishes_digest(tmp_path):
    source = Source()
    session = SlamSession(tmp_path, Wrist())
    with pytest.raises(RuntimeError):
        session.start('rgbd')
    session.bind(Route('camera', 'one', 'sim', ('rgbd',), lambda mode: source))
    with pytest.raises(RuntimeError):
        session.start('lidar')
    session.start('rgbd')
    with pytest.raises(RuntimeError):
        session.export(0., 0., .3, 0.)
    source.frames.put(observation(1))
    one = wait(session, lambda s: s['frames'] == 1)
    assert len(one['points']) in range(1, 769) and one['level'] == 'unverified'
    assert one['support_options'] == [1, 3] and one['min_scans'] == 1
    assert one['usable_depth_fraction'] == 1.
    assert one['tracking_hz'] == 1 and one['recorded_bytes'] > 0
    assert 'accepted_loops' not in one and 'scan_points' not in one
    resumed_reader = Event()
    source.discard_pending = lambda: resumed_reader.set() if session.status()['phase'] == 'lost' else None
    session.pause()
    assert session.status()['phase'] == 'paused'
    session.resume()
    assert resumed_reader.wait(2.)
    source.frames.put(replace(observation(2), depth_m=None))
    lost = wait(session, lambda s: s['dropped'] == 1 and s['phase'] == 'lost')
    assert lost['usable_depth_fraction'] is None
    source.frames.put(observation(3))
    resumed = wait(session, lambda s: s['frames'] == 2 and s['phase'] == 'tracking')
    assert resumed['usable_depth_fraction'] == 1.
    session.finish()
    final = wait(session, lambda s: s['phase'] == 'ready')
    assert final['revision'] == 3 and len(final['path']) == 2
    assert 'tracking_hz' not in final and final['accepted_loops'] == 0
    assert final['recorded_bytes'] == sum(p.stat().st_size for p in tmp_path.glob('slam-*/sensors/*'))
    assert source.closed.is_set()
    with pytest.raises(ValueError):
        session.export(float('nan'), 0., 0., 0.)
    session.export(1., 2., .32, 90.)
    out = wait(session, lambda s: s['phase'] == 'exported', timeout=12.)
    assert (out['source'], out['boot']) == ('camera', 'one')
    path = tmp_path / out['scene_reference']
    assert EnvironmentArtifact.load(path).revision == out['scene_revision']
    session.bind(None)
    assert session.status()['phase'] == 'idle' and 'scene_revision' not in session.status()
    assert session.status().get('usable_depth_fraction') is None
    assert session.status().get('min_scans') is None
    assert path.is_file()


@pytest.mark.parametrize("invalid", [True, 0, 2, 4, 3., "3", None])
def test_unsupported_map_support_rejected_before_open(tmp_path, invalid):
    session = SlamSession(tmp_path, Wrist())
    session.bind(Route('camera', 'one', 'sim', ('rgbd',), lambda mode: pytest.fail('opened')))
    with pytest.raises(ValueError, match='1 or 3'):
        session.start('rgbd', min_scans=invalid)
    assert session.status()['phase'] == 'idle' and not list(tmp_path.iterdir())


@pytest.mark.parametrize("count", [2, 3])
def test_three_capture_filter_only_applies_to_final_map(tmp_path, count):
    source = Source()
    session = SlamSession(tmp_path, Wrist())
    session.bind(Route('camera', 'one', 'sim', ('rgbd',), lambda mode: source))
    try:
        session.start('rgbd', min_scans=3)
        first = observation(1)
        first.depth_m[:48] = 2.
        source.frames.put(first)
        preview = wait(session, lambda s: s['frames'] == 1)
        assert preview['min_scans'] == 3 and any(p[2] == 2. for p in preview['points'])
        for i in range(2, count+1):
            source.frames.put(observation(i))
        wait(session, lambda s: s['frames'] == count)
        session.finish()
        final = wait(session, lambda s: s['phase'] in ('failed', 'ready'))
        root, = tmp_path.iterdir()
        assert final['min_scans'] == json.loads((root/'camera.json').read_text())['min_scans'] == 3
        assert read_recording(root/'sensors')[0]['count'] == count
        if count == 2:
            assert final['phase'] == 'failed' and 'support' in final['reason']
            assert not (root/'map').exists()
        else:
            assert final['phase'] == 'ready'
            assert json.loads((root/'map/report.json').read_text())['min_scans'] == 3
            with np.load(root/'map/estimate.npz', allow_pickle=False) as result:
                np.testing.assert_array_equal(result['seq'], [1, 2, 3])
                assert len(result['points']) > 0
                np.testing.assert_allclose(result['points'][:, 2], 1., atol=1e-4)
    finally:
        session.close()


@pytest.mark.parametrize("mode", ["rgbd", "stereo"])
def test_depth_fraction_uses_selected_range_channel_and_inclusive_bounds(tmp_path, monkeypatch, mode):
    source = Source()
    source.metadata = dict(source.metadata, baseline_m=.063)
    session = SlamSession(tmp_path, Wrist())
    session.bind(Route('camera', 'one', 'sim', (mode,), lambda selected: source))
    frame = observation(1)
    stripes = np.array([0., .11, .12, 1., 10., 10.1], np.float32)
    depth = np.tile(stripes, (144, 32))
    if mode == 'stereo':
        # The RGB-D channel is fully valid, but only half of the stereo
        # estimates fall inside the supported optical-depth range.
        monkeypatch.setattr('elesim_pilot.slam.tracker.stereo_depth', lambda *a: depth)
        frame = replace(frame, right_bgr=frame.bgr.copy())
    else:
        frame = replace(frame, depth_m=depth)
    try:
        session.start(mode)
        source.frames.put(frame)
        status = wait(session, lambda s: s['frames'] == 1)
        assert status['usable_depth_fraction'] == .5
    finally:
        session.close()


def test_finish_while_an_empty_read_times_out_does_not_return_to_lost(tmp_path, monkeypatch):
    from types import SimpleNamespace

    session = SlamSession(tmp_path, Wrist())
    session._view.update(phase="tracking")
    times = iter((0., 1.1, 1.2))
    monkeypatch.setattr("elesim_pilot.slam.session.time", SimpleNamespace(monotonic=times.__next__))

    def read(timeout_s):
        session.finish()

    source = SimpleNamespace(read=read, diagnostics={})
    assert list(session._pending(source, None)) == []
    assert session._view["phase"] == "optimizing"


def test_reads_interrupted_by_pause_resume_or_finish_do_not_enter_recording(tmp_path):
    session = SlamSession(tmp_path, Wrist())
    session._view.update(phase="tracking")
    source = Source()
    reads = iter((1, 2, 3))
    queued = iter((observation(4), None))

    def read(timeout_s):
        seq = next(reads)
        if seq == 1:
            session.pause()
            session.resume()
        if seq == 3:
            session.finish()
        return observation(seq)

    source.read = read
    source.drain = lambda: next(queued)
    assert [frame.seq for _, frame in session._pending(source, None)] == [2, 4]
    assert session.status()["phase"] == "optimizing"


class _ExportFailure:
    def build(self):
        raise ValueError("injected export failure")


class _SlowExport:
    def __init__(self, started):
        self.started = started

    def build(self):
        self.started.set()
        time.sleep(10.)


def test_spawned_export_forwards_failures_and_reaps_cancelled_job():
    import multiprocessing
    from elesim_pilot.slam.export_worker import run_export

    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(RuntimeError, match="injected export failure"):
        run_export(_ExportFailure(), Event())
    started = multiprocessing.get_context("spawn").Event()
    with pytest.raises(RuntimeError, match="cancelled"):
        run_export(_SlowExport(started), started)
    assert started.is_set()
    assert not [child for child in multiprocessing.active_children()
                if child.name == 'slam-export' and child.pid not in before]


def test_capture_gap_rejects_identical_scene_and_preserves_previous_segment(tmp_path):
    source = Source()
    session = SlamSession(tmp_path, Wrist())
    session.bind(Route('camera', 'one', 'sim', ('rgbd',), lambda mode: source))
    try:
        session.start('rgbd')
        # Sensor clock, independent of wall-clock delays in the test queue.
        for seq, stamp in enumerate([10., 11., 12.001, 12.1]):
            source.frames.put(replace(observation(seq), stamp=stamp))
        lost = wait(session, lambda s: s['dropped'] == 2)
        assert lost['phase'] == 'lost' and 'capture gap' in lost['reason']
        assert lost['frames'] == lost['revision'] == 2
        assert lost['usable_depth_fraction'] is None
        session.finish()
        wait(session, lambda s: s['phase'] == 'ready')
        root, = tmp_path.iterdir()
        assert read_recording(root/'sensors')[0]['count'] == 4
        with np.load(root/'map/estimate.npz', allow_pickle=False) as estimate:
            np.testing.assert_array_equal(estimate['seq'], [0, 1])
        assert json.loads((root/'map/report.json').read_text())['tracked'] == 2
    finally:
        session.close()


def test_cancel_and_reboot_fence_old_worker(tmp_path):
    source = Source()
    session = SlamSession(tmp_path, Wrist())
    session.bind(Route('camera', 'one', 'robot', ('rgbd',), lambda mode: source))
    session.start('rgbd')
    source.frames.put(observation(1))
    session.bind(Route('camera', 'two', 'robot', ('rgbd',), lambda mode: source))
    assert source.closed.wait(2)
    current = wait(session, lambda s: s['modes'] == ['rgbd'])
    assert (current['phase'], current['frames'], current['boot']) == ('idle', 0, 'two')
    session.start('rgbd')
    source.frames.put(observation(2))
    status = wait(session, lambda s: s['phase'] == 'failed')
    assert 'boot' in status['reason']


def test_stationary_camera_up_reaches_the_recording_only_on_exact_match(tmp_path):
    source = Source()
    session = SlamSession(tmp_path, Wrist())
    session.bind(Route('camera', 'one', 'robot', ('rgbd',), lambda mode: source))
    session.start('rgbd')
    for i in (1, 2):
        frame = observation(i)
        session.accept_telemetry(dict(slam_gravity=dict(seq=i, stamp=frame.stamp, up_optical=[0, 0, 1],
            calibration_id='wrong' if i == 1 else 'pair')), source_id='camera', source_boot_id='one')
        source.frames.put(frame)
    wait(session, lambda s: s['frames'] == 2 and s['level'] == 'gravity')
    session.finish()
    wait(session, lambda s: s['phase'] == 'ready')
    meta, frames = read_recording(next(tmp_path.iterdir())/'sensors')
    assert meta['schema_version'] == 2
    first, second = frames
    assert first.up_body is None
    np.testing.assert_array_equal(second.up_body, [0., 0., 1.])


def test_delayed_optical_up_uses_exposure_wrist_and_exact_boot():
    pairing = GravityPairing('camera', 'one')
    frame = observation(1)
    mount = Wrist()([0., np.pi/2, 0., 0.])
    assert not pairing.associate(frame, 'pair', mount)
    data = dict(slam_gravity=dict(seq=1, stamp=frame.stamp, up_optical=[0., 1., 0.], calibration_id='pair'))
    pairing.accept(data, source_id='camera', source_boot_id='other')
    assert not pairing.associate(observation(2), 'pair', np.eye(4))
    pairing.accept(data, source_id='camera', source_boot_id='one')
    (seq, up), = pairing.associate(observation(3), 'pair', np.eye(4))
    assert seq == 1
    np.testing.assert_allclose(up, [0., 0., 1.], atol=1e-8)


def test_late_level_does_not_change_yaw_gauge_or_flatten_the_robot():
    attitude = Rotation.from_euler('xyz', [8, -5, 94], degrees=True).as_matrix()
    upright = leveled_from_initial(attitude[2])
    np.testing.assert_allclose(upright[:3, :3], Rotation.from_euler(
        'xyz', [8, -5, 0], degrees=True).as_matrix(), atol=1e-10)
    with pytest.raises(ValueError):
        leveled_from_initial([1, 0, 0])
    tracker = Tracker(Wrist(), Source.metadata, 'rgbd')
    tracker.push(observation(0))
    tracker.push(replace(observation(1), up_body=attitude[2]))
    tracker.push(replace(observation(2), up_body=-attitude[2]))
    assert tracker.rejected_up == 1
    np.testing.assert_allclose(tracker.optimized(), np.repeat(upright[None], 3, axis=0), atol=1e-5)


def test_featureless_floor_does_not_invent_yaw_or_fuse_new_poses():
    tracker = Tracker(Wrist(), Source.metadata, 'rgbd')
    frame = observation(0)
    frame.bgr[:] = 48
    tracker.push(frame)
    lost = replace(frame, seq=1, stamp=11., up_body=np.array([0., 0., 1.]))
    assert tracker.push(lost) is None
    assert tracker.state == 'lost' and len(tracker.poses) == 1 and not tracker.edges


def _scan(seq, *, flat=False):
    xyz = np.random.default_rng(7).uniform(-1., 1., (1800, 3)).astype(np.float32)
    axis = np.zeros(len(xyz), dtype=int) if flat else np.arange(len(xyz)) % 3
    xyz[np.arange(len(xyz)), axis] = 1.
    return Observation(seq, 10.+seq*.1, lidar=xyz, deskewed=True)


@pytest.fixture
def choice(tmp_path, monkeypatch):
    monkeypatch.setattr('elesim_pilot.slam.session._PROBE_SECONDS', .6)
    session = SlamSession(tmp_path, Wrist())
    laser, camera = Source(), Source()
    laser.metadata = dict(laser.metadata, T_BL=np.eye(4), lidar_calibration='laser')
    opened = []

    def op(mode):
        opened.append(mode)
        if mode == 'rgbd':
            assert laser.closed.is_set()
            return camera
        assert mode == 'lidar'
        return laser

    session.bind(Route('camera', 'one', 'sim', ('lidar', 'rgbd'), op))
    assert session.status()['modes'] == ['auto', 'lidar', 'rgbd']
    yield session, laser, camera, opened
    session.close()


def test_lidar_photos_only_report_measured_skew_and_expire_on_next_scan(choice):
    session, laser, _, _ = choice
    session.start("lidar")
    first, photo = _scan(1), observation(1)
    laser.frames.put(replace(first, lidar_stamp=first.stamp, q=photo.q, K=photo.K, bgr=photo.bgr,
                             image_seq=photo.seq, image_stamp=photo.stamp - .004))
    status = wait(session, lambda s: s['frames'] == 1)
    assert status['scan_points'] == 1800 and status['pair_skew_ms'] == pytest.approx(4.)
    laser.frames.put(_scan(2))
    status = wait(session, lambda s: s['frames'] == 2)
    assert status['pair_skew_ms'] is None and not status['rgb_available']


def test_auto_requires_real_constraint_and_never_changes_a_running_map(choice, tmp_path):
    session, laser, _, opened = choice
    laser.frames.put(_scan(1))
    session.start('auto')
    wait(session, lambda s: laser.frames.empty())
    assert session.status()['frames'] == 0 and not list(tmp_path.iterdir())
    laser.frames.put(_scan(2))
    active = wait(session, lambda s: s['frames'] == 2)
    assert active['requested_mode'] == 'auto' and active['mode'] == 'lidar'
    assert active['missing_rgb'] == 2 and active['rgb_frames'] == 0
    assert len(active['path']) == 2 and active['points']
    wait(session, lambda s: s['phase'] == 'lost')
    assert opened == ['lidar'] and session.status()['frames'] == 2
    laser.frames.put(_scan(3))
    wait(session, lambda s: s['frames'] == 3)
    session.finish()
    final = wait(session, lambda s: s['phase'] == 'ready')
    root, = tmp_path.iterdir()
    meta, frames = read_recording(root/'sensors')
    assert meta['channels'] == ['lidar'] and [f.seq for f in frames] == [1, 2, 3]
    info = json.loads((root/'camera.json').read_text())
    assert info['selection_reason'] == final['selection_reason'] == active['selection_reason']
    assert info['requested_mode'] == 'auto' and info['mode'] == 'lidar'


@pytest.mark.parametrize('case', ['missing', 'degenerate', 'unavailable'])
def test_auto_starts_clean_rgbd_recording_after_failed_lidar_probe(choice, tmp_path, case):
    session, laser, camera, opened = choice
    if case == 'degenerate':
        for seq in (1, 2):
            laser.frames.put(_scan(seq, flat=True))
    elif case == 'unavailable':
        def unavailable():
            raise OSError('internal connection details')
        laser.start = unavailable
    for seq in (10, 11):
        camera.frames.put(observation(seq))
    session.start('auto', icp_points=3072)
    state = wait(session, lambda s: s['frames'] == 2)
    assert "icp_points" not in state
    assert opened == ['lidar', 'rgbd'] and state['mode'] == 'rgbd'
    assert 'LiDAR' in state['selection_reason'] and 'internal' not in state['selection_reason']
    if case == 'degenerate':
        assert 'degenerate' in state['selection_reason']
    assert state['usable_depth_fraction'] == 1 and state['rgb_frames'] == 2
    session.finish()
    wait(session, lambda s: s['phase'] == 'ready')
    root, = tmp_path.iterdir()
    meta, frames = read_recording(root/'sensors')
    assert meta['T_BL'] is None and [f.seq for f in frames] == [10, 11]
    assert 'lidar' not in meta['channels']
    info = json.loads((root/'camera.json').read_text())
    assert info['mode'] == 'rgbd' and info['selection_reason'] == state['selection_reason']


def test_auto_fails_without_verified_geometry_from_either_source(choice, tmp_path):
    session, laser, camera, opened = choice
    camera.frames.put(observation(1))
    session.start('auto')
    failure = wait(session, lambda s: s['phase'] == 'failed')
    assert 'ZED RGB-D' in failure['reason'] and 'LiDAR' in failure['selection_reason']
    assert opened == ['lidar', 'rgbd'] and laser.closed.is_set() and camera.closed.is_set()
    assert failure['frames'] == 0 and not list(tmp_path.iterdir())


def test_auto_discards_trial_on_pause_and_retries_bad_geometry(choice, tmp_path):
    session, laser, _, opened = choice
    laser.frames.put(_scan(1))
    session.start('auto')
    wait(session, lambda s: laser.frames.empty())
    session.pause()
    time.sleep(.7)  # Longer than the shortened probe deadline.
    assert opened == ['lidar'] and not list(tmp_path.iterdir())
    session.resume()
    for seq in (2, 3, 4, 5):
        laser.frames.put(_scan(seq, flat=seq < 4))
    active = wait(session, lambda s: s['frames'] >= 2)
    assert active['mode'] == 'lidar' and active['phase'] == 'tracking'
    session.finish()
    wait(session, lambda s: s['phase'] == 'ready')
    root, = tmp_path.iterdir()
    assert [f.seq for f in read_recording(root/'sensors')[1]] == [4, 5]


@pytest.mark.parametrize("action", ["rebind", "finish", "wrong_boot", "fixed", "cancel"])
def test_no_fallback_after_stop_identity_failure_or_explicit_choice(choice, tmp_path, action):
    session, laser, camera, opened = choice
    if action == 'wrong_boot':
        laser.metadata = dict(laser.metadata, boot='other')
    session.start('lidar' if action == 'fixed' else 'auto')
    wait(session, lambda s: bool(opened))
    if action == 'rebind':
        session.bind(Route('camera', 'next', 'sim', ('rgbd',), lambda _: camera))
    elif action == 'finish':
        session.finish()
    elif action == 'wrong_boot':
        laser.frames.put(_scan(1))
        assert 'boot' in wait(session, lambda s: s['phase'] == 'failed')['reason']
    else:
        if action == 'fixed':
            wait(session, lambda s: s['phase'] == 'lost')
        session.cancel()
    assert laser.closed.wait(1.)
    assert opened == ['lidar'] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", ["none", "map", "surface"])
def test_over_budget_preserves_original_and_retry_matches_exact_proposal(tmp_path, monkeypatch, change):
    # 64 measured surfaces plus one small disconnected triangle.
    centers = np.mgrid[-4:4, -4:4].reshape(2, -1).T * .1
    lower = np.column_stack((centers, np.ones(len(centers))))
    patches = lower[:, None] + np.array([[0., 0., 0.], [0., .08, 0.], [.08, 0., 0.]])
    extra = np.array([[.42, 0., 1.], [.42, .02, 1.], [.44, 0., 1.]])
    vertices = np.vstack((patches.reshape(-1, 3), extra))
    triangles = np.arange(len(vertices)).reshape(-1, 3)
    # This test changes a local mesh between copies. Normal exports use an
    # isolated interpreter and are exercised by the passive workflow above.
    monkeypatch.setattr("elesim_pilot.slam.session.run_export", lambda job, cancelled: job.build())
    monkeypatch.setattr("elesim_pilot.slam.reconstruct.build_surface",
                        lambda *args, **kwargs: (vertices, triangles))
    session = SlamSession(tmp_path, Wrist())
    source = Source()
    session.bind(Route('camera', 'one', 'sim', ('rgbd',), lambda mode: source))
    try:
        session.start("rgbd")
        for seq in (1, 2):
            source.frames.put(observation(seq))
        wait(session, lambda s: s["frames"] == 2)
        session.finish()
        wait(session, lambda s: s["phase"] == "ready")
        placement = [0., 0., .32, 0.]
        session.export(*placement)
        before = wait(session, lambda s: s["phase"] == "exported")
        reference = tmp_path / before["scene_reference"]
        revision = before["scene_revision"]
        assert before["collision_patches"] == 65 and before["collision_limit"] == 64
        assert before["export_placement"] == placement and before["omitted_patch_area_m2"] == 0.
        assert before["patch_retry"]["kept_patches"] == 64
        assert before["patch_retry"]["omitted_area_m2"] == pytest.approx(.0002)
        assert before["patch_retry"]["min_area_m2"] == .001
        with pytest.raises(ValueError):
            session.export(*placement, "0"*64)
        with pytest.raises(ValueError):
            session.export(0., 0., .31, 0., revision)
        before["patch_retry"]["min_area_m2"] = .5
        before["export_placement"][0] = 1.
        if change == "map":
            with (reference.parents[2]/"map/report.json").open("a") as file:
                file.write("\n")
        elif change == "surface":
            vertices[-1, 0] += .01
        session.export(*placement, revision)
        after = wait(session, lambda s: s['phase'] in ('failed', 'exported'))
        assert EnvironmentArtifact.load(reference).revision == revision
        if change != "none":
            assert after["phase"] == "failed" and "proposal" in after["reason"]
            assert not (reference.parents[2]/"environment-filtered").exists()
            return
        assert after["collision_patches"] == 64 and after["patch_retry"] is None
        assert after["omitted_patch_area_m2"] == pytest.approx(.0002)
        assert after["scene_revision"] != revision
        assert EnvironmentArtifact.load(tmp_path/after["scene_reference"]).revision == after["scene_revision"]
        with pytest.raises(ValueError):
            session.export(*placement, revision)
    finally:
        session.close()



@pytest.mark.parametrize("fault", ["none", "recording", "tracking", "reboot"])
def test_parallel_storage_and_tracking_have_one_shared_input_and_join_before_close(
        tmp_path, monkeypatch, fault):
    from elesim_pilot.slam import recording

    source = Source()
    pushed, encoded, release, joined = Event(), Event(), Event(), Event()
    original_push, original_encode = Tracker.push, recording._encode
    observed = []

    def track(self, frame):
        if frame.seq != 1:
            return original_push(self, frame)
        observed.append(frame)
        pushed.set()
        try:
            assert encoded.wait(3) and release.wait(3)
            if fault == "tracking":
                raise RuntimeError("injected tracking failure")
            return original_push(self, frame)
        finally:
            joined.set()

    def encode(frame, session):
        if frame.seq == 1:
            assert pushed.wait(3) and observed[0] is frame
            encoded.set()
            if fault == "recording":
                raise OSError("injected recording failure")
        return original_encode(frame, session)

    monkeypatch.setattr(Tracker, "push", track)
    monkeypatch.setattr(recording, "_encode", encode)
    session = SlamSession(tmp_path, Wrist())
    session.bind(Route("camera", "one", "sim", ("rgbd",), lambda _: source))
    try:
        session.start("rgbd")
        source.frames.put(observation(1))
        source.frames.put(observation(2))
        assert encoded.wait(3)
        assert source.frames.qsize() == 1 and not source.closed.is_set()
        if fault == "reboot":
            session.bind(Route("camera", "two", "sim", ("rgbd",), lambda _: Source()))
        release.set()
        if fault == "none":
            wait(session, lambda s: s["frames"] == 2)
            session.finish()
            wait(session, lambda s: s["phase"] == "ready")
            directory, = tmp_path.iterdir()
            assert read_recording(directory/"sensors")[0]["count"] == 2
        elif fault == "reboot":
            assert source.closed.wait(3)
            state = session.status()
            assert (state["boot"], state["phase"], state["frames"]) == ("two", "idle", 0)
        else:
            state = wait(session, lambda s: s["phase"] == "failed")
            assert f"injected {fault} failure" in state["reason"]
            assert not list(tmp_path.glob("*/sensors/manifest.json"))
        assert joined.is_set() and source.closed.is_set()
    finally:
        release.set()
        session.close()


@pytest.mark.parametrize("mode, limit", [
    ("rgbd", 3072), ("lidar", 0), ("lidar", 3000), ("auto", 1536.0), ("auto", True),
    ("lidar", "3072"), ("lidar", []),
])
def test_invalid_point_budget_rejected_before_open(choice, mode, limit):
    session, _, _, opened = choice
    with pytest.raises(ValueError, match="advertised LiDAR point limit"):
        session.start(mode, icp_points=limit)
    assert not opened and session.status()["phase"] == "idle"


@pytest.mark.parametrize("mode,limit", [("lidar", 1536), ("auto", 3072), ("lidar", 6000)])
def test_point_budget_is_session_scoped_and_preserves_raw_returns(choice, tmp_path, mode, limit):
    session, laser, _, _ = choice
    status = session.status()
    assert status["icp_point_options"] == [6000, 3072, 1536]
    status["icp_point_options"].clear()
    assert session.status()["icp_point_options"] == [6000, 3072, 1536]
    for i in range(1, 4):
        laser.frames.put(_scan(i))
    session.start(mode, 1, limit)
    live = wait(session, lambda s: s["frames"] == 3)
    assert live["scan_points"] == 1800 and live["icp_points"] == limit
    session.finish()
    wait(session, lambda s: s["phase"] == "ready")
    root, = tmp_path.iterdir()
    assert json.loads((root/"map/report.json").read_text())["icp_points"] == limit
    _, frames = read_recording(root/"sensors")
    assert [len(f.lidar) for f in frames] == [1800]*3
    session.cancel()
    assert "icp_points" not in session.status()


class _DuctWrist:
    digest = 'wrist'

    def __call__(self, q):
        pose = np.eye(4)
        pose[:3, 3] = (q[0], 0., 1.2)
        return pose


def _inspection_frame(i, depth):
    # The wrist has crossed z=1. LiDAR still sees the front wall.
    x, y = np.mgrid[-10:11, -10:11].reshape(2, -1) * .02
    panel = np.column_stack((x, y, np.ones(len(x))))
    scan = _scan(i)
    return replace(scan, lidar=np.vstack((scan.lidar, panel)), lidar_stamp=scan.stamp,
                   image_stamp=scan.stamp, image_seq=100+i, q=np.array([i*.024, 0., 0., 0.]),
                   K=np.array([[110., 0., 32.], [0., 110., 32.], [0., 0., 1.]]),
                   bgr=np.full((64, 64, 3), (30, 100, 200), np.uint8),
                   depth_m=np.full((64, 64), .5, np.float32) if depth else None)


@pytest.mark.parametrize('mode,depth', [('lidar', True), ('auto', True),
                                         ('lidar_inspection', False), ('lidar_inspection', True)])
def test_wrist_depth_stays_out_of_body_map_and_only_explicit_inspection_can_export_it(
        mode, depth, tmp_path, monkeypatch):
    original = Tracker.sample

    def assert_laser_only(self, frame, **kw):
        assert self.mode == 'lidar' and frame.depth_m is None
        return original(self, frame, **kw)

    monkeypatch.setattr(Tracker, 'sample', assert_laser_only)
    monkeypatch.setattr('elesim_pilot.slam.session._INSPECTION_LIMIT', 4)
    source = Source()
    source.metadata = dict(source.metadata, T_BL=np.eye(4), lidar_calibration='laser')
    session = SlamSession(tmp_path, _DuctWrist())
    special = mode == 'lidar_inspection'
    opened = []
    session.bind(Route('camera', 'one', 'sim', ('lidar', 'rgbd', 'lidar_inspection'),
                       lambda m: opened.append(m) or source))
    for i in range(6):
        source.frames.put(_inspection_frame(i, depth and i != 1))
    try:
        session.start(mode, icp_points=3072)
        state = wait(session, lambda s: s['frames'] == 6)
        assert state['requested_mode'] == mode and state['mode'] == 'lidar'
        assert state['icp_points'] == 3072
        assert opened == ['lidar_inspection' if special else 'lidar']
        assert state.get('inspection_frames') == ((4 if depth else 0) if special else None)
        session.finish()
        wait(session, lambda s: s['phase'] == 'ready')
        root, = tmp_path.iterdir()
        _, frames = read_recording(root/'sensors')
        assert [f.seq for f in frames if f.depth_m is not None] == (
            [0, 2, 3, 4] if special and depth else [])
        with np.load(root/'map/estimate.npz') as result:
            assert np.max(result['points'][:, 2]) < 1.001
        if special:
            session.export(0., 0., 0., 0.)
            state = wait(session, lambda s: s['phase'] == 'exported', timeout=18.)
            env = EnvironmentArtifact.load(tmp_path/state['scene_reference'])
            assert (env.inspection_file is not None) == depth
            assert (state['inspection_faces'] > 0) == depth
            assert bool(state['inspection_reason']) != depth
    finally:
        session.close()


def test_inspection_is_never_inferred_from_an_auto_capable_route(choice):
    session, _, _, opened = choice
    with pytest.raises(RuntimeError, match='no compatible'):
        session.start('lidar_inspection')
    assert not opened
