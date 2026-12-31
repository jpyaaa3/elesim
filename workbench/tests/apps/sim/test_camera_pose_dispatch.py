"""Measured poses are captured on the physics thread and consumed off that thread."""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_protocol import SimQ
from elesim_sim import runtime
from elesim_sim.runtime import SimScene
from elesim_sim.simulation.arm_projection import ArmProjection
from elesim_sim.simulation.genesis.camera_pose import CameraPoseReader
from elesim_sim.vision.sim_camera.async_worker import CameraStateSnapshot
from elesim_sim.vision.sim_camera.pose_dispatch import MeasuredFrame


HAND = "hand_eye_preview"
OBSERVER = "observer"
COMMAND = (0., 0., 0., 0.)


def test_enqueue_defers_event_wait_and_preserves_each_deadline_buffer(monkeypatch):
    """Emulate the PyTorch copy contract on a host without a CUDA device."""
    reader = CameraPoseReader.__new__(CameraPoseReader)
    reader.host = object()
    reader.cuts = (1,)
    reader.device = SimpleNamespace(device="cuda:0", sample=np.array([1., 2., 3.]))
    reader.graph = Mock()
    stream = object()
    events = []

    class Host:
        def copy_(self, source, *, non_blocking):
            assert non_blocking
            self.sample = source.sample.copy()

        def numpy(self):
            return self.sample

    def event(*, blocking):
        assert blocking
        events.append(Mock())
        return events[-1]

    cuda = SimpleNamespace(Event=event, current_stream=Mock(return_value=stream))
    torch = SimpleNamespace(cuda=cuda, empty_like=Mock(side_effect=lambda *a, **kw: Host()))
    monkeypatch.setitem(sys.modules, "torch", torch)
    first = reader.enqueue()
    reader.device.sample += 3.
    second = reader.enqueue()
    assert reader.graph.replay.call_count == 2
    assert len(events) == 2
    for completion in events:
        completion.record.assert_called_once_with(stream)
        completion.synchronize.assert_not_called()
    np.testing.assert_array_equal(np.concatenate(second()), [4., 5., 6.])
    events[0].synchronize.assert_not_called()
    events[1].synchronize.assert_called_once_with()
    np.testing.assert_array_equal(np.concatenate(first()), [1., 2., 3.])
    events[0].synchronize.assert_called_once_with()


@pytest.fixture
def capture(monkeypatch):
    solver = SimpleNamespace(
        _prescribed_view=SimpleNamespace(is_cuda=True), n_envs=0, _requires_grad=False,
        _subscribers=set(), dyn_state=object(), _links_offset_pos=object(), _links_offset_quat=object(),
    )
    robot = SimpleNamespace(_solver=solver, zero_all_dofs_velocity=Mock())
    cylinder = SimpleNamespace(_solver=solver)
    arm = ("slide", "roll", "a", "b", "c", "d")
    mover = SimpleNamespace(
        entity=robot, joint_names=arm, _direct_tensor_options={"device": "cuda"},
        arm_projection=ArmProjection(0, 1, (2, 3, 4, 5), 2),
        four_dof_q=lambda q: SimQ(q[0], q[1], (q[2] + q[3]) / 2, (q[4] + q[5]) / 2),
        hug_servo_active=False, set_claw_closed=Mock(),
    )
    # Robot, wrist and arm read different subsets of the same unordered DOFs.
    reader = CameraPoseReader.__new__(CameraPoseReader)
    reader.binding_key = reader.binding(robot, cylinder)
    assert reader.binding_key is not None
    sample = (
        np.array([1., 2., 3.]), np.array([.5, .5, .5, .5]),
        np.array([.4, .6, -.1, .3, .7, .2, -.2, -.4]),
        np.array([.1, .3, .5]), np.array([0., 0., 0., 1.]),
    )
    reader.read = Mock(return_value=sample)
    reader.enqueue = Mock(return_value=Mock(return_value=sample))
    renderer = Mock()
    renderer.submit.return_value = True
    scene = SimScene(
        go2_entity=robot, mover=mover, camera_render_worker=renderer, camera_render_epoch=5,
        hand_eye_enabled=True, observer_enabled=True, sim_step_count=17,
        observer_view=SimpleNamespace(pos=[4., 5., 6.], lookat=[0., 1., 2.]),
        sim_target_xyz=np.array([8., 9., 10.]), mock_object_entities={"cylinder_100mm": cylinder},
        _render_mock_snapshot={"asset_id": "cylinder_100mm", "position": [99.] * 3},
        camera_joint_names=("leg", "slide"), camera_hand_eye_joint_names=("roll", "slide"),
        _camera_measured_entity=robot, _camera_measured_names=("leg", *arm),
        _camera_dof_indices=(4, 2, 5, 0, 1, 6, 7), _camera_pose_reader=reader,
        _camera_hand_eye_mount_pos_body=np.array([.25, 0., 0.]),
        _camera_hand_eye_mount_rot_body=Rotation.from_euler("x", 30., degrees=True),
    )
    # Simulate ordinary 30 Hz camera deadlines without sleeping. Worker
    # barriers and timeouts continue to use the actual host clock.
    monkeypatch.setattr(runtime, "time", SimpleNamespace(
        time=time.time, perf_counter=time.perf_counter, monotonic=lambda: 10. + scene.sim_step_count * .01,
    ))
    scene.start_frame_dispatchers()
    try:
        yield scene, reader, renderer
    finally:
        scene.close_frame_dispatchers(strict=True)


def test_deferred_camera_measurement_matches_inline_and_freezes_capture_geometry(capture):
    scene, reader, _ = capture
    opts = dict(arm_q=COMMAND, sim_time_s=.17, mock_snapshot=scene._render_mock_snapshot)
    reference = scene._camera_state_snapshot(**opts)
    frame = scene._capture_camera_pose(**opts)
    assert isinstance(frame, MeasuredFrame)
    reader.enqueue.return_value.assert_not_called()
    scene.sim_step_count += 1
    scene.observer_view.pos[0] = -1.
    scene.sim_target_xyz[:] = 0.
    scene._camera_hand_eye_mount_pos_body[:] = 0.
    scene._render_mock_snapshot.clear()
    scene._camera_joint_position_cache.clear()
    scene.mover = None
    result = frame.resolved
    assert result == replace(reference, capture_time_s=frame.metadata.capture_time_s)
    assert result.arm_q == pytest.approx((-.1, .2, .5, -.3))
    assert result.hand_eye_root_pos == pytest.approx((1., 2.25, 3.))
    assert result.mock_position == (.1, .3, .5)
    assert result is frame.resolved
    reader.enqueue.return_value.assert_called_once_with()


def test_busy_pose_worker_keeps_only_the_latest_ticket_per_stream(capture):
    scene, reader, renderer = capture
    entered, release = Event(), Event()
    caller = current_thread()
    decoded = []

    def enqueue():
        step = scene.sim_step_count

        def read():
            assert current_thread() is not caller
            decoded.append(step)
            if step == 17:
                entered.set()
                assert release.wait(5.)
            return reader.read.return_value

        return read

    reader.enqueue.side_effect = enqueue
    try:
        assert scene.maybe_publish_camera(arm_q=COMMAND, sim_time_s=.17, max_hz=30.)
        assert entered.wait(2.)
        for step in range(21, 98, 4):
            scene.sim_step_count = step
            opts = dict(sim_time_s=step * .01, max_hz=30.,
                        snapshot_factory=scene._shared_camera_snapshot())
            assert scene.maybe_publish_camera(arm_q=COMMAND, **opts)
            assert scene.maybe_publish_observer_camera(**opts)
        assert reader.enqueue.call_count == 21
        assert decoded == [17]
        renderer.submit.assert_not_called()
        stats = scene._pose_dispatch.stats()
        assert stats[HAND]["overwritten"] == stats[OBSERVER]["overwritten"] == 19
    finally:
        release.set()
    for name in (HAND, OBSERVER):
        assert scene._pose_dispatch.flush(name, timeout_s=2.)
    assert decoded == [17, 97]
    calls = [call.args for call in renderer.submit.call_args_list]
    assert [(frame.sim_step, streams) for frame, streams in calls] == [
        (17, (HAND,)), (97, (HAND,)), (97, (OBSERVER,)),
    ]
    assert calls[1][0] is calls[2][0]


def test_reset_while_readback_is_pending_discards_prior_epoch(capture, monkeypatch):
    scene, reader, renderer = capture
    entered, release = Event(), Event()

    def read():
        entered.set()
        assert release.wait(5.)
        return reader.read.return_value

    reader.enqueue.return_value = read
    monkeypatch.setattr(scene, "apply_spawn_arm_pose", Mock(return_value=SimQ(*COMMAND)))
    try:
        assert scene.maybe_publish_camera(arm_q=COMMAND, sim_time_s=.17, max_hz=30.)
        assert entered.wait(2.)
        scene.reset_environment()
        renderer.bump_epoch.assert_called_once_with()
        assert scene.camera_render_epoch == 6 and scene._camera_pose_reader is None
        assert not scene._camera_measured_names and not scene._camera_dof_indices
        fresh = CameraStateSnapshot(epoch=6, sim_step=0, sim_time_s=0.)
        assert scene._submit_camera_pose(HAND, fresh)
    finally:
        release.set()
    assert scene._pose_dispatch.flush(HAND, timeout_s=2.)
    renderer.submit.assert_called_once_with(fresh, (HAND,))


def test_forced_capture_requires_acceptance_and_supersedes_earlier_pose(capture):
    scene, _, renderer = capture
    older = scene._capture_camera_pose(
        arm_q=COMMAND, sim_time_s=.17, mock_snapshot=scene._render_mock_snapshot,
    )
    scene.sim_step_count = 21
    renderer.submit.side_effect = (False, True)
    opts = dict(arm_q=COMMAND, sim_time_s=.21, max_hz=30., force=True)
    assert not scene.maybe_publish_camera(**opts)
    assert scene._last_camera_publish_t == scene._next_camera_publish_sim_t == 0.
    assert scene.maybe_publish_camera(**opts)
    assert scene._submit_camera_pose(HAND, older)
    assert scene._pose_dispatch.flush(HAND, timeout_s=2.)
    assert [call.args[0].sim_step for call in renderer.submit.call_args_list] == [21, 21]


def test_ready_forced_pose_does_not_wait_for_an_unrelated_earlier_read(capture):
    scene, reader, renderer = capture
    entered, release = Event(), Event()

    def stalled():
        entered.set()
        assert release.wait(5.)
        return reader.read.return_value

    reader.enqueue.side_effect = [stalled, reader.read]
    with ThreadPoolExecutor(max_workers=1) as physics:
        try:
            assert physics.submit(
                scene.maybe_publish_camera, arm_q=COMMAND, sim_time_s=.17, max_hz=30.,
            ).result(timeout=2.)
            assert entered.wait(2.)
            scene.sim_step_count = 21
            assert physics.submit(
                scene.maybe_publish_camera, arm_q=COMMAND, sim_time_s=.21, max_hz=30., force=True,
            ).result(timeout=2.)
        finally:
            release.set()
    assert scene._pose_dispatch.flush(HAND, timeout_s=2.)
    assert [call.args[0].sim_step for call in renderer.submit.call_args_list] == [21]


@pytest.mark.parametrize("change", ["solver_arrays", "target", "names"])
def test_changed_gather_bindings_take_inline_path(capture, monkeypatch, change):
    scene, reader, _ = capture
    if change == "solver_arrays":
        scene.go2_entity._solver.dyn_state = object()
    elif change == "target":
        scene.mock_object_entities.clear()
    else:
        scene.camera_joint_names = ("new",)
    inline = Mock()
    monkeypatch.setattr(scene, "_camera_state_snapshot", inline)
    opts = dict(arm_q=COMMAND, sim_time_s=.18, mock_snapshot=scene._render_mock_snapshot)
    assert scene._capture_camera_pose(**opts) is inline.return_value
    inline.assert_called_once_with(**opts)
    reader.enqueue.assert_not_called()


@pytest.mark.parametrize("nodes", [1, 4, 5, 6, 8])
def test_arm_projection_preserves_segment_reductions(nodes):
    projection = ArmProjection(0, 1, tuple(range(2, 2 + 2 * nodes)), nodes)
    rng = np.random.default_rng(57)
    for count in (nodes, 2 * nodes - 1, 2 * nodes):
        for _ in range(32):
            values = rng.normal(size=2 + count)
            expected = [values[0], values[1], np.mean(values[2:2 + nodes]),
                        np.mean(values[2 + nodes:]) if count > nodes else 0.]
            actual = projection.angles(values)
            assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
    if nodes == 5:
        values = [0., 0., 1e16, 1., -1e16, 3., -2.] + [-0.] * 5
        expected = [0., 0., np.mean(values[2:7]), np.mean(values[7:])]
        assert np.asarray(projection.angles(values)).tobytes() == np.asarray(expected).tobytes()
