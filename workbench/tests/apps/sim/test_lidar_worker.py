"""A body sensor has its own deadlines, independent of rendering and control."""
from dataclasses import replace
from pathlib import Path
from queue import Queue
from threading import Event, current_thread
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from elesim_protocol import CAPABILITY_LIDAR, SimMappingConfig, SimQ
from elesim_protocol.lidar import validate_scan
from elesim_sim.config.yaml_schema import ConfigValidationError, build_bundle_from_yaml
from elesim_sim.control_state import SimulationStateSource
from elesim_sim.endpoint import SimEndpoint
from elesim_sim.simulation import lidar_worker
from elesim_sim.simulation.arm_projection import ArmProjection
from elesim_sim.vision.sim_camera.async_worker import (
    CameraRenderSpec, CameraStateSnapshot, movable_urdf_joint_names,
)
from elesim_sim.vision.sim_camera.pose_dispatch import MeasuredFrame
from elesim_sim.vision.sim_camera.scene_snapshot import SceneCameraSnapshots


def _config(**runtime):
    return build_bundle_from_yaml({"simulation": {"runtime": runtime}}, config_dir=".").sim_config


def test_lidar_is_explicitly_enabled_and_advertised_without_video():
    assert _config().lidar_hz == 0.
    assert _config(use_go2=True, lidar_hz=10).lidar_hz == 10.
    for enabled in (False, True):
        factory = Mock(side_effect=StopIteration)
        endpoint = SimEndpoint(endpoint_id="sim-a", state=SimulationStateSource(SimMappingConfig()),
                               streams={}, lidar_enabled=enabled, endpoint_factory=factory)
        with pytest.raises(StopIteration):
            endpoint._run()
        descriptor = factory.call_args.args[0]
        assert (CAPABILITY_LIDAR in descriptor.capabilities) == enabled
        assert not descriptor.streams


@pytest.mark.parametrize("go2,hz", [(False, 10), (True, True), (True, .5), (True, -1),
                                    (True, 31), (True, np.inf), (True, np.nan)])
def test_invalid_lidar_rate_or_arm_only_config(go2, hz):
    with pytest.raises(ConfigValidationError, match="lidar_hz"):
        _config(use_go2=go2, lidar_hz=hz)


class _Publisher:
    def __init__(self):
        self.output = Queue()
        self.closed = False
        self.owner = None

    def create(self, **kwargs):
        assert kwargs == dict(settings="dds", endpoint_id="sim-a", boot_id="boot-a")
        self.owner = current_thread()
        return self

    def publish(self, scan):
        assert self.owner is current_thread()
        self.output.put(validate_scan(scan))
        return True

    def close(self):
        assert self.owner is current_thread()
        self.closed = True


@pytest.fixture
def rig(monkeypatch):
    clock = NS(now=100.)
    monkeypatch.setattr(lidar_worker, "time", NS(time=lambda: clock.now, monotonic=lambda: clock.now))
    publisher = _Publisher()
    workers = []

    def start(geometry=None, *, stride=1):
        worker = lidar_worker.LidarWorker(hz=10., settings="dds", endpoint_id="sim-a", boot_id="boot-a",
                                          stride=stride, geometry_factory=geometry, publisher_factory=publisher.create)
        workers.append(worker)
        return worker
    yield start, clock, publisher
    for worker in workers:
        worker.close()
    if publisher.owner is not None:
        assert publisher.closed and not publisher.owner.is_alive()


def _state(step, *, epoch=1):
    return CameraStateSnapshot(epoch, step, step / 4, robot_joint_positions=(step * .01,),
                               root_pos=(0., 0., .4), root_quat_wxyz=(1., 0., 0., 0.),
                               capture_time_s=100. + step / 4)


def _geometry(scan, label="cal"):
    return NS(scan=scan, calibration_id=label, body_from_lidar=np.eye(4))


def test_slow_scan_does_not_block_physics_or_build_backlog(rig):
    start, clock, publisher = rig
    entered, resume = Event(), Event()
    seen = []

    def scan(state):
        seen.append(state.sim_step)
        if state.sim_step == 0:
            entered.set()
            assert resume.wait(3.)
        return np.array([[1., 0., 0.]], np.float32)

    worker = start(lambda _: _geometry(scan))
    worker.configure("room", 1, timeout_s=3.)
    try:
        worker.capture(0., lambda: _state(0))
        assert entered.wait(2.)
        assert worker.capture(1., lambda: pytest.fail("wall deadline")) is None
        clock.now += .25
        assert worker.capture(.01, lambda: pytest.fail("simulation deadline")) is None
        for i in (1, 2, 3):
            clock.now = 100. + i / 4
            assert worker.capture(i / 4, lambda: _state(i)) is not None
    finally:
        resume.set()
    first, last = (publisher.output.get(timeout=3.) for _ in range(2))
    assert seen == [0, 3] and worker.replaced == 2
    assert (first.ts, last.ts, first.seq, last.seq) == (100., 100.75, 0, 1)
    assert last.ts == last.raw_time_s and last.clock_kind == "sim_wall"
    assert last.source_id == "sim-a" and last.source_boot_id == "boot-a"
    assert last.deskewed and last.point_time_s is None and last.uncertainty_s == 0.


def test_reset_discards_inflight_and_pending_then_rebuild_uses_new_scene(rig):
    start, clock, publisher = rig
    entered, resume = Event(), Event()

    def scene(name):
        def scan(state):
            if not state.sim_step:
                entered.set()
                assert resume.wait(3.)
            return np.array([[1. if name == "a" else 2., 0., 0.]], np.float32)
        return _geometry(scan)

    worker = start(scene)
    worker.configure("a", 1, timeout_s=3.)
    try:
        worker.capture(0., lambda: _state(0))
        assert entered.wait(2.)
        clock.now = 100.25
        worker.capture(.25, lambda: _state(1))
        worker.reset(2)
        clock.now = 100.5
        worker.capture(0., lambda: _state(2, epoch=2))
    finally:
        resume.set()
    first = publisher.output.get(timeout=3.)
    assert first.ts == 100.5 and first.xyz_m[0, 0] == 1.
    worker.suspend()
    clock.now = 100.75
    assert worker.capture(.25, lambda: pytest.fail("suspended")) is None
    worker.configure("b", 3, timeout_s=3.)
    assert worker.capture(0., lambda: _state(3, epoch=2)) is None
    clock.now = 101.
    worker.capture(.25, lambda: _state(4, epoch=3))
    second = publisher.output.get(timeout=3.)
    assert second.seq == first.seq + 1 and second.xyz_m[0, 0] == 2.


def test_scene_failure_cannot_fall_back_to_old_geometry(rig):
    start, _, _ = rig
    factory = Mock(side_effect=[_geometry(Mock()), ValueError("bad revision")])
    worker = start(factory)
    worker.configure("a", 1, timeout_s=3.)
    with pytest.raises(ValueError, match="bad revision"):
        worker.configure("b", 2, timeout_s=3.)
    assert worker.capture(0., lambda: pytest.fail("failed scene remained enabled")) is None


def test_expired_and_empty_scan_are_not_restamped_or_replaced_with_fake_hits(rig):
    start, clock, publisher = rig
    entered, release, empty = Event(), Event(), Event()

    def scan(state):
        if state.sim_step == 0:
            entered.set()
            assert release.wait(3.)
        if state.sim_step == 5:
            empty.set()
            return np.empty((0, 3), np.float32)
        return np.array([[1., 0., 0.]], np.float32)

    worker = start(lambda _: _geometry(scan))
    worker.configure("scene", 1, timeout_s=3.)
    try:
        worker.capture(0., lambda: _state(0))
        assert entered.wait(2.)
        clock.now = 101.25
        worker.capture(1.25, lambda: _state(5))
    finally:
        release.set()
    assert empty.wait(2.)
    clock.now = 101.5
    worker.capture(1.5, lambda: _state(6))
    valid = publisher.output.get(timeout=3.)
    assert valid.ts == 101.5 and worker.discarded == 2


def test_slow_dds_write_does_not_hold_submission_lock(rig):
    start, clock, publisher = rig
    entered, release = Event(), Event()
    write = publisher.publish

    def publish(scan):
        entered.set()
        assert release.wait(3.)
        return write(scan)

    publisher.publish = publish
    worker = start(lambda _: _geometry(lambda sample: np.array([[1., 0., 0.]], np.float32)))
    worker.configure("scene", 1, timeout_s=3.)
    try:
        worker.capture(0., lambda: _state(0))
        assert entered.wait(2.)
        clock.now = 100.25
        assert worker.capture(.25, lambda: _state(1)) is not None
    finally:
        release.set()
    assert [publisher.output.get(timeout=3.).seq for _ in range(2)] == [0, 1]


def test_measured_frame_resolution_is_shared_and_does_not_read_live_scene(rig):
    start, _, publisher = rig
    calls = []

    def read():
        calls.append(current_thread())
        return np.array([1., 2., 3.]), np.array([1., 0., 0., 0.]), np.array([.6])

    names = ("joint",)
    ticket = MeasuredFrame(_state(0), read, (0,), names, names, names, names,
                           ArmProjection(0, None, (), 0), None, None)
    captured = []

    def scan(state):
        captured.append(state)
        return np.array([[1., 0., 0.]], np.float32)
    worker = start(lambda _: _geometry(scan))
    worker.configure("room", 1, timeout_s=3.)
    assert worker.capture(0., lambda: ticket) is ticket
    assert publisher.output.get(timeout=3.).ts == 100.
    assert calls == [publisher.owner] and ticket.resolved is captured[0]
    assert ticket.resolved.root_pos == (1., 2., 3.)
    assert ticket.resolved.robot_joint_positions == (.6,)


def test_no_command_or_camera_still_captures_measured_body_and_rotated_target():
    scene = SceneCameraSnapshots()
    scene._render_mock_snapshot = {}
    scene._camera_pose_reader = scene._camera_measured_entity = None
    scene.mover = NS(measured_4dof_q=lambda: SimQ(.1, .2, .3, .4))
    scene.sim_target_entity = NS(get_pos=lambda: np.array([2., 3., 4.]),
                                 get_quat=lambda: np.array([0., 0., 1., 0.]))
    scene._camera_visual_state = Mock(return_value=((.4,), (0., 0., 1.), (1., 0., 0., 0.),
                                                    None, None, None))
    scene._camera_metadata = lambda mock, arm_q, sim_time, wall, **kw: CameraStateSnapshot(
        1, 4, sim_time, arm_q=arm_q, capture_time_s=wall, **kw)
    sample = scene._capture_lidar_pose(.1, moving_target=True)
    scene._camera_visual_state.assert_called_once_with(measured=True, mock={})
    assert sample.arm_q == (.1, .2, .3, .4)
    assert sample.target_position == (2., 3., 4.) and sample.target_quat_wxyz == (0., 0., 1., 0.)


def test_assembled_robot_worker_publishes_actual_floor_in_radar_coordinates(rig):
    start, _, publisher = rig
    root = next(p for p in Path(__file__).resolve().parents if (p / "payload").is_dir())
    path = str(root / "payload/data/models/assemblies/zed-mini/robot.physics.urdf")
    names = movable_urdf_joint_names(path)
    spec = CameraRenderSpec(path, (0., 0., .4), (0., 0., 0.), False, False, .01,
                            (0., 0., -9.81), 4, True, robot_joint_names=names)
    worker = start()
    worker.configure(spec, 1, timeout_s=5.)
    worker.capture(0., lambda: replace(_state(0), robot_joint_positions=(0.,) * len(names)))
    scan = publisher.output.get(timeout=3.)
    assert 60 < len(scan.xyz_m) <= 180 * 32
    body = scan.xyz_m @ scan.body_from_lidar[:3, :3].T + scan.body_from_lidar[:3, 3]
    np.testing.assert_allclose(body[:, 2], -.4, atol=1e-6)


def test_same_rate_camera_decides_before_lidar_readback_and_keeps_capture_time(rig):
    pytest.importorskip("genesis")
    from elesim_sim.runtime import _advance_capture_deadline, _camera_publish_due

    start, clock, publisher = rig
    worker = start(lambda _: _geometry(lambda _: np.array([[1., 0., 0.]], np.float32)))
    worker.configure("room", 1, timeout_s=3.)
    last, deadline = 0., 0.
    for i, (offset, due) in enumerate(((0., True), (.099, False), (.101, True), (.2011, True))):
        request = clock.now = 100. + offset
        sim = .1*i

        def measured():
            clock.now += .003
            return replace(_state(i), sim_time_s=sim, capture_time_s=clock.now)

        ticket = worker.capture(sim, measured, request_wall_s=request)
        # Even if the camera call runs late it uses the same decision time.
        clock.now += .005
        take, period, wall = _camera_publish_due(last_wall_s=last, next_sim_s=deadline,
            max_hz=10., sim_time_s=sim, force=False, request_wall_s=request)
        assert take == (ticket is not None) == due
        if due:
            assert publisher.output.get(timeout=2.).ts == request + .003
            last = wall
            deadline = _advance_capture_deadline(deadline, sim, period)



def test_periodic_camera_rejoins_scan_after_a_forced_shot_and_can_outlive_scan(rig):
    start, clock, publisher = rig
    worker = start(lambda _: _geometry(lambda _: np.array([[1., 0., 0.]], np.float32)))
    worker.configure("room", 1, timeout_s=3.)
    assert not worker.awaiting_shared_pose(10.)
    assert worker.capture(0., lambda: _state(0)) is not None
    assert publisher.output.get(timeout=2.).ts == 100.
    # Forced shot at 50 ms. On resuming, the camera would next fire at
    # 150 ms, exactly between two 100 ms LiDAR requests.
    clock.now = 100.1
    assert worker.capture(.1, lambda: _state(1)) is not None
    clock.now = 100.15
    assert worker.capture(.15, lambda: pytest.fail("early scan")) is None
    assert worker.awaiting_shared_pose(10.)
    assert not worker.awaiting_shared_pose(30.)
    clock.now = 100.21
    assert worker.capture(.21, lambda: _state(2)) is not None
    clock.now = 100.32
    assert worker.capture(.32, Mock(side_effect=ValueError("pose unavailable"))) is None
    assert not worker.awaiting_shared_pose(10.)
    clock.now = 100.43
    assert worker.capture(.43, lambda: _state(3)) is not None
    worker.reset(2)
    assert not worker.awaiting_shared_pose(10.)


def test_publication_window_times_out_without_a_physics_tick(monkeypatch):
    window = lidar_worker._PublicationWindow()
    monkeypatch.setattr(lidar_worker, "perf_counter", lambda: 42.)
    window.wakeup = Mock()
    window.offer(42.001)
    window.wakeup.set.assert_not_called()
    window.wait()
    window.wakeup.wait.assert_called_once_with(.008)
    window.offer(42.004)
    window.wakeup.set.assert_called_once_with()
    window.wait()
    assert window.wakeup.wait.call_count == 1


def test_epoch_change_during_publication_wait_rejects_old_scan(rig):
    start, clock, publisher = rig
    worker = start(lambda _: _geometry(lambda _: np.array([[1., 0., 0.]], np.float32)))
    worker.configure("room", 1, timeout_s=3.)
    entered, release = Event(), Event()

    def delay():
        entered.set()
        assert release.wait(2.)

    worker.publication_window = NS(wait=delay)
    try:
        worker.capture(0., lambda: _state(0))
        assert entered.wait(2.)
        worker.reset(2)
        clock.now = 100.25
        assert worker.capture(.25, lambda: _state(1, epoch=2)) is not None
    finally:
        release.set()
    only = publisher.output.get(timeout=3.)
    assert only.seq == 0 and only.ts == 100.25
    assert worker.discarded == 1 and publisher.output.empty()
