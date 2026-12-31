"""Exercise real local spawn and shutdown, without Genesis or a DDS endpoint."""
from dataclasses import replace
import multiprocessing as mp
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.simulation import lidar_process, lidar_worker
from elesim_sim.simulation.lidar_geometry import LidarGeometry
from elesim_sim.simulation.lidar_process import LidarProcess
from workbench.tests.apps.sim.test_lidar_geometry import _pose, _spec, _wall
from workbench.tests.apps.sim.test_lidar_worker import _Publisher


def _children():
    return {p.pid for p in mp.active_children() if p.name == "sim-lidar-geometry"}


def _worker(publisher):
    return lidar_worker.LidarWorker(
        hz=10., settings="dds", endpoint_id="sim-a", boot_id="boot-a", stride=3,
        separate_process=True, publisher_factory=publisher.create)


def test_subprocess_exact_pose_only_geometry_and_invalid_sample_recovery(tmp_path):
    spec = replace(_wall(tmp_path), target_enable=True, target_shape="cylinder",
                   target_radius=.04, target_height=.3, target_gravity=True)
    local = LidarGeometry(spec)
    before = _children()
    child = LidarProcess(spec)
    try:
        assert len(_children()-before) == 1
        assert child.calibration_id == local.calibration_id
        np.testing.assert_array_equal(child.body_from_lidar, local.body_from_lidar)
        assert not child.body_from_lidar.flags.writeable
        pose = replace(_pose(spec), mock_asset_id="demo_box", mock_position=(.81, .24, .31),
                       mock_euler_deg=(0., 0., 70.), target_position=(.65, -.18, .30),
                       target_quat_wxyz=(1., 0., 0., 0.), arm_ghost_base=lambda: None)
        with pytest.raises(ValueError, match="quaternion"):
            child.scan(replace(pose, root_quat_wxyz=(2., 0., 0., 0.)))
        for state in (pose, replace(pose, root_pos=(.1, .03, .32),
                                    robot_joint_positions=_pose(spec, .12).robot_joint_positions)):
            points = child.scan(state)
            assert points.dtype == np.float32 and points.flags.c_contiguous
            assert len(points) > 0 and points.tobytes() == local.scan(state).tobytes()
    finally:
        child.close()
        child.close()
    assert _children() == before


def test_configuration_replaces_geometry_and_keeps_one_publisher(monkeypatch, tmp_path):
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(lidar_worker, "time", SimpleNamespace(
        time=lambda: clock.now, monotonic=lambda: clock.now))
    publisher = _Publisher()
    before = _children()
    worker = _worker(publisher)
    try:
        previous = set()
        for seq, spec in enumerate((_spec(floor=True), _wall(tmp_path))):
            epoch = seq+1
            worker.configure(spec, epoch, timeout_s=8.)
            current = _children()-before
            assert len(current) == 1 and current.isdisjoint(previous)
            previous = current
            clock.now += .25
            pose = replace(_pose(spec), epoch=epoch, capture_time_s=clock.now)
            assert worker.capture(0., lambda: pose) is pose
            message = publisher.output.get(timeout=3.)
            reference = LidarGeometry(spec, stride=3)
            assert message.calibration_id == reference.calibration_id
            assert message.seq == seq and message.ts == message.raw_time_s == clock.now
            assert message.xyz_m.tobytes() == reference.scan(pose).tobytes()
        with pytest.raises(RuntimeError, match="revision"):
            worker.configure(replace(spec, scene_revision="bad"), 3, timeout_s=8.)
        assert _children() == before
        assert worker.capture(1., lambda: pytest.fail("suspended after failed rebuild")) is None
        worker.configure(spec, 4, timeout_s=8.)
        assert len(_children()-before) == 1
    finally:
        worker.close()
    assert _children() == before and publisher.closed and not publisher.owner.is_alive()


def _stall(channel, spec, stride):
    time.sleep(30.)


def _stall_reply(channel, spec, stride):
    lidar_process._send(channel, b"READY_V1" + b"0"*64 + np.eye(4, dtype="<f8").tobytes())
    lidar_process._receive(channel, 16384)
    channel.sendall(lidar_process._LENGTH.pack(100) + b"XYZ1")
    time.sleep(30.)


def test_partial_scan_timeout_reaps_child_and_prevents_late_delivery(monkeypatch):
    before = _children()
    spec = _spec(floor=True)
    monkeypatch.setattr(lidar_process, "_run", _stall_reply)
    monkeypatch.setattr(lidar_process, "_SCAN_TIMEOUT", .1)
    child = LidarProcess(spec, timeout_s=8.)
    try:
        with pytest.raises(TimeoutError):
            child.scan(_pose(spec))
        assert _children() == before
        with pytest.raises(RuntimeError, match="closed"):
            child.scan(_pose(spec))
    finally:
        child.close()


def test_startup_timeout_and_concurrent_close_reap_children(monkeypatch):
    before = _children()
    monkeypatch.setattr(lidar_process, "_run", _stall)
    worker = _worker(_Publisher())
    outcomes = []

    def configure():
        try:
            worker.configure(_spec(floor=True), 2, timeout_s=30.)
        except (RuntimeError, TimeoutError) as exc:
            outcomes.append(exc)

    thread = threading.Thread(target=configure)
    try:
        with pytest.raises(TimeoutError):
            worker.configure(_spec(floor=True), 1, timeout_s=.1)
        assert _children() == before
        thread.start()
        deadline = time.monotonic()+3.
        while not _children()-before and time.monotonic() < deadline:
            time.sleep(.01)
        assert len(_children()-before) == 1
    finally:
        worker.close()
        if thread.ident is not None:
            thread.join(2.)
    assert not thread.is_alive() and len(outcomes) == 1 and _children() == before


def test_publisher_failure_reaps_successfully_started_process():
    before = _children()

    def fail(**_):
        raise RuntimeError("publisher initialization failed")

    worker = lidar_worker.LidarWorker(
        hz=10., settings=None, endpoint_id="sim-a", boot_id="boot-a",
        separate_process=True, publisher_factory=fail)
    try:
        with pytest.raises(RuntimeError, match="publisher initialization"):
            worker.configure(_spec(floor=True), 1, timeout_s=8.)
        assert _children() == before
    finally:
        worker.close()
