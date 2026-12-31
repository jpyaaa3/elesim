"""Control and LiDAR share a bridge boot, but not sockets, queues or deadman."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import replace
import os
from pathlib import Path
import socket
import tempfile
import threading
import time

import numpy as np
import pytest

from elesim_protocol.lidar import LidarScan, MAX_LIDAR_POINTS
from elesim_robot.go2.lidar_cloud import LidarConfig
from elesim_robot.go2.lidar_ipc import LidarClient, LidarServer
from elesim_robot.go2.unitree_ipc import UnitreeBridgeServer, UnitreeIpcClient
from .test_unitree_ipc import FakeBackend, _settings, _stop_server, _wait


_UID = os.geteuid()
_DEADMAN = .12
_MOVE = (.2, -.1, .1)
_ZERO = (0., 0., 0.)


class _Backend(FakeBackend):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.sensor = None
        self.sensor_identity = None

    def start_lidar(self, *, boot_id, expected_uid):
        assert self.started.is_set()
        self.sensor_identity = boot_id, expected_uid
        sensor = LidarServer(self.config.lidar_socket_path, expected_uid=expected_uid, boot_id=boot_id)
        sensor.start()
        self.sensor = sensor

    def stop(self):
        if self.sensor is not None:
            self.sensor.close()
        super().stop()


@contextmanager
def _bridge(*, enabled=True, occupied=False):
    # Keep both UNIX paths short regardless of the checkout location.
    with tempfile.TemporaryDirectory(prefix="bridge-") as root:
        control = Path(root) / "control.sock"
        config, safety = _settings(control, deadman=_DEADMAN)
        if enabled:
            profile = LidarConfig("test", tuple(np.eye(4).ravel()), 0., .001, False, "dt", "s")
            config = replace(config, lidar=profile)
        sensor = Path(config.lidar_socket_path)
        if occupied:
            sensor.write_bytes(b"existing file")
        ready, stop = threading.Event(), threading.Event()
        backend = _Backend(config)
        server = UnitreeBridgeServer(config, safety, backend, expected_client_uid=_UID,
                                     on_ready=ready.set)
        thread = threading.Thread(target=server.serve_forever, args=(stop,), daemon=True)
        client = UnitreeIpcClient(config, safety, expected_server_uid=_UID)
        thread.start()
        try:
            assert ready.wait(2.)
            client.start()
            assert client.bridge_boot_id
            if enabled:
                assert backend.sensor_identity == (client.bridge_boot_id, _UID)
            else:
                assert backend.sensor_identity is None and not sensor.exists()
            yield backend, client
        finally:
            client.stop()
            _stop_server(stop, thread)
        assert backend.stopped.is_set() and backend.velocities[-1][:3] == _ZERO
        assert not control.exists()
        if occupied:
            assert sensor.read_bytes() == b"existing file"
        else:
            assert not sensor.exists()


@contextmanager
def _stalled_sensor(backend):
    # The first 1 MiB frame exceeds the stream send buffer. Keep submitting
    # while Robot issues commands, without ever consuming a byte of this frame.
    boot, _ = backend.sensor_identity
    template = LidarScan("unitree", boot, 0, 1., backend.config.lidar.calibration_id, np.eye(4),
                         np.ones((MAX_LIDAR_POINTS, 3), np.float32), 1., "sensor", .001,
                         np.zeros(MAX_LIDAR_POINTS, np.float32))
    stop = threading.Event()

    def produce():
        seq = 0
        while not stop.is_set():
            seq += 1
            now = time.time()
            backend.sensor.submit(replace(template, seq=seq, ts=now, raw_time_s=now))
            stop.wait(.002)

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(1.)
        peer.connect(backend.config.lidar_socket_path)
        producer = threading.Thread(target=produce, daemon=True)
        producer.start()
        try:
            assert peer.recv(1, socket.MSG_PEEK)
            _wait(lambda: backend.sensor.diagnostics["replaced"] > 0)
            yield peer
        finally:
            stop.set()
            producer.join(1.)
            assert not producer.is_alive()


def _check_control(backend, client, velocity):
    backend.sample = replace(backend.sample, timestamp_s=backend.sample.timestamp_s + 1.)
    client.set_velocity(*velocity)
    _wait(lambda: backend.velocities and backend.velocities[-1][:3] == velocity)
    _wait(lambda: client.tick_cmd() is None and client.latest_state() == backend.sample)
    assert client.connected


@pytest.mark.parametrize("disconnect", [False, True])
def test_sensor_backpressure_and_disconnect_leave_control_and_heartbeat_live(disconnect):
    with _bridge() as (backend, client), _stalled_sensor(backend) as peer:
        _check_control(backend, client, _MOVE)
        if disconnect:
            peer.close()
        _wait(lambda: not backend.sensor.diagnostics["connected"])
        if not disconnect:
            assert backend.sensor.diagnostics["errors"] > 0
        _check_control(backend, client, (.1, 0., 0.))
        # The control handshake is still current after the sensor reconnect.
        received = threading.Event()
        with closing(LidarClient(backend.config.lidar_socket_path, expected_uid=_UID,
                                 boot_id=client.bridge_boot_id, on_scan=lambda _: received.set())) as reader:
            reader.start()
            assert received.wait(2.)
        _check_control(backend, client, _MOVE)
        assert not any(v[:3] == _ZERO for v in backend.velocities)
        client.stop()
        _wait(lambda: backend.velocities[-1][:3] == _ZERO)


@pytest.mark.parametrize("disconnect", [False, True])
def test_sensor_load_cannot_keep_motion_alive_after_control_loss(disconnect):
    with _bridge() as (backend, client), _stalled_sensor(backend):
        client._heartbeat_stop.set()
        client._heartbeat_thread.join(.2)
        assert not client._heartbeat_thread.is_alive()
        client.set_velocity(*_MOVE)
        _wait(lambda: any(v[:3] == _MOVE for v in backend.velocities))
        moving = next(v[3] for v in backend.velocities if v[:3] == _MOVE)
        if disconnect:
            client._disconnect()
        _wait(lambda: backend.velocities[-1][:3] == _ZERO)
        stopped = backend.velocities[-1][3]
        assert stopped - moving <= _DEADMAN + 1. / backend.config.cmd_hz + .04
        assert backend.sensor.diagnostics["submitted"] > 1


@pytest.mark.parametrize("enabled", [False, True])
def test_disabled_or_failed_sensor_listener_cannot_prevent_control_start_or_cleanup(enabled):
    with _bridge(enabled=enabled, occupied=enabled) as (backend, client):
        assert backend.sensor is None
        _check_control(backend, client, _MOVE)
