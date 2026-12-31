"""Loopback-only LiDAR publication experiment for measure_slam_step.

The sensor thread still admits each scan under LidarWorker's epoch fence.
It owns one request until the DDS call returns or the writer is reaped.
Only the ordinary Sim endpoint's LiDAR publisher lives in the spawned child.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import struct
import threading
import time

import numpy as np

from elesim_protocol import DdsRuntimeSettings
from elesim_protocol.lidar import (
    DdsLidarPublisher, LidarScan, MAX_LIDAR_POINTS, _id, lidar_topic,
)
from elesim_sim.simulation.lidar_process import _receive, _send


_HEADER = 2048
_DTYPES = frozenset(f"{order}f{size}" for order in "<>" for size in (2, 4, 8))
_MAX_PACKET = _HEADER + 1 + 8 * (16 + MAX_LIDAR_POINTS * 4)
_ACK = struct.Struct("!cQ")
_STARTUP_S = 10.
_PUBLISH_S = .75


def _loopback(settings, endpoint, boot, xml):
    if (os.environ.get("ROS_LOCALHOST_ONLY") != "1"
            or not isinstance(settings, DdsRuntimeSettings)
            or settings.rmw_implementation != "rmw_cyclonedds_cpp"
            or settings.network_interface not in ("", "lo")
            or settings.static_peers not in ((), ("127.0.0.1",))
            or not settings.system_id.startswith("slam_step_")
            or endpoint != "sim_" + settings.system_id
            or not settings.vendor_config
            or Path(settings.vendor_config).read_bytes() != xml):
        raise ValueError("expected loopback Sim step probe with the unicast DDS profile")
    return _id(endpoint), _id(boot)


def _check(scan, identity, last_seq, last_stamp):
    if not isinstance(scan, LidarScan):
        raise TypeError("expected LidarScan")
    if (scan.source_id, scan.source_boot_id) != identity:
        raise ValueError("LiDAR publisher identity mismatch")
    if (type(scan.seq) is not int or not last_seq < scan.seq < 2**64
            or type(scan.ts) not in (float, int) or not last_stamp < scan.ts < 2**31):
        raise ValueError("invalid or non-increasing LiDAR sequence or capture time")


def _packet(scan):
    # Transfer the original precision, byte order and values. In particular
    # never round the float64 mount or convert point timing to a Python list.
    matrix, points, offsets = scan.body_from_lidar, scan.xyz_m, scan.point_time_s
    if not isinstance(points, np.ndarray) or not 1 <= len(points) <= MAX_LIDAR_POINTS:
        raise ValueError("invalid point count")
    n = len(points)
    arrays = [(matrix, (4, 4)), (points, (n, 3))]
    if offsets is not None:
        arrays.append((offsets, (n,)))
    for value, shape in arrays:
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype.str not in _DTYPES:
            raise ValueError("invalid LiDAR array layout")
    metadata = [scan.source_id, scan.source_boot_id, scan.seq, scan.ts, _id(scan.calibration_id),
                scan.raw_time_s, _id(scan.clock_kind, 32), scan.uncertainty_s, scan.deskewed, n,
                [value.dtype.str for value, _ in arrays]]
    header = json.dumps(metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(header) > _HEADER:
        raise ValueError("oversize LiDAR metadata")
    return b"".join((header, b"\n", *(value.tobytes() for value, _ in arrays)))


def _scan(packet):
    start = packet.find(b"\n", 0, _HEADER+1) + 1
    if not start or len(packet) > _MAX_PACKET:
        raise ValueError("invalid LiDAR packet")
    source, boot, seq, ts, calibration, raw, clock, uncertainty, deskewed, n, types = json.loads(packet[:start])
    if (type(n) is not int or not 1 <= n <= MAX_LIDAR_POINTS
            or not isinstance(types, list) or len(types) not in (2, 3)
            or any(not isinstance(t, str) or t not in _DTYPES for t in types)):
        raise ValueError("invalid LiDAR array dimensions or dtype")
    arrays = []
    for dtype, size in zip(types, (16, 3*n, n)):
        view = np.frombuffer(packet, dtype, size, start)
        view.setflags(write=False)
        arrays.append(view)
        start += view.nbytes
    if start != len(packet):
        raise ValueError("trailing LiDAR data")
    return LidarScan(source, boot, seq, ts, calibration, arrays[0].reshape(4, 4),
                     arrays[1].reshape(n, 3), raw, clock, uncertainty,
                     arrays[2] if len(types) == 3 else None, deskewed)


def _run(channel, settings, endpoint, boot, xml):
    with channel:
        publisher = None
        try:
            identity = _loopback(settings, endpoint, boot, xml)
            publisher = DdsLidarPublisher(settings=settings, endpoint_id=endpoint, boot_id=boot)
            _send(channel, b"ready")
            last_seq, last_stamp = -1, 0.
            while True:
                scan = _scan(_receive(channel, _MAX_PACKET))
                _check(scan, identity, last_seq, last_stamp)
                # The unmodified encoder validates the mount, clocks, XYZ and
                # point timing before publishing with the ordinary sensor QoS.
                if not publisher.publish(scan):
                    raise RuntimeError("LiDAR publisher closed")
                last_seq, last_stamp = scan.seq, scan.ts
                _send(channel, _ACK.pack(b"P", scan.seq))
        except (EOFError, BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            _send(channel, b"E" + f"{type(exc).__name__}: {exc}".encode("utf8", "replace")[:512])
        finally:
            if publisher is not None:
                publisher.close()


class ProcessWriter:
    """One synchronous offer from the async sensor thread, without retries."""

    def __init__(self, *, settings, endpoint_id, boot_id):
        from workbench.tests.system.smoke_slam_broker import _LOOPBACK

        xml = _LOOPBACK.encode()
        self.identity = _loopback(settings, endpoint_id, boot_id, xml)
        self.endpoint_id, self.settings = endpoint_id, settings
        self.topic = lidar_topic(settings.namespace, endpoint_id)
        self._lock = threading.Lock()
        self._last_seq, self._last_stamp = -1, 0.
        self._channel, peer = socket.socketpair()
        self._process = mp.get_context("spawn").Process(
            target=_run, args=(peer, settings, endpoint_id, boot_id, xml),
            name="step-lidar-dds", daemon=True)
        try:
            with peer:
                self._process.start()
            self._expect(b"ready", time.monotonic()+_STARTUP_S)
        except BaseException:
            self._stop()
            raise

    def _expect(self, expected, deadline):
        reply = _receive(self._channel, 513, deadline)
        if reply.startswith(b"E"):
            raise RuntimeError(reply[1:].decode("utf8", "replace"))
        if reply != expected:
            raise RuntimeError("unexpected LiDAR writer acknowledgement")

    def publish(self, scan):
        with self._lock:
            if self._process is None:
                return False
            _check(scan, self.identity, self._last_seq, self._last_stamp)
            packet = _packet(scan)
            try:
                deadline = time.monotonic() + _PUBLISH_S
                self._channel.settimeout(_PUBLISH_S)
                _send(self._channel, packet)
                self._expect(_ACK.pack(b"P", scan.seq), deadline)
            except BaseException:
                # An unconfirmed write may already be visible. Never resubmit
                # it or leave a late ACK for the next scan or scene.
                self._stop()
                raise
            self._last_seq, self._last_stamp = scan.seq, scan.ts
            return True

    def _stop(self):
        process = self._process
        if process is None:
            return
        self._channel.close()
        if process.pid is not None:
            process.join(.2)
            if process.is_alive():
                process.terminate()
                process.join(.3)
            if process.is_alive():
                process.kill()
                process.join(.3)
            if process.is_alive():
                raise TimeoutError("LiDAR DDS writer did not exit")
        process.close()
        self._process = None

    def close(self):
        with self._lock:
            self._stop()
