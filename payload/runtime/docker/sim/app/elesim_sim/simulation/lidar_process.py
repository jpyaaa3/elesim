"""Isolate the CPU ray caster from the Sim control loop's interpreter.

The sensor thread owns this object serially. One private socket carries one
request at a time. DDS ownership and all timestamps stay in the parent.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import socket
import struct
import time
from types import SimpleNamespace

import numpy as np


_POSE = ("root_pos", "root_quat_wxyz", "robot_joint_positions", "mock_asset_id",
         "mock_position", "mock_euler_deg", "target_position", "target_quat_wxyz")
_LENGTH = struct.Struct("!I")
_MAX_REPLY = 4 + 180 * 32 * 3 * 4
_MAX_POSE = 16 * 1024
_SCAN_TIMEOUT = 1.


def _send(channel, data):
    channel.sendall(_LENGTH.pack(len(data)) + data)


def _receive(channel, limit, deadline=None, cancelled=None):
    # A readable socket may only contain a partial header or part of the
    # cloud. Use one absolute deadline across all fragments of a reply.
    def read(size):
        data = bytearray(size)
        view = memoryview(data)
        while view:
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0 or (cancelled and cancelled()):
                    raise TimeoutError("LiDAR process timed out or stopped")
                channel.settimeout(min(.1, left) if cancelled else left)
            try:
                count = channel.recv_into(view)
            except socket.timeout:
                continue
            if not count:
                raise EOFError("LiDAR process disconnected")
            view = view[count:]
        return data

    size, = _LENGTH.unpack(read(_LENGTH.size))
    if not 1 <= size <= limit:
        raise RuntimeError("invalid LiDAR message size")
    return read(size)


def _failure(exc):
    return b"E" + f"{type(exc).__name__}: {exc}".encode("utf-8", "replace")[:2048]


def _run(channel, spec, stride):
    """Spawn entry point. Only the immutable model recipe and pose fields cross."""
    with channel:
        try:
            try:
                from .lidar_geometry import LidarGeometry

                geometry = LidarGeometry(spec, stride=stride)
            except Exception as exc:
                _send(channel, _failure(exc))
                return
            mount = np.asarray(geometry.body_from_lidar, dtype="<f8")
            _send(channel, b"READY_V1" + geometry.calibration_id.encode("ascii") + mount.tobytes())
            while True:
                packet = _receive(channel, _MAX_POSE)
                try:
                    sample = SimpleNamespace(**json.loads(packet))
                    points = geometry.scan(sample)
                except Exception as exc:
                    _send(channel, _failure(exc))
                    continue
                _send(channel, b"XYZ1" + points.tobytes())
        except (EOFError, OSError):
            return  # Owner stopped, changed scene or timed out.


class LidarProcess:
    """One geometry instance for one validated scene revision."""

    def __init__(self, spec, *, stride=1, timeout_s=30., cancelled=None):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise TimeoutError("invalid LiDAR process startup deadline")
        deadline = time.monotonic() + timeout_s
        self._channel, peer = socket.socketpair()
        self._process = mp.get_context("spawn").Process(
            target=_run, args=(peer, spec, stride), name="sim-lidar-geometry", daemon=True)
        try:
            with peer:
                self._process.start()
            hello = _receive(self._channel, 4096, deadline, cancelled)
            if hello[0] == ord("E"):
                raise RuntimeError(hello[1:].decode("utf-8", "replace"))
            if not hello.startswith(b"READY_V1") or len(hello) != 72 + 16*8:
                raise RuntimeError("invalid LiDAR process calibration")
            self.calibration_id = hello[8:72].decode("ascii")
            self.body_from_lidar = np.frombuffer(hello, "<f8", offset=72).reshape(4, 4)
            self.body_from_lidar.setflags(write=False)
        except BaseException:
            self.close()
            raise

    def scan(self, sample):
        if self._process is None:
            raise RuntimeError("LiDAR process closed")
        request = json.dumps({key: getattr(sample, key) for key in _POSE},
                             allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(request) > _MAX_POSE:
            raise ValueError("oversize LiDAR pose")
        try:
            deadline = time.monotonic() + _SCAN_TIMEOUT
            self._channel.settimeout(_SCAN_TIMEOUT)
            _send(self._channel, request)
            reply = _receive(self._channel, _MAX_REPLY, deadline)
            if reply.startswith(b"XYZ1") and (len(reply)-4) % 12 == 0:
                return np.frombuffer(reply, np.float32, offset=4).reshape(-1, 3)
            if reply[0] != ord("E"):
                raise RuntimeError("invalid LiDAR process reply")
        except BaseException:
            # Never let a late reply become the next capture's points.
            self.close()
            raise
        raise ValueError(reply[1:].decode("utf-8", "replace"))

    def close(self):
        process = self._process
        if process is None:
            return
        self._channel.close()
        if process.pid is not None:
            process.join(.2)
            if process.is_alive():
                process.terminate()
                process.join(.4)
            if process.is_alive():
                process.kill()
                process.join(.5)
            if process.is_alive():
                raise TimeoutError("LiDAR process did not exit")
        process.close()
        self._process = None
