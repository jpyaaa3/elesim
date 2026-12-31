"""One-way scan stream from the Unitree bridge to Robot on a separate UDS.

Local v1 uses little endian. The fixed prefix gives magic, version, flags,
total header bytes, point payload bytes, point count, sequence, capture Unix
seconds, raw seconds, clock uncertainty, monotonic handoff seconds, the control
boot UUID in hex and two UTF-8 byte counts. The rest of the header is row-major
T_BL (16 float64), calibration ID and clock label. The payload is contiguous
XYZ triples and optionally one time offset per point, all float32.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import select
import socket
import stat
import struct
import threading
import time
from typing import Callable

import numpy as np

from elesim_protocol.lidar import LidarScan, MAX_LIDAR_POINTS, validate_scan
from .unitree_ipc_protocol import peer_credentials


_MAGIC = b"ELDR"
_VERSION = 1
_HEADER = struct.Struct("<4sBBHIIQ4d32sHH")
_MOUNT_BYTES = 16 * 8
_OFFSETS, _DESKEWED = 1, 2
_AGE = .5
_POLL = .05
_JOIN = .25


def _fresh(capture: float, handoff: float, uncertainty: float) -> None:
    if not (-min(uncertainty, .010) <= time.time() - capture <= _AGE
            and 0 <= time.monotonic() - handoff <= _AGE):
        raise ValueError("stale or future LiDAR scan")


def _encode(scan: LidarScan, handoff: float) -> bytes:
    validate_scan(scan)
    _fresh(scan.ts, handoff, scan.uncertainty_s)
    cal = scan.calibration_id.encode("utf-8")
    clock = scan.clock_kind.encode("utf-8")
    mount = scan.body_from_lidar.astype("<f8", copy=False).tobytes()
    points = scan.xyz_m.astype("<f4", copy=False).tobytes()
    flags = _DESKEWED if scan.deskewed else 0
    offsets = b""
    if scan.point_time_s is not None:
        flags = _OFFSETS
        offsets = scan.point_time_s.astype("<f4", copy=False).tobytes()
    header = _HEADER.pack(
        _MAGIC, _VERSION, flags, _HEADER.size + len(mount) + len(cal) + len(clock),
        len(points) + len(offsets), len(scan.xyz_m), scan.seq, scan.ts, scan.raw_time_s,
        scan.uncertainty_s, handoff, scan.source_boot_id.encode("ascii"), len(cal), len(clock))
    return b"".join((header, mount, cal, clock, points, offsets))


def _read(sock, n, deadline, stop):
    block = bytearray(n)
    view = memoryview(block)
    while view:
        left = deadline - time.monotonic()
        if left <= 0 or stop.is_set():
            raise TimeoutError("incomplete LiDAR frame")
        sock.settimeout(min(left, _POLL))
        try:
            count = sock.recv_into(view)
        except socket.timeout:
            continue
        if not count:
            raise ConnectionError("LiDAR stream closed")
        view = view[count:]
    return block


def _receive(sock, boot, stop):
    fixed = _read(sock, _HEADER.size, time.monotonic() + _AGE, stop)
    (magic, version, flags, header_size, size, count, seq, ts, raw, uncertainty,
     handoff, identity, cal_size, clock_size) = _HEADER.unpack(fixed)
    if (magic != _MAGIC or version != _VERSION or flags not in (0, _OFFSETS, _DESKEWED)
            or identity != boot.encode("ascii") or not 1 <= cal_size <= 128
            or not 1 <= clock_size <= 32 or not 1 <= count <= MAX_LIDAR_POINTS
            or header_size != _HEADER.size + _MOUNT_BYTES + cal_size + clock_size
            or size != count * (16 if flags == _OFFSETS else 12)):
        raise ValueError("invalid LiDAR header or bridge boot")
    _fresh(ts, handoff, uncertainty)
    # All byte counts are now bounded, including at most 1 MiB of point data.
    block = _read(sock, header_size - _HEADER.size + size, handoff + _AGE, stop)
    mount = np.frombuffer(block, "<f8", count=16).reshape(4, 4)
    start = _MOUNT_BYTES + cal_size
    cal = block[_MOUNT_BYTES:start].decode("utf-8")
    clock = block[start:start+clock_size].decode("utf-8")
    values = np.frombuffer(block, "<f4", offset=start+clock_size)
    scan = LidarScan("unitree", boot, seq, ts, cal, mount, values[:count*3].reshape(count, 3),
                     raw, clock, uncertainty, values[count*3:] if flags == _OFFSETS else None,
                     flags == _DESKEWED)
    return validate_scan(scan), handoff


class _Endpoint:
    def __init__(self, path: str, *, expected_uid: int, boot_id: str):
        if not isinstance(path, str) or not os.path.isabs(path) or "\0" in path:
            raise ValueError("expected an absolute LiDAR socket path")
        if type(expected_uid) is not int or not 0 <= expected_uid < 2**32 - 1:
            raise ValueError("expected a numeric peer UID")
        if not isinstance(boot_id, str) or not re.fullmatch("[0-9a-f]{32}", boot_id):
            raise ValueError("expected the Unitree control boot UUID in hex")
        self._path = Path(path)
        self._uid, self._boot = expected_uid, boot_id
        self._stop = threading.Event()
        self._thread = None
        self._active = None
        self._last = (-1, 0., 0., 0.)
        self._stats = dict(connected=False, connections=0, submitted=0, replaced=0,
                           sent=0, received=0, gaps=0, rejected=0, errors=0, last_error="")

    @property
    def diagnostics(self):
        return self._stats.copy()

    def _error(self, exc):
        rejected = isinstance(exc, (ValueError, TypeError, PermissionError, OverflowError))
        self._stats["rejected" if rejected else "errors"] += 1
        self._stats["last_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"

    def _admit(self, scan, handoff):
        # These watermarks survive stream reconnects for this control boot.
        seq, ts, raw, sent = self._last
        if (scan.source_id != "unitree" or scan.source_boot_id != self._boot
                or scan.seq <= seq or scan.ts <= ts or scan.raw_time_s <= raw or handoff <= sent):
            raise ValueError("unexpected LiDAR identity or scan order")
        _fresh(scan.ts, handoff, scan.uncertainty_s)
        if seq >= 0:
            self._stats["gaps"] += scan.seq - seq - 1
        self._last = (scan.seq, scan.ts, scan.raw_time_s, handoff)

    def _peer(self, sock):
        if peer_credentials(sock).uid != self._uid:
            raise PermissionError("LiDAR socket peer UID mismatch")
        self._active = sock
        self._stats["connected"] = True
        self._stats["connections"] += 1

    def _run(self):
        while not self._stop.is_set():
            try:
                self._session()
            except Exception as exc:
                if not self._stop.is_set():
                    self._error(exc)
            finally:
                self._active = None
                self._stats["connected"] = False
            self._stop.wait(_POLL)

    def start(self) -> None:
        if self._stop.is_set():
            raise RuntimeError("LiDAR endpoint closed")
        if self._thread is None:
            worker = threading.Thread(target=self._run, name=type(self).__name__, daemon=True)
            worker.start()
            self._thread = worker

    def close(self) -> None:
        self._stop.set()
        active = self._active
        if active is not None:
            try:
                active.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(_JOIN)


class LidarServer(_Endpoint):
    """Bridge producer. Only the dedicated worker validates and writes arrays."""

    def __init__(self, path: str, *, expected_uid: int, boot_id: str):
        super().__init__(path, expected_uid=expected_uid, boot_id=boot_id)
        self._owned = self._listener = self._latest = None
        self._ready = threading.Condition()
        self._stats["dropped_on_disconnect"] = 0

    def start(self) -> None:
        if self._thread is not None or self._stop.is_set():
            return super().start()
        self._path.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            # bind fails on any existing entry, including another live daemon.
            self._listener.bind(str(self._path))
            owned = self._path.lstat()
            if not stat.S_ISSOCK(owned.st_mode) or owned.st_uid != os.geteuid():
                raise PermissionError("LiDAR socket ownership changed")
            self._owned = owned
            os.chmod(self._path, 0o660)
            self._listener.listen(1)
            self._listener.settimeout(_POLL)
            super().start()
        except Exception:
            self.close()
            raise

    def submit(self, scan: LidarScan) -> bool:
        """Offer a scan without waiting for IO. Do not mutate submitted arrays."""
        if self._thread is None or self._stop.is_set():
            return False
        if (not isinstance(scan, LidarScan) or scan.source_id != "unitree"
                or scan.source_boot_id != self._boot):
            self._error(ValueError("wrong LiDAR source or boot"))
            return False
        if (not isinstance(scan.xyz_m, np.ndarray) or scan.xyz_m.ndim != 2
                or scan.xyz_m.shape[1] != 3 or not 1 <= len(scan.xyz_m) <= MAX_LIDAR_POINTS
                or not isinstance(scan.body_from_lidar, np.ndarray)
                or scan.body_from_lidar.shape != (4, 4)
                or (scan.point_time_s is not None and
                    (not isinstance(scan.point_time_s, np.ndarray)
                     or scan.point_time_s.shape != (len(scan.xyz_m),)))):
            self._error(ValueError("invalid LiDAR array sizes"))
            return False
        if not self._ready.acquire(blocking=False):
            return False
        try:
            self._stats["submitted"] += 1
            self._stats["replaced"] += self._latest is not None
            self._latest = (scan, time.monotonic())
            self._ready.notify()
            return True
        finally:
            self._ready.release()

    def _session(self):
        while not self._stop.is_set():
            try:
                sock, _ = self._listener.accept()
                break
            except socket.timeout:
                continue
        else:
            return
        with sock:
            self._peer(sock)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
            sock.settimeout(.15)
            while not self._stop.is_set():
                if select.select([sock], [], [], 0.)[0]:
                    # EOF or reverse-direction traffic. No commands are accepted.
                    return
                with self._ready:
                    if self._latest is None:
                        self._ready.wait(_POLL)
                        continue
                    (scan, handoff), self._latest = self._latest, None
                try:
                    packet = _encode(scan, handoff)
                    self._admit(scan, handoff)
                except Exception as exc:
                    self._error(exc)
                    continue
                try:
                    sock.sendall(packet)
                except OSError:
                    # A partial write invalidates this stream. Its waiting
                    # scan has also aged behind the stalled write and could
                    # expire in the next reader ahead of fresh observations.
                    # Clear only that slot before advertising the disconnect.
                    with self._ready:
                        if self._latest is not None:
                            self._latest = None
                            self._stats["dropped_on_disconnect"] += 1
                    raise
                self._stats["sent"] += 1

    def close(self) -> None:
        super().close()
        self._latest = None
        if self._listener is not None:
            self._listener.close()
        if self._owned is not None:
            try:
                current = self._path.lstat()
                if stat.S_ISSOCK(current.st_mode) and os.path.samestat(current, self._owned):
                    self._path.unlink()
            except FileNotFoundError:
                pass
            finally:
                self._owned = None


class LidarClient(_Endpoint):
    """Robot consumer. A connection never establishes a new trusted boot."""

    def __init__(self, path: str, *, expected_uid: int, boot_id: str,
                 on_scan: Callable[[LidarScan], None]):
        super().__init__(path, expected_uid=expected_uid, boot_id=boot_id)
        if not callable(on_scan):
            raise TypeError("expected a LiDAR callback")
        self._on_scan = on_scan

    def _session(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(_POLL)
            sock.connect(str(self._path))
            self._peer(sock)
            while not self._stop.is_set():
                if not select.select([sock], [], [], _POLL)[0]:
                    continue
                scan, handoff = _receive(sock, self._boot, self._stop)
                self._admit(scan, handoff)
                if not self._stop.is_set():
                    self._on_scan(scan)
                    self._stats["received"] += 1
