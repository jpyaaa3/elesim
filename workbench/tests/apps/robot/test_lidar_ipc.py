"""Real AF_UNIX sockets, independent of ROS and the control channel."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
import socket
import stat
import struct
import tempfile
import threading
import time

import numpy as np
import pytest

from elesim_protocol.lidar import LidarScan, MAX_LIDAR_POINTS
from elesim_robot.go2 import lidar_ipc as ipc
from elesim_robot.go2.unitree_ipc_protocol import new_boot_id


_BOOT = new_boot_id()
_UID = os.geteuid()


@pytest.fixture
def path():
    # Keep sockaddr_un within its platform limit even in a long checkout.
    with tempfile.TemporaryDirectory(prefix="lidar-") as folder:
        yield str(Path(folder) / "sensor.sock")


def _scan(seq=1, n=4, *, offsets=False):
    return LidarScan("unitree", _BOOT, seq, time.time(), "cal-1", np.eye(4),
                     np.ones((n, 3), np.float32), float(seq), "sensor", .002,
                     np.linspace(-.04, 0., n, dtype=np.float32) if offsets else None)


def _server(path, uid=_UID):
    server = ipc.LidarServer(path, expected_uid=uid, boot_id=_BOOT)
    server.start()
    return closing(server)


def _client(path, callback, uid=_UID):
    client = ipc.LidarClient(path, expected_uid=uid, boot_id=_BOOT, on_scan=callback)
    client.start()
    return closing(client)


def _wait(condition, timeout=2.):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "LiDAR IPC timeout"
        time.sleep(.003)


def _listener(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(path)
    sock.listen(1)
    sock.settimeout(2.)
    return sock


def _packet(seq):
    return ipc._encode(_scan(seq), time.monotonic())


def test_max_scan_and_deskewed_round_trip_latest_before_connect(path):
    received = []
    with _server(path) as server:
        assert stat.S_IMODE(os.lstat(path).st_mode) == 0o660
        assert server.submit(_scan())
        sample = _scan(2, MAX_LIDAR_POINTS, offsets=True)
        assert server.submit(sample)
        assert server.diagnostics["replaced"] == 1
        with _client(path, received.append) as client:
            _wait(lambda: len(received) == 1)
            scan, = received
            assert (scan.seq, scan.ts, scan.raw_time_s) == (2, sample.ts, sample.raw_time_s)
            assert (scan.source_id, scan.source_boot_id) == ("unitree", _BOOT)
            assert scan.calibration_id == sample.calibration_id and not scan.deskewed
            assert scan.clock_kind == sample.clock_kind and scan.uncertainty_s == .002
            np.testing.assert_array_equal(scan.xyz_m, sample.xyz_m)
            np.testing.assert_array_equal(scan.point_time_s, sample.point_time_s)
            np.testing.assert_array_equal(scan.body_from_lidar, sample.body_from_lidar)
            assert server.submit(replace(_scan(3), deskewed=True))
            _wait(lambda: client.diagnostics["received"] == 2)
            assert received[-1].deskewed and received[-1].point_time_s is None
            assert server.diagnostics["sent"] == 2
    assert not Path(path).exists() and not server.submit(_scan(4))
    server.close()
    client.close()


def test_server_validates_identity_age_data_and_order_without_poisoning_stream(path):
    received = []
    with _server(path) as server, _client(path, received.append):
        first = _scan()
        assert server.submit(first)
        _wait(lambda: len(received) == 1)
        for bad in (replace(_scan(2), source_id="sim"), replace(_scan(2), source_boot_id=new_boot_id())):
            assert not server.submit(bad)
        for bad in (_scan(1), replace(_scan(2), ts=first.ts), replace(_scan(2), raw_time_s=1.),
                    replace(_scan(2), ts=time.time()-1.), replace(_scan(2), ts=time.time()+1.),
                    replace(_scan(2), uncertainty_s=float("nan")),
                    replace(_scan(2, offsets=True), deskewed=True),
                    replace(_scan(2), xyz_m=np.full((2, 3), np.inf)), _scan(2, MAX_LIDAR_POINTS+1)):
            previous = server.diagnostics["rejected"]
            server.submit(bad)
            _wait(lambda: server.diagnostics["rejected"] > previous)
        assert server.submit(_scan(2))
        _wait(lambda: len(received) == 2)
        assert [s.seq for s in received] == [1, 2]


def test_idle_peer_survives_frame_deadline_and_counts_scan_gaps(path):
    received = []
    with _server(path) as server, _client(path, received.append) as client:
        assert server.submit(_scan())
        _wait(lambda: len(received) == 1)
        time.sleep(.65)
        assert server.submit(_scan(5))
        _wait(lambda: len(received) == 2)
        assert [s.seq for s in received] == [1, 5]
        for endpoint in (client, server):
            assert endpoint.diagnostics["connections"] == 1
            assert endpoint.diagnostics["gaps"] == 3


def test_clock_uncertainty_only_extends_unix_capture_and_never_exceeds_10_ms(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(ipc, "time", SimpleNamespace(time=lambda: 100., monotonic=lambda: 10.))
    ipc._fresh(100.001, 9.51, .002)
    ipc._fresh(100.009, 10., .1)
    for args in ((100.001, 10., 0.), (100.003, 10., .002), (100.011, 10., 1.),
                 (99.499, 10., 1.), (100., 10.001, 1.), (100., 9.499, 1.)):
        with pytest.raises(ValueError, match="stale or future"):
            ipc._fresh(*args)


@pytest.mark.parametrize("bad_server", [False, True])
def test_both_sides_verify_peer_uid(path, bad_server):
    received = []
    with (_server(path, _UID if bad_server else _UID+1) as server,
          _client(path, received.append, _UID+1 if bad_server else _UID) as client):
        server.submit(_scan())
        rejecting = client if bad_server else server
        _wait(lambda: rejecting.diagnostics["rejected"] > 0)
        assert not received and "UID mismatch" in rejecting.diagnostics["last_error"]


def test_fixed_little_endian_v1_and_partial_stream_frames(path):
    received = []
    with _listener(path) as listener, _client(path, received.append):
        sock, _ = listener.accept()
        with sock:
            packet = _packet(1)
            header = struct.unpack_from("<4sBBHIIQ4d32sHH", packet)
            assert header[:7] == (b"ELDR", 1, 0, 92+128+5+6, 48, 4, 1)
            assert header[-3:] == (_BOOT.encode("ascii"), 5, 6)
            assert packet[header[3]:] == struct.pack("<12f", *([1.] * 12))
            sock.sendall(packet[:11])
            time.sleep(.01)
            assert not received
            sock.sendall(packet[11:-2])
            time.sleep(.01)
            assert not received
            sock.sendall(packet[-2:] + _packet(2))
            _wait(lambda: len(received) == 2)
            assert [s.seq for s in received] == [1, 2]


def _tamper(packet, field, value):
    fields = list(ipc._HEADER.unpack_from(packet))
    fields[field] = value
    return ipc._HEADER.pack(*fields) + packet[ipc._HEADER.size:]


@pytest.mark.parametrize("field,value", [
    (0, b"FAKE"), (1, 2), (2, 3), (2, 128), (3, 65535), (4, 2**32-1),
    (5, 0), (5, MAX_LIDAR_POINTS+1), (7, 1.), (7, float("nan")), (8, float("inf")),
    (9, -.01), (10, 1.), (10, float("nan")), (11, new_boot_id().encode("ascii")),
    (12, 129), (13, 33),
])
def test_reject_untrusted_header_before_publish(path, field, value):
    received = []
    with _listener(path) as listener, _client(path, received.append) as client:
        sock, _ = listener.accept()
        with sock:
            sock.sendall(_tamper(_packet(1), field, value))
            _wait(lambda: client.diagnostics["rejected"] == 1)
        assert not received


def test_bad_body_truncation_and_replay_cannot_advance_reconnected_client(path):
    received = []
    with _listener(path) as listener, _client(path, received.append) as client:
        sock, _ = listener.accept()
        with sock:
            sock.sendall(_packet(1))
            _wait(lambda: len(received) == 1)
            sock.sendall(_packet(2)[:-10])
        _wait(lambda: client.diagnostics["errors"] > 0)
        for edit in (lambda p: p[:-4] + struct.pack("<f", float("nan")),
                     lambda p: _tamper(p, 6, 1),
                     lambda p: _tamper(p, 7, received[0].ts),
                     lambda p: _tamper(p, 8, 1.)):
            sock, _ = listener.accept()
            with sock:
                previous = client.diagnostics["rejected"]
                sock.sendall(edit(_packet(2)))
                _wait(lambda: client.diagnostics["rejected"] > previous)
        sock, _ = listener.accept()
        with sock:
            sock.sendall(_packet(2))
            _wait(lambda: len(received) == 2 or client.diagnostics["rejected"] > 4)
            assert len(received) == 2, client.diagnostics
        assert [s.seq for s in received] == [1, 2]


def test_deadline_applies_across_partial_payload_and_disconnect(path):
    received = []
    with _listener(path) as listener, _client(path, received.append) as client:
        sock, _ = listener.accept()
        with sock:
            sock.sendall(_packet(1)[:-1])
            _wait(lambda: client.diagnostics["errors"] == 1)
            assert "incomplete" in client.diagnostics["last_error"]
        sock, _ = listener.accept()
        with sock:
            sock.sendall(_packet(2))
            _wait(lambda: len(received) == 1)
            assert received[0].seq == 2


def test_stalled_receiver_does_not_block_submit_and_fresh_peer_recovers(path, monkeypatch):
    receive = ipc._receive

    def delayed_old_frame(*args):
        scan, handoff = receive(*args)
        if scan.seq < 2002:
            # A descheduled reader may resume after a queued pre-timeout
            # frame expires, losing any following scan on the same stream.
            time.sleep(max(0., handoff + ipc._AGE - time.monotonic()))
        return scan, handoff

    monkeypatch.setattr(ipc, "_receive", delayed_old_frame)
    received = []
    sample = _scan(n=MAX_LIDAR_POINTS, offsets=True)
    with _server(path) as server:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stalled:
            stalled.settimeout(2.)
            stalled.connect(path)
            _wait(lambda: server.diagnostics["connected"])
            assert server.submit(sample)
            # Ensure the first send is in progress before filling the slot.
            assert stalled.recv(1, socket.MSG_PEEK)
            for i in range(2, 2002):
                server.submit(replace(sample, seq=i, ts=time.time(), raw_time_s=float(i)))
            assert server.diagnostics["replaced"] > 0
            _wait(lambda: server.diagnostics["errors"] > 0)
            assert server.diagnostics["dropped_on_disconnect"] == 1
        with _client(path, received.append) as client:
            _wait(lambda: server.diagnostics["connections"] >= 2)
            assert server.submit(_scan(2002))
            try:
                _wait(lambda: received and received[-1].seq == 2002)
            except AssertionError as exc:
                raise AssertionError((server.diagnostics, client.diagnostics)) from exc
            assert [sample.seq for sample in received] == [2002]


def test_client_callback_failure_does_not_replay_or_block_shutdown(path):
    calls = []
    release = threading.Event()

    def callback(scan):
        calls.append(scan.seq)
        if len(calls) == 1:
            raise RuntimeError("x" * 4096)
        release.wait(3.)

    with _server(path) as server, _client(path, callback) as client:
        try:
            assert server.submit(_scan())
            _wait(lambda: client.diagnostics["errors"] > 0)
            assert len(client.diagnostics["last_error"]) <= 192
            _wait(lambda: server.diagnostics["connections"] >= 2)
            assert server.submit(_scan(2))
            _wait(lambda: len(calls) == 2)
            start = time.monotonic()
            client.close()
            assert time.monotonic() - start < 1.
            assert calls == [1, 2]
        finally:
            release.set()


def test_existing_and_replaced_paths_are_never_removed(path):
    target = Path(path)
    target.write_text("preserve me")
    with pytest.raises(OSError):
        _server(path)
    assert target.read_text() == "preserve me"
    target.unlink()
    with _listener(path):
        with pytest.raises(OSError):
            _server(path)
        assert target.is_socket()
    target.unlink()
    with _server(path) as server:
        target.unlink()
        with _listener(path):
            server.close()
            assert target.is_socket()


@pytest.mark.parametrize("path,uid,boot", [
    ("relative/path", _UID, _BOOT), ("/x\0y", _UID, _BOOT), ("/x", True, _BOOT),
    ("/x", -1, _BOOT), ("/x", _UID, "not-a-boot"), ("/x", _UID, "A"*32),
])
def test_invalid_configuration(path, uid, boot):
    with pytest.raises(ValueError):
        ipc.LidarServer(path, expected_uid=uid, boot_id=boot)
