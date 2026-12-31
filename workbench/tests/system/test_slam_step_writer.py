"""Exercise the actual socket, spawn and failure barriers without starting ROS."""
from dataclasses import replace
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pytest

from elesim_protocol import DdsRuntimeSettings
from elesim_protocol.lidar import LidarScan, MAX_LIDAR_POINTS, validate_scan
from workbench.tests.system import slam_step_writer as writer
from workbench.tests.system.smoke_slam_broker import _LOOPBACK


def _sample(seq=0, n=1440):
    mount = np.eye(4)
    mount[0, 3] = np.nextafter(.314, 1.)
    xyz = np.full((n, 6), .1, dtype=np.float32)[:, ::2]
    xyz[:, 1] = -0.
    timing = np.linspace(-.02, 0., n, dtype=">f8") if seq else None
    return LidarScan("sim_slam_step_test", "boot", seq, 1781000000.0123456 + seq, "calibration",
                     mount, xyz, 23.45 + seq, "sim_wall", .0001, timing, not seq)


def _equal(actual, expected):
    for name in vars(expected):
        a, b = getattr(actual, name), getattr(expected, name)
        if isinstance(b, np.ndarray):
            assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())
            assert not a.flags.writeable
        else:
            assert a == b


@pytest.mark.parametrize("seq,n", [(0, 1), (2, MAX_LIDAR_POINTS)])
def test_packet_is_exact_and_does_not_alias_source(seq, n):
    original = _sample(seq, n)
    payload = writer._packet(original)
    original.xyz_m.fill(9.)
    _equal(validate_scan(writer._scan(payload)), _sample(seq, n))


def test_parser_bounds_before_array_construction():
    scan = _sample()
    payload = writer._packet(scan)
    for bad in (payload[:-1], payload+b"!", b"{}\n", b"x"*3000, b"\x80\x05\n"):
        with pytest.raises(ValueError):
            writer._scan(bad)
    header, binary = payload.split(b"\n", 1)
    for count, types in [(MAX_LIDAR_POINTS+1, ["<f8", "<f4"]), (True, ["<f8", "<f4"]),
                         (1440, ["O", "<f4"]), (1440, ["<f8"])]:
        modified = json.loads(header)[:-2] + [count, types]
        with pytest.raises(ValueError):
            writer._scan(json.dumps(modified).encode() + b"\n" + binary)
    for bad in (replace(scan, xyz_m=np.empty((MAX_LIDAR_POINTS+1, 3))),
                replace(scan, xyz_m=np.ones((2, 3), dtype=object)),
                replace(scan, point_time_s=np.zeros(5))):
        with pytest.raises(ValueError):
            writer._packet(bad)


class _FakeDDS:
    def __init__(self, *, settings, endpoint_id, boot_id):
        assert endpoint_id == "sim_" + settings.system_id
        assert boot_id == "boot"
        if settings.system_id == "slam_step_startup":
            raise RuntimeError("startup failed")

    def publish(self, scan):
        if scan.calibration_id == "hang":
            time.sleep(20.)
        if scan.calibration_id == "crash":
            os._exit(13)
        if scan.calibration_id == "closed":
            return False
        _equal(validate_scan(scan), _sample(scan.seq))
        return True

    def close(self):
        pass


def _spawn_fake(channel, *args):
    writer.DdsLidarPublisher = _FakeDDS
    writer._run(channel, *args)


def _wrong_ack(channel, *args):
    with channel:
        writer._send(channel, b"ready")
        writer._receive(channel, writer._MAX_PACKET)
        writer._send(channel, writer._ACK.pack(b"P", 42))


@pytest.fixture
def options(monkeypatch, tmp_path):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setattr(writer, "_run", _spawn_fake)
    xml = tmp_path/"dds.xml"
    xml.write_text(_LOOPBACK)
    settings = DdsRuntimeSettings(system_id="slam_step_test", domain_id=187, discovery_mode="static",
                                  network_interface="lo", static_peers=("127.0.0.1",), vendor_config=str(xml))
    return dict(settings=settings, endpoint_id="sim_slam_step_test", boot_id="boot")


def test_reject_remote_or_unrelated_configuration_before_spawn(options, tmp_path, monkeypatch):
    for change in (dict(network_interface="eth0"), dict(static_peers=("10.0.0.1",)),
                   dict(system_id="other"), dict(vendor_config="")):
        bad = dict(options, settings=replace(options["settings"], **change))
        with pytest.raises(ValueError, match="loopback"):
            writer.ProcessWriter(**bad)
    with pytest.raises(ValueError, match="loopback"):
        writer.ProcessWriter(**dict(options, endpoint_id="robot_slam_step_test"))
    with pytest.raises(ValueError, match="identity"):
        writer.ProcessWriter(**dict(options, boot_id=""))
    (tmp_path/"dds.xml").write_text(_LOOPBACK.replace("127.0.0.1", "10.0.0.1"))
    with pytest.raises(ValueError, match="loopback"):
        writer.ProcessWriter(**options)
    (tmp_path/"dds.xml").write_text(_LOOPBACK)
    monkeypatch.delenv("ROS_LOCALHOST_ONLY")
    with pytest.raises(ValueError, match="loopback"):
        writer.ProcessWriter(**options)


def test_ack_order_identity_and_close(options):
    publisher = writer.ProcessWriter(**options)
    pid = publisher._process.pid
    try:
        assert pid != os.getpid() and publisher.publish(_sample())
        for bad in (replace(_sample(1), source_id="other"), replace(_sample(1), source_boot_id="stale"),
                    _sample(), replace(_sample(1), ts=_sample().ts)):
            with pytest.raises(ValueError):
                publisher.publish(bad)
        assert publisher.publish(_sample(2))
    finally:
        publisher.close()
    publisher.close()
    assert publisher.publish(_sample(3)) is False
    assert pid not in {p.pid for p in mp.active_children()}


@pytest.mark.parametrize("fault", ["hang", "crash", "closed", "invalid", "ack"])
def test_failed_publication_reaps_writer_and_disallows_late_ack(options, monkeypatch, fault):
    monkeypatch.setattr(writer, "_PUBLISH_S", .15)
    if fault == "ack":
        monkeypatch.setattr(writer, "_run", _wrong_ack)
    publisher = writer.ProcessWriter(**options)
    pid = publisher._process.pid
    scan = replace(_sample(), calibration_id=fault)
    if fault == "invalid":
        scan.xyz_m[0, 1] = np.nan
    started = time.monotonic()
    try:
        with pytest.raises((TimeoutError, RuntimeError, EOFError, OSError)):
            publisher.publish(scan)
        assert not publisher.publish(_sample(1))
        assert pid not in {p.pid for p in mp.active_children()}
    finally:
        publisher.close()
    assert time.monotonic()-started < 3.


def test_startup_failure_closes_child(options):
    before = {p.pid for p in mp.active_children()}
    settings = replace(options["settings"], system_id="slam_step_startup")
    with pytest.raises(RuntimeError, match="startup failed"):
        writer.ProcessWriter(settings=settings, endpoint_id="sim_slam_step_startup", boot_id="boot")
    assert {p.pid for p in mp.active_children()} <= before
