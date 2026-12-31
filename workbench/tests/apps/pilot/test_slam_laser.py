"""Admit scans independently and pair photos by source time, never arrival time."""
from dataclasses import replace

import numpy as np
import pytest

from elesim_pilot.slam import laser
from elesim_pilot.slam.gravity import GravityPairing
from elesim_pilot.slam.recording import Observation
from elesim_protocol.lidar import LidarScan


def _scan(seq=1):
    return LidarScan("sim", "boot", seq, 12+seq*.04, "laser", np.eye(4),
                     np.ones((70, 3), np.float32), 10+seq*.04, "sim_wall", .001)


def _image(seq, stamp):
    return Observation(seq, stamp, np.ones(4), np.ones((3, 5, 3), np.uint8), np.eye(3))


@pytest.fixture
def rig(monkeypatch, request):
    class Fake:
        def __init__(self, *args, **kwargs):
            self.queue = []
            self.closed = False
            self.identity = kwargs

        def read(self, timeout_s):
            return self.queue.pop(0) if self.queue else None

        def start(self):
            pass

        def close(self):
            self.closed = True

        def recv_latest(self, timeout_ms):
            return self.read(timeout_ms/1000.)

    monkeypatch.setattr(laser, "DdsLidarSubscriber", Fake)
    monkeypatch.setattr(laser, "BrokerSource", Fake)
    options = getattr(request, "param", {})
    value = laser.LidarSource("/left", object(), "sim", "boot", wrist_digest="model",
                              role="sim", **options)
    with pytest.raises(RuntimeError):
        value.read()
    with pytest.raises(RuntimeError):
        _ = value.metadata
    value.start()
    assert value._laser.identity["expected_boot_id"] == "boot"
    assert value._laser.identity["expected_source_id"] == "sim"
    inspection = options.get("inspection", False)
    assert value._camera.identity["color_only"] is not inspection
    assert value._camera.identity["depth_optional"] is inspection
    yield value
    value.close()
    assert value._camera.closed and value._laser.closed


@pytest.mark.parametrize("topic, inspection", [("", True), ("/left", 1), ("/left", "false")])
def test_inspection_requires_explicit_boolean_and_camera(topic, inspection):
    with pytest.raises(ValueError, match="inspection"):
        laser.LidarSource(topic, object(), "sim", "boot", wrist_digest="model",
                          role="sim", inspection=inspection)


def test_default_scan_discards_even_an_unexpected_depth_channel(rig):
    scan = _scan()
    rig._camera.queue.append(replace(_image(2, scan.ts), depth_m=np.ones((3, 5), np.float32)))
    rig._laser.queue.append(scan)
    obs = rig.read(0.)
    assert obs.image_seq == 2 and obs.depth_m is None


@pytest.mark.parametrize("rig", [{"inspection": True}], indirect=True)
def test_inspection_keeps_only_the_paired_photos_depth_and_never_requires_it(rig):
    depth = np.arange(15, dtype=np.float32).reshape(3, 5)
    first = _scan()
    rig._camera.queue.extend([replace(_image(7, first.ts-.007), depth_m=depth+1),
                              replace(_image(8, first.ts+.001), depth_m=depth)])
    assert rig.read(0.) is None
    rig._laser.queue.append(first)
    obs = rig.read(0.)
    assert obs.image_seq == 8 and obs.image_stamp == first.ts+.001
    np.testing.assert_equal(obs.depth_m, depth)
    np.testing.assert_equal(obs.lidar, first.xyz_m)

    second = _scan(2)
    rig._camera.queue.append(_image(9, second.ts))
    rig._laser.queue.append(second)
    obs = rig.read(0.)
    assert obs.seq == 2 and obs.image_seq == 9 and obs.bgr is not None and obs.depth_m is None

    third = _scan(3)
    rig._camera.queue.append(replace(_image(10, third.ts+.0095), depth_m=depth))
    rig._laser.queue.append(third)
    assert rig.read(0.) is None
    obs = rig.drain()
    assert obs.seq == 3 and obs.bgr is None and obs.depth_m is None
    assert rig._stats["matched_images"] == 2


def test_pending_scan_late_photo_and_either_arrival_order(rig):
    first = _scan()
    rig._laser.queue.append(first)
    assert rig.read(0.) is None
    rig._camera.queue.append(_image(77, first.ts+.005))
    a = rig.read(0.)
    assert a.seq == first.seq and a.stamp == first.ts
    assert a.image_seq == 77 and a.image_stamp == first.ts+.005
    assert a.capture_clock.raw_s == first.raw_time_s
    assert a.capture_clock.clock_kind == "sim_wall"
    assert rig.metadata["lidar_calibration"] == "laser"
    second = _scan(2)
    rig._camera.queue.extend([_image(78, second.ts-.008), _image(79, second.ts+.001)])
    assert rig.read(0.) is None
    rig._laser.queue.append(second)
    assert rig.read(0.).image_seq == 79
    assert not rig._photos
    rig._laser.queue.append(_scan(3))
    assert rig.read(0.) is None
    c = rig.drain()
    assert c.seq == 3 and c.bgr is None and c.q is None and c.K is None
    assert rig.drain() is None


def test_reject_uncertain_foreign_stale_or_changed_scans_without_watermark_poisoning(rig):
    rig._laser.queue.append(_scan())
    rig.read(0.)
    rig.drain()
    scan = _scan(2)
    mount = np.eye(4)
    mount[2, 3] = .01
    for bad in (_scan(), replace(scan, source_id="other"), replace(scan, source_boot_id="other"),
                replace(scan, uncertainty_s=.011), replace(scan, clock_kind="other"),
                replace(scan, calibration_id="other"), replace(scan, body_from_lidar=mount),
                replace(scan, ts=123.), replace(scan, raw_time_s=9.), replace(scan, deskewed=True)):
        rig._laser.queue.append(bad)
        assert rig.read(0.) is None and rig.drain() is None
    rig._laser.queue.append(scan)
    rig.read(0.)
    assert rig.drain().seq == 2
    assert rig._stats["rejected"] == 10 and rig._stats["accepted"] == 2


def test_reception_time_bounds_wait_and_cannot_override_clock_uncertainty(rig):
    scan = _scan()
    rig._photos.append((1., _image(44, scan.ts+.0095)))
    rig._admit(scan, 1.)
    assert rig._pair(1.08) is None
    assert rig._pair(1.13).bgr is None
    rig._admit(_scan(2), 1.14)
    rig._photos.append((1.14, _image(45, _scan(2).ts)))
    assert rig._pair(1.71).bgr is None


def test_full_pair_queue_yields_oldest_scan_and_pause_clears_pending(rig):
    for seq in range(1, rig.QUEUE+1):
        rig._laser.queue.append(_scan(seq))
        obs = rig.read(0.)
    assert obs.seq == 1 and obs.bgr is None and len(rig._scans) == rig.QUEUE-1
    rig.discard_pending()
    for seq in range(9):
        rig._camera.queue.append(_image(seq, 22.+seq))
        assert rig.read(0.) is None
    assert len(rig._photos) == rig.QUEUE
    rig.discard_pending()
    assert not rig._photos and rig.drain() is None


def test_camera_gravity_matches_image_sequence_then_returns_scan_index():
    gravity = GravityPairing("sim", "boot")
    obs = replace(_image(10, 12.), image_seq=59, image_stamp=12.001)
    gravity.accept({"slam_gravity": dict(seq=59, stamp=12.001, calibration_id="photo",
                                        up_optical=[0., 0., 1.])},
                   source_id="sim", source_boot_id="boot")
    (seq, up), = gravity.associate(obs, "photo", np.eye(4))
    assert seq == 10
    np.testing.assert_equal(up, [0., 0., 1.])


def test_blackout_shortens_only_after_silence_and_recovers_on_first_photo(rig, monkeypatch):
    now = [4.]
    monkeypatch.setattr(laser, "time", type("Clock", (), {"monotonic": lambda: now[0]}))
    waits = []

    def recv(timeout_ms):
        waits.append(timeout_ms)
        now[0] += timeout_ms/1000.

    rig._laser.recv_latest = recv
    rig._admit(_scan(1), now[0])
    assert rig.read(.2).seq == 1
    assert .12 <= now[0]-4. <= .122
    assert max(waits) <= 2
    waits.clear()
    rig._admit(_scan(2), now[0])
    assert rig.read(.2).seq == 2
    assert 8 <= sum(waits) <= 9
    assert rig._stats["short_wait_scans"] == 1
    # This returning photo is late. It must never attach to the next scan.
    rig._camera.queue.append(_image(1, _scan(2).ts))
    rig._admit(_scan(3), now[0])
    assert rig.read(.02) is None
    rig._camera.queue.append(_image(2, _scan(3).ts))
    assert rig.read(0.).image_seq == 2
    assert rig._stats["matched_images"] == 1


@pytest.mark.parametrize("rig", [{"inspection": True}], indirect=True)
def test_inspection_preserves_optical_wait_during_gaps(rig):
    rig._admit(_scan(1), 1.)
    assert rig._pair(1.13).seq == 1
    rig._admit(_scan(2), 1.14)
    assert rig._pair(1.23) is None
    rig._photos.append((1.24, _image(1, _scan(2).ts)))
    assert rig._pair(1.24).image_seq == 1
