"""Capture boundary tests with encoded broker messages but no ROS context."""
from dataclasses import replace

import numpy as np
import pytest

from elesim_pilot.slam import source
from elesim_pilot.slam.recording import read_recording, write_recording
from elesim_protocol import (
    CAPABILITY_STREAM_RGBD, MEDIA_KIND_RGBD, MEDIA_SECURITY_NONE, MEDIA_TRANSPORT_DDS,
    EndpointDescriptor, MediaStreamDescriptor, RgbdFrame, RgbdIntrinsics, encoded_frame_from_rgbd,
)


LEFT, RIGHT = "/pilot/rgbd/frame", "/pilot/rgbd/right"
SIM = "f" * 64
ROBOT = "zedm-v1:r180:b63000:" + "a" * 64
Q = (-.04, .3, -.2, .1)
IMAGE = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
DEPTH = np.arange(12, dtype=np.uint16).reshape(3, 4) * 250


def _sample(seq=1, *, calibration=SIM, q=Q, right=False, depth=DEPTH):
    frame = RgbdFrame(
        color_bgr=IMAGE + (50 if right else 0), depth_raw=None if right else depth,
        depth_scale=.001, intrinsics=RgbdIntrinsics(100., 99., 1.2, .7, 4, 3),
        seq=seq, ts=3. + .02 * seq, arm_q=q,
        camera_world_origin=(31., -17., 50.), camera_world_look=(1., 0., 0.),
        camera_world_right=(0., 1., 0.))
    return encoded_frame_from_rgbd(frame, source_id="unit", source_boot_id="boot",
                                   color_codec="raw", depth_codec="zlib", calibration_id=calibration)


@pytest.fixture
def subscribers(monkeypatch):
    opened = {}

    class Subscriber:
        def __init__(self, topic, **kwargs):
            self.kwargs = kwargs
            self.queue, self.timeouts = [], []
            self.closed = False
            self.connected = False
            assert topic not in opened
            opened[topic] = self

        def connect(self):
            self.connected = True

        def recv_latest(self, *, timeout_ms):
            assert self.connected and not self.closed
            self.timeouts.append(timeout_ms)
            return self.queue.pop(0) if self.queue else None

        def close(self):
            self.closed = True

    monkeypatch.setattr(source, "DdsEncodedRgbdSubscriber", Subscriber)
    yield opened
    assert all(s.closed for s in opened.values())


def test_broker_binding_truth_exclusion_and_recording_roundtrip(subscribers, tmp_path):
    settings = object()
    broker = source.BrokerSource(LEFT, settings, "unit", "boot", role="sim", wrist_digest="fk")
    with pytest.raises(RuntimeError):
        broker.read()
    broker.start()
    broker.start()
    sub = subscribers[LEFT]
    assert sub.kwargs["expected_source_id"] == "unit"
    assert sub.kwargs["expected_boot_id"] == "boot"
    assert sub.kwargs["settings"] is settings
    sub.queue.append(_sample())
    frame = broker.read()
    assert frame.stamp == 3.02 and frame.seq == 1
    np.testing.assert_array_equal(frame.q, Q)
    np.testing.assert_array_equal(frame.bgr, IMAGE)
    np.testing.assert_allclose(frame.depth_m, DEPTH * .001)
    assert frame.depth_m.dtype == np.float32
    np.testing.assert_allclose(frame.K, [[100., 0., 1.2], [0., 99., .7], [0., 0., 1.]])
    assert not any("world" in key for key in vars(frame))
    assert broker.metadata["calibration"] == "fk" and broker.camera_calibration == SIM
    assert broker.diagnostics["valid_depth_fraction"] == pytest.approx(11/12)
    write_recording(tmp_path / "record", [frame], **broker.metadata)
    _, observations = read_recording(tmp_path / "record")
    np.testing.assert_array_equal(next(observations).q, frame.q)
    assert broker.read(timeout_s=0) is None and sub.timeouts[-1] == 0
    broker.close()
    broker.close()
    with pytest.raises(RuntimeError):
        broker.start()


def test_no_reuse_of_stale_pose_and_rejection_of_foreign_or_changed_camera(subscribers):
    broker = source.BrokerSource(LEFT, object(), "unit", "boot")
    broker.start()
    second = _sample(2)
    invalid = [replace(second, source_id="other"), replace(second, source_boot_id="other"),
               _sample(2, q=None), _sample(2, depth=None), _sample(1), replace(second, ts=3.),
               _sample(2, calibration=""), _sample(2, calibration="c" * 64),
               replace(second, metadata=replace(second.metadata, fx=120.))]
    subscribers[LEFT].queue.extend([_sample(), *invalid, _sample(3)])
    assert broker.read().seq == 1
    for _ in invalid:
        assert broker.read() is None
    assert broker.read().seq == 3
    assert broker.diagnostics["accepted"] == 2
    assert broker.diagnostics["rejected"] == len(invalid)
    assert broker.diagnostics["gaps"] == 1
    broker.close()


def test_robot_frame_undoes_rotation_and_normalizes_invalid_float_depth(subscribers):
    broker = source.BrokerSource(LEFT, object(), "unit", "boot", role="robot")
    broker.start()
    depth = DEPTH.astype(np.float32)
    depth[0, :3] = [np.inf, np.nan, -1.]
    subscribers[LEFT].queue.extend([_sample(), _sample(calibration=ROBOT, depth=depth)])
    assert broker.read() is None
    frame = broker.read()
    np.testing.assert_array_equal(frame.bgr, IMAGE[::-1, ::-1])
    depth[0, :3] = 0.
    np.testing.assert_allclose(frame.depth_m, depth[::-1, ::-1] * .001)
    np.testing.assert_allclose(frame.K[:2, 2], [1.8, 1.3])
    assert broker.diagnostics["rotate_180"] is True
    broker.close()


def test_stereo_skips_sdk_depth_and_requires_same_grab_and_pose(subscribers):
    broker = source.BrokerSource(LEFT, object(), "unit", "boot", right_topic=RIGHT)
    broker.start()
    subscribers[LEFT].queue.extend([_sample(1, calibration=ROBOT),
                                   replace(_sample(2, calibration=ROBOT), depth_payload=b"no decode"),
                                   _sample(3, calibration=ROBOT, depth=None)])
    subscribers[RIGHT].queue.extend([_sample(2, calibration=ROBOT, right=True),
                                    _sample(3, calibration=ROBOT, right=True, q=(0.,) * 4)])
    assert broker.read() is None
    frame = broker.read()
    assert frame.seq == 2 and frame.depth_m is None and frame.lidar is None
    np.testing.assert_array_equal(frame.bgr, IMAGE[::-1, ::-1])
    np.testing.assert_array_equal(frame.right_bgr, IMAGE[::-1, ::-1] + 50)
    np.testing.assert_array_equal(frame.right_K, frame.K)
    assert broker.metadata["baseline_m"] == .063
    assert broker.read() is None
    assert "conflicting stereo" in broker.diagnostics["last_error"]
    broker.close()
    assert broker.diagnostics["dropped_eyes"] == 1


def test_stereo_pause_discards_unmatched_eye_but_preserves_sequence_guard(subscribers):
    broker = source.BrokerSource(LEFT, object(), "unit", "boot", right_topic=RIGHT)
    broker.start()
    try:
        subscribers[LEFT].queue.append(_sample(1, calibration=ROBOT))
        assert broker.read() is None
        broker.discard_pending()
        assert broker.diagnostics["dropped_eyes"] == 1
        subscribers[RIGHT].queue.append(_sample(1, calibration=ROBOT, right=True))
        assert broker.read() is None
        for side in (LEFT, RIGHT):
            subscribers[side].queue.append(_sample(2, calibration=ROBOT, right=side == RIGHT))
        assert broker.read().seq == 2
        broker.discard_pending()
        subscribers[LEFT].queue.append(_sample(1, calibration=ROBOT))
        assert broker.read() is None and broker.diagnostics["rejected"] == 1
    finally:
        broker.close()


def test_startup_failure_closes_both_dds_contexts(subscribers, monkeypatch):
    broker = source.BrokerSource(LEFT, object(), "unit", "boot", right_topic=RIGHT)
    subscriber = source.DdsEncodedRgbdSubscriber
    connect = subscriber.connect

    def fail_right(self):
        if self is subscribers.get(RIGHT):
            raise RuntimeError("unavailable")
        connect(self)

    monkeypatch.setattr(subscriber, "connect", fail_right)
    with pytest.raises(RuntimeError, match="unavailable"):
        broker.start()
    assert set(subscribers) == {LEFT, RIGHT}
    assert all(sub.closed for sub in subscribers.values())


@pytest.mark.parametrize("options, calibration", [
    ({"rotate_180": False}, ROBOT), ({"baseline_m": .062}, ROBOT),
    ({}, ROBOT.replace("63000", "0")), ({}, SIM), ({}, "untrusted-id"),
    ({}, ROBOT.replace("63000", "99999999")),
])
def test_stereo_refuses_inconsistent_calibration(subscribers, options, calibration):
    broker = source.BrokerSource(LEFT, object(), "unit", "boot", right_topic=RIGHT, **options)
    broker.start()
    subscribers[LEFT].queue.append(_sample(calibration=calibration))
    assert broker.read() is None and broker.diagnostics["rejected"] == 1
    broker.close()


def test_modes_require_an_encoded_stream_from_an_identified_sim_or_robot():
    left = MediaStreamDescriptor(MEDIA_TRANSPORT_DDS, MEDIA_KIND_RGBD, LEFT,
                                 MEDIA_SECURITY_NONE, "encoded-rgbd-v1")
    descriptor = EndpointDescriptor("unit", "sim", (CAPABILITY_STREAM_RGBD,),
                                    {"rgbd": left}, "boot")
    assert source.available_modes(descriptor.to_dict()) == ("rgbd",)
    stereo = replace(descriptor, role="robot", streams={
        "rgbd": left, "rgbd_right": replace(left, endpoint=RIGHT)})
    assert source.available_modes(stereo) == ("rgbd", "stereo")
    assert source.available_modes(replace(descriptor, instance_id="")) == ()
    assert source.available_modes(replace(descriptor, capabilities=())) == ()
    assert source.available_modes(replace(descriptor, streams={"rgbd": replace(left, format="")})) == ()


def test_lidar_advertisement_does_not_require_rgb_and_never_supplies_motion():
    from elesim_protocol import CAPABILITY_LIDAR

    only = EndpointDescriptor("unit", "sim", (CAPABILITY_LIDAR,), {}, "boot")
    assert source.available_modes(only.to_dict()) == ("lidar",)
    assert not source.available_modes(replace(only, role="ui"))
    assert not source.available_modes(replace(only, instance_id=""))
    left = MediaStreamDescriptor(MEDIA_TRANSPORT_DDS, MEDIA_KIND_RGBD, LEFT,
                                 MEDIA_SECURITY_NONE, "encoded-rgbd-v1")
    both = replace(only, streams={"rgbd": left}, capabilities=(CAPABILITY_STREAM_RGBD, CAPABILITY_LIDAR))
    assert source.available_modes(both) == ("lidar", "rgbd")


def test_left_photo_never_decodes_depth(subscribers):
    broker = source.BrokerSource(LEFT, object(), "unit", "boot", color_only=True)
    broker.start()
    try:
        subscribers[LEFT].queue.append(replace(_sample(), depth_payload=b"invalid compressed data"))
        photo = broker.read()
        assert photo.depth_m is None and photo.right_bgr is None
        np.testing.assert_array_equal(photo.bgr, IMAGE)
    finally:
        broker.close()


@pytest.mark.parametrize("options", [
    dict(depth_optional=1), dict(depth_optional=True, color_only=True),
    dict(depth_optional=True, right_topic=RIGHT),
])
def test_optional_depth_requires_a_single_rgbd_stream(options):
    with pytest.raises(ValueError, match="optional depth"):
        source.BrokerSource(LEFT, object(), "unit", "boot", **options)


def test_optional_registered_depth_can_disappear_and_return_without_stale_values(subscribers):
    broker = source.BrokerSource(LEFT, object(), "unit", "boot", role="robot", depth_optional=True)
    broker.start()
    try:
        depth = DEPTH.astype(np.float32)
        depth[0, :3] = [np.inf, np.nan, -1.]
        subscribers[LEFT].queue.extend([
            _sample(1, calibration=ROBOT, depth=depth),
            _sample(2, calibration=ROBOT, depth=None),
            _sample(3, calibration=ROBOT, depth=np.zeros_like(DEPTH)),
            replace(_sample(4, calibration=ROBOT), source_boot_id="other"),
            _sample(4, calibration=ROBOT),
        ])
        first = broker.read()
        depth[0, :3] = 0.
        np.testing.assert_allclose(first.depth_m, depth[::-1, ::-1] * .001)
        np.testing.assert_array_equal(first.bgr, IMAGE[::-1, ::-1])
        np.testing.assert_allclose(first.K[:2, 2], [1.8, 1.3])
        for seq, fraction in ((2, None), (3, 0.)):
            color = broker.read()
            assert color.seq == seq and color.depth_m is None
            np.testing.assert_array_equal(color.bgr, first.bgr)
            assert broker.diagnostics["valid_depth_fraction"] == fraction
        assert broker.read() is None
        last = broker.read()
        assert last.seq == 4 and broker.diagnostics["rejected"] == 1
        np.testing.assert_allclose(last.depth_m, DEPTH[::-1, ::-1] * .001)
    finally:
        broker.close()
