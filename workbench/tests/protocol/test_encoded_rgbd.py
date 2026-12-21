from __future__ import annotations

import math
from array import array
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_protocol.encoded_rgbd import (
    _scanline_depth_png,
    DdsEncodedRgbdPublisher,
    DdsEncodedRgbdSubscriber,
    MAX_ENCODED_PAYLOAD_BYTES,
    EncodedRgbdFrame,
    RgbdEncodedMetadata,
    decode_payload,
    encode_payload,
    validate_encoded_frame,
    decode_image_payload,
    encode_image_payload,
)


def _frame(**changes: object) -> EncodedRgbdFrame:
    values: dict[str, object] = {
        "source_id": "pilot-main",
        "source_boot_id": "boot-1",
        "seq": 7,
        "ts": 8.5,
        "width": 3,
        "height": 2,
        "color_codec": "zlib",
        "color_encoding": "bgr8",
        "color_payload": encode_payload(b"c" * 18, "zlib"),
        "depth_codec": "zlib",
        "depth_encoding": "16UC1",
        "depth_payload": encode_payload(b"d" * 12, "zlib"),
        "depth_scale": 0.001,
        "metadata": RgbdEncodedMetadata(
            fx=1.0,
            fy=2.0,
            cx=3.0,
            cy=4.0,
            calibration_id="zed-mini-v1",
        ),
    }
    values.update(changes)
    return EncodedRgbdFrame(**values)  # type: ignore[arg-type]


def test_payload_round_trip_is_deterministic() -> None:
    payload = bytes(range(32))
    encoded = encode_payload(payload, "zlib")

    assert encoded != payload
    assert decode_payload(encoded, "zlib") == payload
    assert decode_payload(payload, "raw") == payload


def test_image_codecs_round_trip_without_a_second_publisher_decode() -> None:
    pytest.importorskip("cv2")
    color = np.zeros((3, 4, 3), dtype=np.uint8)
    color[1, 2] = (10, 20, 30)
    encoded = encode_image_payload(color, "jpeg", encoding="bgr8", quality=90)
    decoded = decode_image_payload(
        encoded, "jpeg", width=4, height=3, encoding="bgr8"
    )
    assert decoded.shape == color.shape
    assert decoded.dtype == np.uint8

    depth = np.arange(12, dtype=np.uint16).reshape(3, 4)
    encoded_depth = encode_image_payload(depth, "png", encoding="16uc1")
    np.testing.assert_array_equal(
        decode_image_payload(
            encoded_depth, "png", width=4, height=3, encoding="16uc1"
        ),
        depth,
    )


def test_scanline_png_preserves_full_uint16_range_and_readonly_slot(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    depth = np.repeat(np.arange(720, dtype=np.uint16)[:, None], 1280, axis=1)
    depth[0, :5] = [0, 255, 256, 32768, 65535]
    depth[-1, -1] = 12345
    depth.flags.writeable = False
    original = depth.copy()

    def unexpected(*args):
        pytest.fail("flat rows should not need adaptive PNG compression")

    monkeypatch.setattr(cv2, "imencode", unexpected)
    encoded = encode_image_payload(depth, "png", encoding="16uc1")
    decoded = decode_image_payload(encoded, "png", width=1280, height=720, encoding="16uc1")
    assert decoded.dtype == np.uint16
    np.testing.assert_array_equal(decoded, original)
    np.testing.assert_array_equal(depth, original)


def test_scanline_png_keeps_adaptive_filter_for_nonmatching_images():
    depth = np.zeros((720, 1280), dtype=np.uint16)
    assert _scanline_depth_png(depth[:100]) is None
    assert _scanline_depth_png(depth[:, ::-1]) is None
    depth[:257, 0] = 1
    assert _scanline_depth_png(depth) is None


def test_png_depth_gradient_fits_a_small_receive_buffer_without_changing_pixels() -> None:
    pytest.importorskip('cv2')
    # A sloped floor is common after a scan. OpenCV's default PNG strategy
    # inflates this smooth 16-bit depth into a large UDP burst.
    depth=(500+np.arange(1280,dtype=np.uint16)+3*np.arange(720,dtype=np.uint16)[:,None])
    depth[0,:2]=(0,65535)
    encoded=encode_image_payload(depth,'png',encoding='16uc1')
    assert len(encoded)<208*1024
    decoded=decode_image_payload(encoded,'png',width=1280,height=720,encoding='16uc1')
    np.testing.assert_array_equal(decoded,depth)


def test_encoded_frame_validates_depth_presence_and_metadata() -> None:
    frame = _frame()

    assert validate_encoded_frame(frame) is frame
    assert frame.has_depth is True
    assert frame.metadata.calibration_id == "zed-mini-v1"

    no_depth = _frame(
        depth_codec="",
        depth_encoding="",
        depth_payload=b"",
        depth_scale=0.0,
        has_depth=False,
    )
    assert validate_encoded_frame(no_depth) is no_depth


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"seq": -1}, "sequence must fit uint64"),
        ({"width": 0}, "dimensions must be positive"),
        ({"color_codec": "av1"}, "unsupported color codec"),
        (
            {
                "has_depth": True,
                "depth_codec": "",
                "depth_encoding": "16UC1",
                "depth_payload": b"",
            },
            "depth codec",
        ),
        ({"has_depth": False, "depth_payload": b"not-empty"}, "depth payload"),
        ({"depth_scale": -1.0}, "depth scale"),
        ({"ts": math.nan}, "timestamp must be finite"),
        ({"metadata": RgbdEncodedMetadata(1.0, 0.0, 3.0, 4.0)}, "intrinsics"),
    ),
)
def test_encoded_frame_rejects_malformed_wire_values(
    changes: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_encoded_frame(_frame(**changes))


def test_encoded_frame_rejects_payload_over_bound() -> None:
    with pytest.raises(ValueError, match="payload exceeds"):
        validate_encoded_frame(
            _frame(color_payload=b"x" * (MAX_ENCODED_PAYLOAD_BYTES + 1))
        )


def test_has_depth_is_derived_from_payload_state_when_omitted() -> None:
    frame = _frame(depth_codec="", depth_encoding="", depth_payload=b"")

    assert frame.has_depth is False
    validate_encoded_frame(frame)


def _publish(frame, message_factory=None):
    sent = []
    publisher = object.__new__(DdsEncodedRgbdPublisher)
    publisher._closed = False
    publisher.endpoint_id = "pilot-main"
    publisher.boot_id = "boot-1"
    publisher.wall_clock = lambda: 10.0
    publisher.published = publisher.dropped = 0
    publisher.last_drop_reason = ""
    publisher._RosEncodedRgbdFrame = message_factory or (
        lambda: SimpleNamespace(source=SimpleNamespace(), capture_time=SimpleNamespace())
    )
    publisher._publisher = SimpleNamespace(publish=sent.append)
    assert publisher.publish(frame), publisher.last_drop_reason
    assert publisher.published == len(sent) == 1
    return sent[0]


def test_dds_publisher_maps_encoded_frame_without_raw_image_fields() -> None:
    frame = _frame()
    message = _publish(frame)
    assert not hasattr(message, "color") and not hasattr(message, "depth")
    assert message.source.boot_id == "boot-1"
    assert (message.capture_time.sec, message.capture_time.nanosec) == (8, 500_000_000)
    assert message.source.endpoint_id == "pilot-main"
    assert message.frame_sequence == 7
    # Generated ROSIDL setters validate a Python list one element at a time.
    # An owned unsigned-byte array takes their native buffer path instead.
    assert isinstance(message.color_data, array) and message.color_data.typecode == 'B'
    assert isinstance(message.depth_data, array) and message.depth_data.typecode == 'B'
    assert bytes(message.color_data) == frame.color_payload
    assert bytes(message.depth_data) == frame.depth_payload
    assert message.has_depth is True


def test_real_encoded_rosidl_buffer_preserves_all_serialized_values() -> None:
    from copy import deepcopy
    messages=pytest.importorskip('elesim_interfaces.msg')
    serialization=pytest.importorskip('rclpy.serialization')
    frame = _frame()
    actual = _publish(frame, messages.EncodedRgbdFrame)
    reference=deepcopy(actual)
    reference.color_data=list(frame.color_payload)
    reference.depth_data=list(frame.depth_payload)
    # CDR alignment padding is not deterministic. Compare every decoded field
    # and the exact payload bytes, rather than allocator-dependent padding.
    assert serialization.deserialize_message(
        serialization.serialize_message(actual),messages.EncodedRgbdFrame
    )==serialization.deserialize_message(
        serialization.serialize_message(reference),messages.EncodedRgbdFrame
    )
    assert bytes(actual.color_data)==frame.color_payload
    assert bytes(actual.depth_data)==frame.depth_payload


def test_dds_publisher_maps_numpy_pose_metadata_without_truthiness_check() -> None:
    frame = _frame(
        metadata=RgbdEncodedMetadata(
            fx=1.0,
            fy=2.0,
            cx=3.0,
            cy=4.0,
            arm_q=np.array([0.1, 0.2, 0.3, 0.4]),
            camera_world_origin=np.array([1.0, 2.0, 3.0]),
            camera_world_look=np.array([4.0, 5.0, 6.0]),
            camera_world_right=np.array([7.0, 8.0, 9.0]),
        )
    )

    message = _publish(frame)
    assert message.arm_q == [0.1, 0.2, 0.3, 0.4]
    assert message.camera_world_origin == [1.0, 2.0, 3.0]
    assert message.camera_world_look == [4.0, 5.0, 6.0]
    assert message.camera_world_right == [7.0, 8.0, 9.0]


def test_dds_subscriber_decodes_encoded_metadata_and_both_payloads() -> None:
    frame = _frame()
    message = _publish(frame)
    # Also accept sequence fields from older list-based producers.
    message.color_data = list(message.color_data)
    message.depth_data = list(message.depth_data)
    decoded = DdsEncodedRgbdSubscriber._decode(message)
    assert decoded == frame
    assert decode_payload(decoded.color_payload, decoded.color_codec) == b"c" * 18
    assert decode_payload(decoded.depth_payload, decoded.depth_codec) == b"d" * 12
