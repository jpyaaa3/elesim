"""Check the LiDAR v1 data boundary and, when available, its ROSIDL wire form."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_protocol import CAPABILITY_LIDAR, DdsRuntimeSettings
from elesim_protocol.contracts import SENSOR_CONTRACTS
from elesim_protocol.lidar import (
    DdsLidarPublisher, DdsLidarSubscriber, LidarScan, MAX_LIDAR_POINTS,
    decode_scan, encode_scan, lidar_topic, valid_xyz_m, validate_scan,
)


def _message():
    return SimpleNamespace(source=SimpleNamespace(), capture_time=SimpleNamespace())


def _sample():
    return LidarScan("go2-1", "boot", 2**64-1, 4.125, "mount", np.eye(4),
                     np.arange(12, dtype=float).reshape(4, 3),
                     7., "sensor", .001, np.linspace(-.1, 0., 4))


def test_wire_and_registry_match_bounds_without_world_pose():
    root = Path(__file__).resolve().parents[3]
    p = root/"payload/runtime/common/elesim_interfaces/msg/LidarScan.msg"
    fields = [" ".join(row.split("#")[0].split()) for row in p.read_text().splitlines()]
    assert [s for s in fields if s] == [
        f"uint32 MAX_POINTS={MAX_LIDAR_POINTS}", "elesim_interfaces/PeerRef source",
        "uint64 scan_sequence", "builtin_interfaces/Time capture_time",
        "float64 raw_time_s", "string<=32 clock_kind", "float64 uncertainty_s",
        "string<=128 calibration_id", "float64[16] body_from_lidar", "bool deskewed",
        f"float32[<={3*MAX_LIDAR_POINTS}] xyz_m", f"float32[<={MAX_LIDAR_POINTS}] point_time_s",
    ]
    contract = SENSOR_CONTRACTS[CAPABILITY_LIDAR]
    assert contract.interface == "elesim_interfaces/msg/LidarScan"
    assert contract.sender_roles == ("robot", "sim") and contract.receiver_roles == ("pilot",)
    namespace = DdsRuntimeSettings(system_id="site").namespace
    a, b = (lidar_topic(namespace, src) for src in ("go2-1", "go2_1"))
    assert a.startswith("/site/v6/sensors/") and a.endswith("/lidar") and a != b


@pytest.mark.parametrize("offsets", (True, False))
def test_round_trip(offsets):
    scan = _sample()
    if not offsets:
        scan = replace(scan, point_time_s=None, deskewed=True)
    msg = encode_scan(scan, _message())
    decoded = decode_scan(msg)
    for key, value in vars(scan).items():
        result = getattr(decoded, key)
        if isinstance(value, np.ndarray):
            np.testing.assert_allclose(result, value, rtol=1e-6)
        else:
            assert result == value


@pytest.mark.parametrize("changes", [
    dict(seq=True), dict(seq=-1), dict(seq=2**64), dict(ts=0.), dict(ts=float("nan")),
    dict(raw_time_s=float("inf")), dict(raw_time_s=0.), dict(uncertainty_s=-.1),
    dict(clock_kind="x"*33), dict(clock_kind="a b"), dict(calibration_id=""),
    dict(source_id="a\x00b"), dict(source_boot_id="한"*60), dict(deskewed=True),
    dict(point_time_s=np.zeros(3)), dict(point_time_s=np.full(4, np.inf)),
    dict(body_from_lidar=np.diag([-1., 1., 1., 1.])), dict(body_from_lidar=np.zeros((4, 4))),
    dict(xyz_m=np.empty((0, 3))), dict(xyz_m=np.zeros((4, 3))),
    dict(xyz_m=np.ones((65537, 3))), dict(xyz_m=np.ones((4, 2))),
    dict(xyz_m=np.full((4, 3), np.nan)), dict(xyz_m=np.full((4, 3), 1e6)),
])
def test_bad_sample(changes):
    with pytest.raises(ValueError):
        validate_scan(replace(_sample(), **changes))


@pytest.mark.parametrize("dtype", ("<f4", ">f4", "<f8", ">f8"))
def test_xyz_mask_matches_original_finite_and_range_checks_on_strided_input(dtype):
    rng = np.random.default_rng(71)
    points = rng.uniform(-1100., 1100., size=(16, 256, 4)).astype(dtype)[..., :3]
    for axis in range(3):
        points[axis, :9] = 0.
        points[axis, :9, axis] = [1.e-6, 0., -1.e-7, -1000., 1000., 1000.1, np.inf, -np.inf, np.nan]
        points[axis, 9, axis] = np.nan
    original = points.copy()
    maximum = np.max(np.abs(points), axis=-1)
    accepted = np.isfinite(points).all(axis=-1) & (maximum <= 1000.) & (maximum >= 1e-6)
    np.testing.assert_array_equal(valid_xyz_m(points), accepted)
    np.testing.assert_array_equal(points, original)
    for row in points[:3, :10, :]:
        for good, point in zip(valid_xyz_m(row), row, strict=True):
            sample = replace(_sample(), xyz_m=np.tile(point, (4, 1)))
            if good:
                assert validate_scan(sample) is sample
            else:
                with pytest.raises(ValueError):
                    validate_scan(sample)


def test_invalid_wire_layout_rejected_before_exposing_arrays():
    for attribute, value in (("xyz_m", [1., 2.]), ("point_time_s", [0.]),
                             ("body_from_lidar", []), ("deskewed", True)):
        msg = encode_scan(_sample(), _message())
        setattr(msg, attribute, value)
        with pytest.raises(ValueError):
            decode_scan(msg)
    msg = encode_scan(_sample(), _message())
    msg.capture_time.nanosec = 1_000_000_000
    with pytest.raises(ValueError):
        decode_scan(msg)


def test_publisher_and_subscriber_check_endpoint_and_boot_independently():
    writer = object.__new__(DdsLidarPublisher)
    writer._closed = False
    reader = object.__new__(DdsLidarSubscriber)
    reader.identity = writer.identity = ("go2-1", "boot")
    reader._latest, reader.rejected_identity = None, 0
    for scan in (replace(_sample(), source_id="go2-2"), replace(_sample(), source_boot_id="old")):
        with pytest.raises(ValueError):
            writer.publish(scan)
        reader._receive(encode_scan(scan, _message()))
    assert reader._latest is None and reader.rejected_identity == 2
    reader._receive(encode_scan(_sample(), _message()))
    assert reader._latest.scan_sequence == 2**64-1


def test_full_scan_with_point_times_survives_real_rosidl():
    messages = pytest.importorskip("elesim_interfaces.msg")
    serialization = pytest.importorskip("rclpy.serialization")
    n = MAX_LIDAR_POINTS
    original = replace(_sample(), xyz_m=np.tile([.01, -1., 10.], (n, 1)).astype("f4"),
                       point_time_s=np.linspace(-.125, 0., n, dtype=np.float32))
    msg = encode_scan(original, messages.LidarScan())
    packet = serialization.serialize_message(msg)
    restored = decode_scan(serialization.deserialize_message(packet, messages.LidarScan))
    assert (restored.source_id, restored.source_boot_id, restored.seq, restored.ts) == (
        original.source_id, original.source_boot_id, original.seq, original.ts)
    np.testing.assert_array_equal(restored.xyz_m, original.xyz_m)
    np.testing.assert_array_equal(restored.point_time_s, original.point_time_s)
    np.testing.assert_array_equal(restored.body_from_lidar, original.body_from_lidar)
