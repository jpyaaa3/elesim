"""Private PointCloud2 adapter tests. No ROS imports or sensor access."""
from array import array
from dataclasses import FrozenInstanceError, replace
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_protocol.lidar import LidarScan, MAX_LIDAR_POINTS, decode_scan, encode_scan
from elesim_robot.go2.lidar_cloud import LidarConfig, cloud_scan


_MOUNT = (0, -1, 0, .25, 1, 0, 0, -.02, 0, 0, 1, .06, 0, 0, 0, 1)
_CONFIG = LidarConfig("head_lidar", _MOUNT, .125, .002, False)
_SEC = 1_800_000_000


def _field(name, offset, datatype=7, count=1):
    return SimpleNamespace(name=name, offset=offset, datatype=datatype, count=count)


def _cloud(*, big=False, points=64):
    # Two organized rows, non-XYZ field order, per-point and per-row padding.
    step, row = 32, 32 * (points // 2) + 5
    data = bytearray(b"\xff" * (row * 2))
    for i in range(points):
        r, c = divmod(i, points // 2)
        struct.pack_into((">" if big else "<") + "fIff8xd", data, r*row + c*step,
                         -1.5, 98, 0.5, i % 100 + 1, i-30.)
    return SimpleNamespace(
        header=SimpleNamespace(frame_id="head_lidar", stamp=SimpleNamespace(sec=_SEC, nanosec=125_000_000)),
        height=2, width=points//2, is_bigendian=big, is_dense=True, point_step=step, row_step=row,
        fields=[_field("y", 8), _field("x", 12), _field("z", 0), _field("t", 24, 8),
                _field("intensity", 4, 6)], data=array("B", data))


def _scan(message, config=_CONFIG, *, received=_SEC+.3, seq=42, boot="bridge-boot"):
    return cloud_scan(message, config, boot_id=boot, seq=seq, received_s=received)


@pytest.mark.parametrize("big", [False, True])
def test_organized_cloud_keeps_metre_coordinates_and_corresponding_times(big):
    cloud = _cloud(big=big)
    order = ">" if big else "<"
    for i, invalid in [(0, np.nan), (7, np.inf), (63, -1001.)]:
        r, c = divmod(i, cloud.width)
        struct.pack_into(order+"f", cloud.data, r*cloud.row_step + c*cloud.point_step, invalid)
    struct.pack_into(order+"f4xff", cloud.data, cloud.row_step, 0., 0., 0.)
    # An invalid range's time must not be assigned to a different point.
    struct.pack_into(order+"d", cloud.data, 24, np.nan)
    config = replace(_CONFIG, time_field="t", time_unit="ms")
    scan = _scan(cloud, config)
    cloud.data[:] = array("B", bytes(len(cloud.data)))
    assert isinstance(scan, LidarScan)
    assert (scan.source_id, scan.source_boot_id, scan.seq) == ("unitree", "bridge-boot", 42)
    assert (scan.raw_time_s, scan.ts, scan.clock_kind) == (_SEC+.125, _SEC+.25, "unitree_ros")
    assert scan.uncertainty_s == .002 and not scan.deskewed
    assert scan.calibration_id == config.calibration_id
    np.testing.assert_equal(scan.body_from_lidar, np.reshape(_MOUNT, (4, 4)))
    kept = np.delete(np.arange(64), [0, 7, 32, 63])
    assert scan.xyz_m.shape == (60, 3) and scan.xyz_m.dtype == np.float32
    np.testing.assert_equal(scan.xyz_m[:, 0], kept+1)
    np.testing.assert_equal(scan.xyz_m[:, 1:], np.tile([.5, -1.5], (60, 1)))
    np.testing.assert_allclose(scan.point_time_s, (kept-30) / 1000)
    wire = SimpleNamespace(source=SimpleNamespace(), capture_time=SimpleNamespace())
    checked = decode_scan(encode_scan(scan, wire))
    np.testing.assert_equal(checked.xyz_m, scan.xyz_m)
    np.testing.assert_allclose(checked.point_time_s, scan.point_time_s)


@pytest.mark.parametrize("deskewed", [True, False])
def test_unused_time_field_does_not_imply_motion_correction(deskewed):
    scan = _scan(_cloud(), replace(_CONFIG, deskewed=deskewed))
    assert scan.point_time_s is None and scan.deskewed is deskewed


def test_packed_xyz_bytes_unorganized_cloud():
    message = _cloud()
    message.fields = [_field(axis, 4*i) for i, axis in enumerate("xyz")]
    message.height, message.width, message.point_step, message.row_step = 1, 60, 12, 720
    xyz = np.arange(180, dtype="<f4").reshape(-1, 3)
    message.data = xyz.tobytes()
    config = replace(_CONFIG, body_from_lidar=tuple(np.eye(4).flat))
    scan = _scan(message, config)
    np.testing.assert_array_equal(scan.xyz_m, xyz)
    np.testing.assert_array_equal(scan.body_from_lidar, np.eye(4))


@pytest.mark.parametrize("unit,kind,fmt,value", [
    ("s", 7, "f", -.125), ("ms", 8, "d", -125.), ("us", 5, "i", -125000), ("ns", 6, "I", 125000000)])
def test_configured_offsets_use_declared_units_only(unit, kind, fmt, value):
    message = _cloud(big=True)
    message.fields[3].datatype = kind
    for r in range(message.height):
        for i in range(message.width):
            struct.pack_into(">"+fmt, message.data, message.row_step*r + i*message.point_step + 24, value)
    scan = _scan(message, replace(_CONFIG, time_field="t", time_unit=unit))
    np.testing.assert_allclose(scan.point_time_s, np.sign(value) * .125)


@pytest.mark.parametrize("value", [np.nan, np.inf, -.201, .201, -1.01, 1.01, _SEC])
def test_reject_bad_or_absolute_point_time(value):
    message = _cloud()
    # Only the deliberately invalid sample may violate the time window.
    for r in range(message.height):
        for i in range(message.width):
            struct.pack_into("<d", message.data, message.row_step*r + i*message.point_step + 24, 0.)
    struct.pack_into("<d", message.data, 24, value)
    with pytest.raises(ValueError):
        _scan(message, replace(_CONFIG, time_field="t", time_unit="s"))


def test_point_count_checked_after_removing_invalid_returns():
    message = _cloud(points=60)
    assert len(_scan(message).xyz_m) == 60
    struct.pack_into("<f", message.data, 0, np.nan)
    with pytest.raises(ValueError):
        _scan(message)
    message = _cloud(points=MAX_LIDAR_POINTS+2)
    with pytest.raises(ValueError):
        _scan(message)
    for offset in (0, message.point_step):
        struct.pack_into("<f", message.data, offset, np.nan)
    assert len(_scan(message).xyz_m) == MAX_LIDAR_POINTS


def test_config_preserves_measured_calibration_and_rejects_missing_values():
    mount = list(_MOUNT)
    copy = replace(_CONFIG, body_from_lidar=mount)
    mount[3] = .15
    assert copy.body_from_lidar == _MOUNT and copy.calibration_id == _CONFIG.calibration_id
    with pytest.raises(FrozenInstanceError):
        copy.stamp_offset_s = 0.
    with pytest.raises(TypeError):
        LidarConfig(frame_id="head_lidar")
    ids = {replace(copy, **option).calibration_id for option in [
        {}, dict(body_from_lidar=mount), dict(frame_id="other"), dict(stamp_offset_s=-.125),
        dict(uncertainty_s=.01), dict(deskewed=True), dict(time_field="t", time_unit="us"),
        dict(time_field="offset", time_unit="us"), dict(time_field="t", time_unit="s")]}
    assert len(ids) == 9 and all(len(bytes.fromhex(digest)) == 32 for digest in ids)
    assert _scan(_cloud(), copy, boot="other", seq=4).calibration_id == _CONFIG.calibration_id


@pytest.mark.parametrize("changes", [
    dict(frame_id=""), dict(frame_id="bad frame"), dict(frame_id=None), dict(uncertainty_s=True),
    dict(uncertainty_s=-.001), dict(uncertainty_s=.01001), dict(uncertainty_s=np.nan),
    dict(stamp_offset_s=np.inf), dict(stamp_offset_s=None), dict(stamp_offset_s=False),
    dict(deskewed=0), dict(time_field="t"), dict(time_unit="s"), dict(time_field="t", time_unit="MS"),
    dict(time_field="Z", time_unit=""), dict(time_field="x", time_unit="ms"),
    dict(time_field="t", time_unit="ms", deskewed=True), dict(time_field=None), dict(time_unit=[]),
    dict(body_from_lidar=None), dict(body_from_lidar=_MOUNT[:-1]), dict(body_from_lidar=[0.]*16)])
def test_reject_unspecified_or_invalid_clock_frame_or_transform(changes):
    with pytest.raises(ValueError):
        replace(_CONFIG, **changes)


@pytest.mark.parametrize("index,value", [(0, np.nan), (0, False), (3, 6.), (4, -1.), (5, .02), (15, 0)])
def test_reject_non_rigid_or_invalid_mount(index, value):
    mount = list(_MOUNT)
    mount[index] = value
    with pytest.raises(ValueError):
        replace(_CONFIG, body_from_lidar=mount)


@pytest.mark.parametrize("changes", [
    dict(point_step=0), dict(point_step=31), dict(height=True), dict(width=False), dict(width=0),
    dict(width=2**32), dict(height=-1), dict(height=2**32), dict(row_step=1023), dict(row_step=1030),
    dict(row_step=8 << 20), dict(data=b""), dict(data=[1]*2058), dict(data=None), dict(data=bytes(2059)),
    dict(data=memoryview(bytes(4116))[::2]), dict(data=array("H", bytes(2058))), dict(fields=[]),
    dict(fields=None), dict(is_bigendian=1), dict(is_dense="true"), dict(header=None)])
def test_reject_malformed_cloud_size_or_storage(changes):
    message = _cloud()
    vars(message).update(changes)
    with pytest.raises(ValueError):
        _scan(message)


@pytest.mark.parametrize("index,changes", [
    (0, dict(name="Y")), (0, dict(name="x")), (0, dict(count=2)), (1, dict(datatype=8)),
    (2, dict(datatype=6)), (2, dict(offset=-1)), (2, dict(offset=False)), (3, dict(count=0)),
    (3, dict(datatype=True)), (3, dict(datatype=9)), (3, dict(offset=25)), (3, dict(offset=14)),
    (4, dict(name="")), (4, dict(count=True)), (4, dict(count=2**32))])
def test_reject_missing_ambiguous_or_overlapping_fields(index, changes):
    message = _cloud()
    vars(message.fields[index]).update(changes)
    with pytest.raises(ValueError):
        _scan(message)


def test_time_column_must_exist_and_be_scalar():
    message = _cloud()
    with pytest.raises(ValueError):
        _scan(message, replace(_CONFIG, time_field="T", time_unit="ms"))
    message.fields[3] = _field("t", 24, 5, 2)
    with pytest.raises(ValueError):
        _scan(message, replace(_CONFIG, time_field="t", time_unit="ms"))


@pytest.mark.parametrize("stamp", [None, (0, 0), (True, 0), (2**31, 0), (_SEC, False), (_SEC, -1),
                                    (_SEC, 10**9), (_SEC, .125), (_SEC-1, 125000000), (_SEC+1, 0)])
def test_reject_missing_invalid_or_discontinuous_stamp(stamp):
    message = _cloud()
    message.header.stamp = None if stamp is None else SimpleNamespace(sec=stamp[0], nanosec=stamp[1])
    with pytest.raises(ValueError):
        _scan(message)


def test_only_calibrated_capture_time_enters_freshness_test():
    message = _cloud()
    for uncertainty in (0., .01):
        config = replace(_CONFIG, stamp_offset_s=-.125, uncertainty_s=uncertainty)
        for received in (_SEC-uncertainty, _SEC+.5):
            assert _scan(message, config, received=received).ts == _SEC
        for received in (_SEC-uncertainty-.0001, _SEC+.5001):
            with pytest.raises(ValueError):
                _scan(message, config, received=received)


@pytest.mark.parametrize("kwargs", [dict(received=None), dict(received=True), dict(received=np.nan),
                                    dict(received=np.inf), dict(boot=""), dict(boot="two words"),
                                    dict(seq=2**64), dict(seq=True), dict(seq=-1)])
def test_reject_invalid_source_clock_or_sequence(kwargs):
    with pytest.raises(ValueError):
        _scan(_cloud(), **kwargs)


def test_frame_id_is_exact_and_missing_config_never_guesses():
    message = _cloud()
    with pytest.raises(ValueError):
        _scan(message, None)
    message.header.frame_id = "Head_Lidar"
    with pytest.raises(ValueError):
        _scan(message)
