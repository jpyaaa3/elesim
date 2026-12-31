"""Decode a private Unitree PointCloud2 without importing a ROS runtime."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from elesim_protocol.lidar import LidarScan, MAX_LIDAR_POINTS, valid_xyz_m, validate_scan


# sensor_msgs/PointField in ROS 2 Humble. The wire byte order belongs to the cloud.
_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
_SECONDS = {"s": 1., "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
_XYZ = ("x", "y", "z")
# Allow holes in organized clouds, but bound memory before decoding any samples.
_MAX_SLOTS = 2 * MAX_LIDAR_POINTS
_MAX_BYTES = 8 << 20
# Match the Pilot deskew window, including the float32 wire round-off.
MAX_POINT_OFFSET_S = .20000002


def _name(value):
    return (isinstance(value, str) and 0 < len(value) <= 128 and value.isprintable()
            and not any(c.isspace() for c in value))


def _number(value):
    return ((type(value) in (int, float) or isinstance(value, (np.integer, np.floating)))
            and -(2**31) < value < 2**31)


@dataclass(frozen=True)
class LidarConfig:
    """Measured mounting and clock calibration for one specific source frame."""

    frame_id: str
    body_from_lidar: tuple[float, ...]
    stamp_offset_s: float
    uncertainty_s: float
    deskewed: bool
    time_field: str = ""
    time_unit: str = ""

    def __post_init__(self):
        if not _name(self.frame_id):
            raise ValueError("expected a LiDAR frame ID")
        if (not _number(self.stamp_offset_s) or not _number(self.uncertainty_s)
                or not 0 <= self.uncertainty_s <= .010):
            raise ValueError("invalid LiDAR clock correction or uncertainty")
        if (type(self.deskewed) is not bool or not isinstance(self.time_unit, str)
                or not isinstance(self.time_field, str)
                or (self.time_field and (self.deskewed or not _name(self.time_field)
                                         or self.time_field in _XYZ or self.time_unit not in _SECONDS))
                or (not self.time_field and self.time_unit)):
            raise ValueError("invalid LiDAR point time field, unit or deskew flag")
        values = self.body_from_lidar
        if (not isinstance(values, (tuple, list)) or len(values) != 16
                or not all(_number(v) for v in values)):
            raise ValueError("expected 16 row-major LiDAR mounting values")
        transform = np.asarray(values, dtype=float).reshape(4, 4)
        rotation = transform[:3, :3]
        if (not np.array_equal(transform[3], (0., 0., 0., 1.))
                or np.linalg.norm(transform[:3, 3]) > 5.
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0.)
                or np.linalg.det(rotation) <= 0.):
            raise ValueError("invalid LiDAR mounting transform")
        object.__setattr__(self, "body_from_lidar", tuple(float(x) or 0. for x in values))
        object.__setattr__(self, "stamp_offset_s", float(self.stamp_offset_s) or 0.)
        object.__setattr__(self, "uncertainty_s", float(self.uncertainty_s) or 0.)

    @property
    def calibration_id(self) -> str:
        calibration = ("unitree-pointcloud2-v1", self.frame_id, self.body_from_lidar,
                       self.stamp_offset_s, self.uncertainty_s, self.deskewed, self.time_field, self.time_unit)
        return sha256(json.dumps(calibration, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _timestamps(header, config, received_s):
    if getattr(header, "frame_id", None) != config.frame_id:
        raise ValueError("unexpected LiDAR frame ID")
    stamp = getattr(header, "stamp", None)
    sec, ns = getattr(stamp, "sec", None), getattr(stamp, "nanosec", None)
    if (type(sec) is not int or not 0 <= sec < 2**31 or type(ns) is not int
            or not 0 <= ns < 10**9 or not (sec or ns)):
        raise ValueError("invalid LiDAR header stamp")
    raw = sec + ns / 1e9
    corrected = raw + config.stamp_offset_s
    # Arrival time can veto a stale or discontinuous clock, never set the stamp.
    if (not _number(received_s) or received_s <= 0
            or not received_s - .5 <= corrected <= received_s + config.uncertainty_s):
        raise ValueError("stale or future LiDAR stamp")
    return raw, corrected


def _fields(fields, step, time_field):
    if not isinstance(fields, (list, tuple)) or not 3 <= len(fields) <= 64:
        raise ValueError("invalid LiDAR field list")
    layout, spans = {}, []
    for field in fields:
        name = getattr(field, "name", None)
        offset = getattr(field, "offset", None)
        count = getattr(field, "count", None)
        kind = getattr(field, "datatype", None)
        if (not _name(name) or name in layout or type(offset) is not int or not 0 <= offset < step
                or type(count) is not int or not 1 <= count <= step or type(kind) is not int
                or kind not in _TYPES or (name in _XYZ and (count != 1 or kind != 7))
                or (name == time_field and count != 1)):
            raise ValueError("invalid LiDAR field definition")
        end = offset + count * np.dtype(_TYPES[kind]).itemsize
        if end > step or any(offset < b and a < end for a, b in spans):
            raise ValueError("overlapping or out-of-bounds LiDAR fields")
        layout[name] = offset, _TYPES[kind]
        spans.append((offset, end))
    if not all(axis in layout for axis in _XYZ) or (time_field and time_field not in layout):
        raise ValueError("missing required LiDAR field")
    return layout


def _points(message, config):
    h, w = getattr(message, "height", None), getattr(message, "width", None)
    step, row = getattr(message, "point_step", None), getattr(message, "row_step", None)
    big = getattr(message, "is_bigendian", None)
    if (not all(type(v) is int and 0 < v <= _MAX_BYTES for v in (h, w, step, row))
            or h * w > _MAX_SLOTS or row < w * step or h * row > _MAX_BYTES
            or type(big) is not bool or type(getattr(message, "is_dense", False)) is not bool):
        raise ValueError("invalid LiDAR cloud dimensions or layout")
    try:
        data = memoryview(message.data)
    except (AttributeError, TypeError) as exc:
        raise ValueError("expected a LiDAR byte buffer") from exc
    if data.ndim != 1 or data.itemsize != 1 or not data.c_contiguous or data.nbytes != h * row:
        raise ValueError("invalid LiDAR byte buffer length or layout")
    layout = _fields(getattr(message, "fields", None), step, config.time_field)

    def channel(name):
        offset, kind = layout[name]
        return np.ndarray((h, w), dtype=(">" if big else "<") + kind, buffer=data,
                          offset=offset, strides=(row, step))

    # Never assume contiguous XYZ or trust is_dense. The same mask selects
    # the corresponding point offsets, including across padded row boundaries.
    xyz = np.empty((h, w, 3), dtype=np.float32)
    for i, axis in enumerate(_XYZ):
        xyz[:, :, i] = channel(axis)
    valid = valid_xyz_m(xyz)
    count = np.count_nonzero(valid)
    if not 60 <= count <= MAX_LIDAR_POINTS:
        raise ValueError("invalid number of usable LiDAR points")
    times = None
    if config.time_field:
        times = channel(config.time_field)[valid].astype(float) * _SECONDS[config.time_unit]
        if not np.max(np.abs(times)) <= MAX_POINT_OFFSET_S:
            raise ValueError("LiDAR point time outside deskew window")
    points = xyz.reshape(-1, 3) if count == h * w else xyz[valid]
    return points, times


def cloud_scan(message, config: LidarConfig, *, boot_id: str, seq: int, received_s: float) -> LidarScan:
    """Return source-frame metres and header-relative offsets in seconds."""
    if not isinstance(config, LidarConfig):
        raise ValueError("missing LiDAR configuration")
    raw, corrected = _timestamps(getattr(message, "header", None), config, received_s)
    xyz, offsets = _points(message, config)
    return validate_scan(LidarScan(
        source_id="unitree", source_boot_id=boot_id, seq=seq, ts=corrected,
        calibration_id=config.calibration_id,
        body_from_lidar=np.asarray(config.body_from_lidar, dtype=float).reshape(4, 4),
        xyz_m=xyz, raw_time_s=raw, clock_kind="unitree_ros", uncertainty_s=config.uncertainty_s,
        point_time_s=offsets, deskewed=config.deskewed,
    ))
