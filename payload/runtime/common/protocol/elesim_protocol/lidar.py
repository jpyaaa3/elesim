"""Bounded body LiDAR stream. No robot actuation or private DDS dependencies."""
from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from .contracts import SENSOR_CONTRACTS
from .dds_transport import DdsTransportError, peer_node_key
from .messages import CAPABILITY_LIDAR
from .sensor_dds import SensorEndpoint

if TYPE_CHECKING:
    import numpy as np


MAX_LIDAR_POINTS = 65536


@dataclass(frozen=True)
class LidarScan:
    source_id: str
    source_boot_id: str
    seq: int
    ts: float
    calibration_id: str
    body_from_lidar: np.ndarray
    xyz_m: np.ndarray
    raw_time_s: float
    clock_kind: str
    uncertainty_s: float
    point_time_s: np.ndarray | None = None
    deskewed: bool = False


def _id(value, limit=128):
    if (not isinstance(value, str) or not 1 <= len(value.encode("utf8")) <= limit
            or not value.isprintable() or any(c.isspace() for c in value)):
        raise ValueError("invalid LiDAR identity or clock label")
    return value


def lidar_topic(namespace, source_id):
    channel = SENSOR_CONTRACTS[CAPABILITY_LIDAR]
    return f"{namespace}/sensors/{peer_node_key(_id(source_id))}/{channel.topic_suffix}"


def valid_xyz_m(points):
    """Mask XYZ rows, including organized returns, without an axis reduction per point."""
    import numpy as np

    # A non-finite component must invalidate the entire row. maximum propagates NaNs.
    magnitude = np.maximum(np.abs(points[..., 0]), np.abs(points[..., 1]))
    np.maximum(magnitude, np.abs(points[..., 2]), out=magnitude)
    return (magnitude >= 1e-6) & (magnitude <= 1000.)


def validate_scan(scan):
    import numpy as np

    if not isinstance(scan, LidarScan):
        raise TypeError("expected LidarScan")
    _id(scan.source_id)
    _id(scan.source_boot_id)
    _id(scan.calibration_id)
    _id(scan.clock_kind, 32)
    if (type(scan.seq) is not int or not 0 <= scan.seq < 2**64
            or type(scan.deskewed) is not bool
            or any(type(t) not in (int, float) or not math.isfinite(t)
                   for t in (scan.ts, scan.raw_time_s, scan.uncertainty_s))
            or not 1e-9 <= scan.ts < 2**31 or scan.raw_time_s <= 0
            or not 0 <= scan.uncertainty_s <= 1.):
        raise ValueError("invalid LiDAR sequence, timestamps or clock uncertainty")
    T = scan.body_from_lidar
    if (not isinstance(T, np.ndarray) or T.shape != (4, 4) or T.dtype.kind != 'f'
            or not np.isfinite(T).all() or not np.array_equal(T[3], (0, 0, 0, 1))
            or np.linalg.norm(T[:3, 3]) > 5.
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(T[:3, :3].astype(float)) <= 0):
        raise ValueError("invalid LiDAR mounting transform")
    points = scan.xyz_m
    if (not isinstance(points, np.ndarray) or points.dtype.kind != "f"
            or points.ndim != 2 or points.shape[1] != 3 or not 1 <= len(points) <= MAX_LIDAR_POINTS
            or not valid_xyz_m(points).all()):
        raise ValueError("invalid LiDAR XYZ metres")
    offsets = scan.point_time_s
    if offsets is not None and (scan.deskewed or not isinstance(offsets, np.ndarray)
            or offsets.dtype.kind != 'f' or offsets.shape != (len(points),)
            or not np.isfinite(offsets).all() or np.max(np.abs(offsets)) > 1.):
        raise ValueError("invalid LiDAR point timing")
    return scan


def _floats(data):
    import numpy as np

    result = array('f')
    result.frombytes(np.ascontiguousarray(data, dtype=np.float32).tobytes())
    return result


def encode_scan(scan, message):
    validate_scan(scan)
    message.source.endpoint_id = scan.source_id
    message.source.boot_id = scan.source_boot_id
    message.scan_sequence = scan.seq
    sec = int(scan.ts)
    message.capture_time.sec = sec
    message.capture_time.nanosec = int((scan.ts - sec)*1e9)
    message.calibration_id = scan.calibration_id
    message.body_from_lidar = scan.body_from_lidar.astype(float).ravel().tolist()
    message.raw_time_s = float(scan.raw_time_s)
    message.clock_kind = scan.clock_kind
    message.uncertainty_s = float(scan.uncertainty_s)
    message.deskewed = scan.deskewed
    message.xyz_m = _floats(scan.xyz_m)
    message.point_time_s = array('f') if scan.point_time_s is None else _floats(scan.point_time_s)
    return message


def decode_scan(message):
    import numpy as np

    stamp = message.capture_time
    n = len(message.xyz_m)
    if (type(stamp.sec) is not int or type(stamp.nanosec) is not int
            or not 0 <= stamp.nanosec < 10**9 or n % 3 or not 3 <= n <= MAX_LIDAR_POINTS*3
            or len(message.point_time_s) not in (0, n//3) or len(message.body_from_lidar) != 16):
        raise ValueError("invalid LiDAR layout or time")
    return validate_scan(LidarScan(
        message.source.endpoint_id, message.source.boot_id, message.scan_sequence,
        stamp.sec + stamp.nanosec/1e9, message.calibration_id,
        np.asarray(message.body_from_lidar, dtype=float).reshape(4, 4),
        np.asarray(message.xyz_m, dtype=np.float32).reshape(-1, 3),
        message.raw_time_s, message.clock_kind, message.uncertainty_s,
        np.asarray(message.point_time_s, dtype=np.float32) if len(message.point_time_s) else None,
        message.deskewed))


class _LaserEndpoint(SensorEndpoint):
    def __init__(self, settings, endpoint_id, source_id, boot_id, suffix):
        self.identity = (_id(source_id), _id(boot_id))
        try:
            from elesim_interfaces.msg import LidarScan as RosLidarScan
        except ImportError as exc:
            raise DdsTransportError("build the EleSim LidarScan overlay before mapping") from exc
        self._message = RosLidarScan
        super().__init__(topic=lidar_topic(settings.namespace, source_id),
                         endpoint_id=_id(endpoint_id), settings=settings,
                         sensor_kind="lidar", node_suffix=suffix)


class DdsLidarPublisher(_LaserEndpoint):
    def __init__(self, *, settings, endpoint_id, boot_id):
        super().__init__(settings, endpoint_id, endpoint_id, boot_id, "publisher")
        try:
            self._writer = self._node.create_publisher(self._message, self.topic, self._qos)
        except Exception:
            self.close()
            raise

    def publish(self, scan):
        if self._closed:
            return False
        if (scan.source_id, scan.source_boot_id) != self.identity:
            raise ValueError("LiDAR publisher identity mismatch")
        self._writer.publish(encode_scan(scan, self._message()))
        return True


class DdsLidarSubscriber(_LaserEndpoint):
    """One capture worker owns the executor, decoding and shutdown."""

    def __init__(self, *, settings, endpoint_id, expected_source_id, expected_boot_id):
        super().__init__(settings, endpoint_id, expected_source_id, expected_boot_id, "subscriber")
        self._latest = None
        self.rejected_identity = 0
        try:
            self._reader = self._node.create_subscription(
                self._message, self.topic, self._receive, self._qos)
        except Exception:
            self.close()
            raise

    def _receive(self, message):
        if (message.source.endpoint_id, message.source.boot_id) == self.identity:
            self._latest = message
        else:
            self.rejected_identity += 1

    def recv_latest(self, *, timeout_ms):
        if self._closed:
            return None
        self._executor.spin_once(timeout_sec=max(0, int(timeout_ms))/1000.)
        message, self._latest = self._latest, None
        if message is None:
            return None
        try:
            return decode_scan(message)
        except (TypeError, ValueError, OverflowError) as exc:
            raise DdsTransportError(f"invalid LiDAR sample: {exc}") from exc
