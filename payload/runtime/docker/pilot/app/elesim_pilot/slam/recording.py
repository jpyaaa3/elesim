"""Sensor-only recordings. No trajectory, mesh or simulator pose fields.

Each frame is a canonical JSON line followed by a zlib stream of C-order
arrays in the fixed schema below. Shapes are checked before decompression.
The manifest commits the session metadata and ordered table of frame digests.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
from typing import Callable, Iterable, Iterator
import zlib

import numpy as np

from .timing import CaptureClock, _identity, _time


@dataclass(frozen=True)
class Observation:
    """Rectified left optical image, measured q (m, rad), metric sensors and session seconds.

    A zero depth pixel is invalid. None means this channel was absent. LiDAR
    points are in L, with optional offsets in seconds from lidar_stamp (or
    stamp for a simultaneous scan). T_BL transforms from L to the Go2 base.
    For a LiDAR-driven stream, seq/stamp identify the scan. A matched image
    can retain its own sequence and time. No image means no optical K, and
    the arm measurement can also be absent.
    """

    seq: int
    stamp: float
    q: np.ndarray | None = None
    bgr: np.ndarray | None = None
    K: np.ndarray | None = None
    depth_m: np.ndarray | None = None
    right_bgr: np.ndarray | None = None
    lidar: np.ndarray | None = None
    point_time_s: np.ndarray | None = None
    lidar_stamp: float | None = None
    right_K: np.ndarray | None = None
    capture_clock: CaptureClock | None = None
    # v2 adds a measured, gated direction of up, expressed in the body frame.
    up_body: np.ndarray | None = None
    image_seq: int | None = None
    image_stamp: float | None = None
    # Unknown is distinct from an affirmative or negative driver report.
    deskewed: bool | None = None
    # V4 stores original measurements and separate FK visibility decisions.
    # Joint rows are [camera capture second, prismatic, roll, bend1, bend2].
    mask_model: str | None = None
    valid_mask: np.ndarray | None = None
    right_valid_mask: np.ndarray | None = None
    lidar_valid: np.ndarray | None = None
    joint_samples: np.ndarray | None = None


def valid_returns(frame: Observation) -> Observation:
    """Select measured returns and their own offsets before any motion correction."""
    valid = frame.lidar_valid
    if valid is None:
        return frame
    if (not isinstance(valid, np.ndarray) or valid.dtype != np.bool_ or valid.ndim != 1
            or not isinstance(frame.lidar, np.ndarray) or frame.lidar.shape != (len(valid), 3)
            or (frame.point_time_s is not None and (not isinstance(frame.point_time_s, np.ndarray)
                                                   or frame.point_time_s.shape != valid.shape))
            or np.any(valid.view("u1") > 1)):
        raise ValueError("LiDAR mask and measurement layout differ")
    times = None if frame.point_time_s is None else frame.point_time_s[valid]
    return replace(frame, lidar=frame.lidar[valid], point_time_s=times, lidar_valid=None)


_MAX_FRAMES = 1_000_000
_MAX_HEADER = 4096
_MAX_BYTES = 64 * 1024**2
_DTYPES = {"bgr": "u1", "depth_m": "<f4", "right_bgr": "u1", "lidar": "<f4",
           "point_time_s": "<f8", "up_body": "<f8"}
_FRAME_KEYS = {"seq", "stamp", "q", "K", "right_K", "lidar_stamp", "capture_clock",
               "height", "width", "points", "channels"}
_V3_FRAME_KEYS = {"image_seq", "image_stamp", "deskewed"}
_SESSION_KEYS = {"schema_version", "source", "boot", "calibration", "baseline_m", "T_BL",
                 "count", "channels", "sha256"}


def _json(value) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def _parse(data: bytes, keys: set[str], extra=frozenset()) -> dict:
    try:
        value = json.loads(data)
        if (isinstance(value, dict) and keys <= set(value) <= keys | extra
                and data == _json(value)):
            return value
    except (ValueError, RecursionError) as exc:
        raise ValueError("malformed sensor metadata") from exc
    raise ValueError("unexpected sensor fields or noncanonical metadata")


def _read(path: Path, limit: int) -> bytes:
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                raise ValueError(f"invalid sensor file or size: {path.name}")
            data = f.read(info.st_size + 1)
            if len(data) != info.st_size:
                raise ValueError("sensor file changed during read")
            return data
    except OSError as exc:
        raise ValueError(f"unreadable sensor file: {path.name}") from exc


def _numbers(value, shape):
    matrix = np.asarray(value)
    if (matrix.shape != shape or matrix.dtype.kind not in "fiu"
            or not np.isfinite(matrix).all()):
        raise ValueError(f"expected finite numeric sensor data {shape}")
    return matrix.astype(float, copy=False)


def _camera(value):
    matrix = _numbers(value, (3, 3))
    if (matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or matrix[0, 1] != 0 or matrix[1, 0] != 0
            or not np.array_equal(matrix[2], (0., 0., 1.))):
        raise ValueError("invalid rectified camera intrinsics")
    return matrix


def _session(source, boot, calibration, baseline_m, T_BL, lidar_calibration=None):
    _identity(source, boot, calibration)
    if baseline_m is not None and not _time(baseline_m):
        raise ValueError("invalid stereo baseline")
    if T_BL is not None:
        matrix = _numbers(T_BL, (4, 4))
        R = matrix[:3, :3]
        if (not np.array_equal(matrix[3], (0, 0, 0, 1)) or np.linalg.det(R) <= 0
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0)):
            raise ValueError("invalid LiDAR extrinsics")
        T_BL = matrix.tolist()
    session = dict(schema_version=1, source=source, boot=boot, calibration=calibration,
                   baseline_m=None if baseline_m is None else float(baseline_m), T_BL=T_BL)
    if lidar_calibration is not None:
        _identity(lidar_calibration)
        if T_BL is None:
            raise ValueError("LiDAR calibration without extrinsics")
        session.update(schema_version=3, lidar_calibration=lidar_calibration)
    return session


def _channels(names, session):
    if (not isinstance(names, list) or not all(isinstance(n, str) for n in names)
            or not set(names) <= _DTYPES.keys() or names != sorted(set(names))
            or ("bgr" not in names and (session["schema_version"] < 3 or "lidar" not in names
                                        or "depth_m" in names or "right_bgr" in names))
            or ("point_time_s" in names and "lidar" not in names)
            or ("lidar" in names and session["T_BL"] is None)
            or ("right_bgr" in names and session["baseline_m"] is None)):
        raise ValueError("invalid sensor channels or missing calibration")


def _layout(header, session):
    names = header["channels"]
    _channels(names, session)
    h, w, n = header["height"], header["width"], header["points"]
    if (any(type(v) is not int for v in (w, h, n))
            or h*w > 4_194_304 or not 0 <= n <= 1_000_000 or (n and "lidar" not in names)
            or (session["schema_version"] >= 3 and "lidar" in names and not n)):
        raise ValueError("sensor dimensions exceed budget")
    if "bgr" in names:
        if min(h, w) < 1 or header["q"] is None or header["K"] is None:
            raise ValueError("image requires dimensions, measured arm and intrinsics")
    elif h or w or header["K"] is not None:
        raise ValueError("optical metadata without image")
    if ("image_seq" in header) != ("image_stamp" in header):
        raise ValueError("incomplete image identity")
    if "image_seq" in header:
        if "bgr" not in names or not n:
            raise ValueError("image identity requires an image and a LiDAR scan")
        _check_order(header["image_seq"], header["image_stamp"], (-1, -1.))
    if "deskewed" in header:
        if (type(header["deskewed"]) is not bool or not n
                or (header["deskewed"] and "point_time_s" in names)):
            raise ValueError("inconsistent LiDAR deskew metadata")
    if header["lidar_stamp"] is not None:
        if "lidar" not in names:
            raise ValueError("timestamp without LiDAR scan")
        _time(header["lidar_stamp"])
    if header["right_K"] is not None:
        if "right_bgr" not in names:
            raise ValueError("intrinsics without right image")
        _camera(header["right_K"])
    shapes = {"bgr": (h, w, 3), "depth_m": (h, w), "right_bgr": (h, w, 3),
              "lidar": (n, 3), "point_time_s": (n,), "up_body": (3,)}
    layout = {name: (np.dtype(dtype), shapes[name]) for name, dtype in _DTYPES.items()
              if name in names}
    if session["schema_version"] == 4:
        count = header.get("joint_count")
        if type(count) is not int or not 0 <= count <= 64 or (count and not n):
            raise ValueError("invalid measured joint history count")
        for channel, name in (("bgr", "valid_mask"), ("right_bgr", "right_valid_mask"),
                              ("lidar", "lidar_valid")):
            if channel in layout:
                layout[name] = (np.dtype("?"), shapes[channel][:2] if channel != "lidar" else (n,))
        if count:
            layout["joint_samples"] = np.dtype("<f8"), (count, 5)
    return layout, sum(dtype.itemsize * math.prod(shape) for dtype, shape in layout.values())


def _check_order(seq, stamp, previous):
    if (type(seq) is not int or not 0 <= seq < 2**64
            or seq <= previous[0] or _time(stamp) <= previous[1]):
        raise ValueError("invalid or non-increasing sequence or capture time")


def _image_order(frame, previous):
    if frame.image_seq is None and frame.image_stamp is None:
        return previous
    _check_order(frame.image_seq, frame.image_stamp, previous)
    return frame.image_seq, frame.image_stamp


def _validate_samples(name, arr):
    if ((arr.dtype.kind == "f" and not np.isfinite(arr).all())
            or (arr.dtype == np.bool_ and np.any(arr.view("u1") > 1))
            or (name == "joint_samples" and (arr[0, 0] < 0 or np.any(np.diff(arr[:, 0]) <= 0)))
            or (name == "up_body" and abs(np.linalg.norm(arr) - 1.) > 1e-5)
            or (name == "depth_m" and (arr < 0).any())):
        raise ValueError(f"invalid sensor values: {name}")


def _encode(frame: Observation, session):
    if frame.bgr is not None and (not isinstance(frame.bgr, np.ndarray) or frame.bgr.ndim != 3):
        raise ValueError("invalid left image")
    if frame.lidar is not None and (not isinstance(frame.lidar, np.ndarray) or frame.lidar.ndim != 2):
        raise ValueError("invalid LiDAR point array")
    names = sorted(k for k in _DTYPES if getattr(frame, k) is not None)
    if frame.capture_clock is not None and type(frame.capture_clock) is not CaptureClock:
        raise ValueError("invalid capture clock")
    h, w = (0, 0) if frame.bgr is None else frame.bgr.shape[:2]
    header = dict(seq=frame.seq, stamp=float(frame.stamp),
                  q=None if frame.q is None else _numbers(frame.q, (4,)).tolist(),
                  K=None if frame.K is None else _camera(frame.K).tolist(), height=h, width=w,
                  right_K=None if frame.right_K is None else _camera(frame.right_K).tolist(),
                  channels=names, points=0 if frame.lidar is None else len(frame.lidar),
                  lidar_stamp=None if frame.lidar_stamp is None else _time(frame.lidar_stamp),
                  capture_clock=None if frame.capture_clock is None else asdict(frame.capture_clock))
    if frame.image_seq is not None:
        header.update(image_seq=frame.image_seq, image_stamp=_time(frame.image_stamp))
    if frame.deskewed is not None:
        header["deskewed"] = frame.deskewed
    if "mask_model" in session:
        joints = frame.joint_samples
        if joints is not None and (not isinstance(joints, np.ndarray) or joints.ndim != 2 or not len(joints)):
            raise ValueError("invalid measured joint array")
        header["joint_count"] = 0 if joints is None else len(joints)
    layout, size = _layout(header, session)
    if size > _MAX_BYTES:
        raise ValueError("oversized uncompressed observation")
    for name in ("valid_mask", "right_valid_mask", "lidar_valid", "joint_samples"):
        if (getattr(frame, name) is not None) != (name in layout):
            raise ValueError(f"expected matching measurement and mask: {name}")
    line = _json(header)
    if len(line) > _MAX_HEADER:
        raise ValueError("sensor header exceeds budget")
    stream = zlib.compressobj(level=1)
    payload = bytearray(line + b"\n")
    for name, (dtype, shape) in layout.items():
        arr = np.asarray(getattr(frame, name))
        if (arr.shape != shape or (dtype.kind in "ub" and arr.dtype != dtype)
                or (dtype.kind == "f" and arr.dtype.kind != "f")):
            raise ValueError(f"invalid sensor channel: {name}")
        arr = np.ascontiguousarray(arr, dtype=dtype)
        _validate_samples(name, arr)
        payload.extend(stream.compress(arr))
    payload.extend(stream.flush())
    return payload, names


def _decode(data: bytes, session, previous) -> Observation:
    split = data.find(b"\n", 0, _MAX_HEADER+1)
    if split < 0:
        raise ValueError("missing or oversized sensor header")
    version = session["schema_version"]
    extra = _V3_FRAME_KEYS if version >= 3 else set()
    if version == 4:
        extra = extra | {"joint_count"}
    header = _parse(data[:split], _FRAME_KEYS, extra)
    _check_order(header["seq"], header["stamp"], previous)
    layout, size = _layout(header, session)
    if size > _MAX_BYTES or not set(header["channels"]) <= set(session["channels"]):
        raise ValueError("undeclared or oversized sensor payload")
    try:
        clock = header["capture_clock"]
        clock = None if clock is None else CaptureClock(**clock)
        stream = zlib.decompressobj()
        raw = stream.decompress(memoryview(data)[split+1:], size + 1)
    except (TypeError, zlib.error) as exc:
        raise ValueError("invalid sensor payload") from exc
    if not stream.eof or stream.unused_data or len(raw) != size:
        raise ValueError("sensor payload length mismatch")
    arrays = {}
    offset = 0
    for name, (dtype, shape) in layout.items():
        arr = np.frombuffer(raw, dtype, math.prod(shape), offset).reshape(shape)
        _validate_samples(name, arr)
        arrays[name] = arr
        offset += arr.nbytes
    return Observation(seq=header["seq"], stamp=header["stamp"],
                       q=None if header["q"] is None else _numbers(header["q"], (4,)),
                       K=None if header["K"] is None else _camera(header["K"]),
                       image_seq=header.get("image_seq"), image_stamp=header.get("image_stamp"),
                       deskewed=header.get("deskewed"),
                       lidar_stamp=header["lidar_stamp"],
                       right_K=None if header["right_K"] is None else _camera(header["right_K"]),
                       capture_clock=clock, mask_model=session.get("mask_model"), **arrays)


def write_recording(directory, frames: Iterable[Observation], *, source, boot, calibration,
                    baseline_m, T_BL, lidar_calibration: str | None = None,
                    progress: Callable[[int], None] | None = None) -> dict:
    """Write one new session. A failed stream leaves no committed manifest."""
    session = _session(source, boot, calibration, baseline_m, T_BL, lidar_calibration)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or any(root.iterdir()):
        raise ValueError("recording requires a new or empty directory")
    channels = set()
    previous = (-1, -1.)
    previous_image = (-1, -1.)
    empty_scan = False
    count = size = 0
    digest = sha256()
    with (root / "digests.bin").open("xb") as index:
        for i, frame in enumerate(frames):
            if i >= _MAX_FRAMES:
                raise ValueError("session frame budget exceeded")
            if type(frame) is not Observation:
                raise ValueError("expected a sensor observation")
            _check_order(frame.seq, frame.stamp, previous)
            previous_image = _image_order(frame, previous_image)
            if i == 0 and frame.mask_model is not None:
                _identity(frame.mask_model)
                session.update(schema_version=4, mask_model=frame.mask_model,
                               lidar_calibration=lidar_calibration)
            if frame.mask_model != session.get("mask_model"):
                raise ValueError("mask model changed during recording")
            if frame.mask_model is None and (
                    frame.bgr is None or frame.image_seq is not None or frame.deskewed is not None):
                # Earlier ordinary headers in a one-pass stream remain valid.
                session.update(schema_version=3, lidar_calibration=lidar_calibration)
            payload, names = _encode(frame, session)
            if frame.lidar is not None and not len(frame.lidar):
                empty_scan = True
            with (root / f"{i:06d}.frame").open("xb") as f:
                f.write(payload)
            item = sha256(payload).digest()
            index.write(item)
            digest.update(item)
            channels.update(names)
            previous = (frame.seq, frame.stamp)
            count += 1
            size += len(payload) + len(item)
            if progress is not None:
                progress(size)
    if not count:
        raise ValueError("empty recording")
    session.update(count=count, channels=sorted(channels))
    if session["schema_version"] == 4:
        if not any(ch in channels for ch in ("lidar", "bgr")) or (lidar_calibration and "lidar" not in channels):
            raise ValueError("inconsistent masked recording")
    elif session["schema_version"] == 3:
        if "lidar" not in channels or empty_scan:
            raise ValueError("v3 requires nonempty LiDAR observations")
    elif "up_body" in channels:
        session["schema_version"] = 2
    digest.update(_json(session))
    session["sha256"] = digest.hexdigest()
    data = _json(session)
    if len(data) > _MAX_HEADER:
        raise ValueError("sensor manifest exceeds budget")
    with (root / "manifest.json").open("xb") as manifest:
        manifest.write(data)
    if progress is not None:
        progress(size + len(data))
    return session


def read_recording(directory) -> tuple[dict, Iterator[Observation]]:
    """Check session metadata and index now. Verify each frame before yielding it."""
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("invalid recording directory")
    session = _parse(_read(root / "manifest.json", _MAX_HEADER), _SESSION_KEYS,
                     {"lidar_calibration", "mask_model"})
    count = session["count"]
    version = session["schema_version"]
    if (type(version) is not int or version not in (1, 2, 3, 4)
            or (version >= 3) != ("lidar_calibration" in session)
            or (version == 4) != ("mask_model" in session)
            or type(count) is not int or not 1 <= count <= _MAX_FRAMES):
        raise ValueError("unsupported recording version or count")
    _session(**{k: session[k] for k in ("source", "boot", "calibration", "baseline_m", "T_BL")},
             lidar_calibration=session.get("lidar_calibration"))
    _channels(session["channels"], session)
    if version == 4:
        _identity(session["mask_model"])
    if (version == 3 or session.get("lidar_calibration")) and "lidar" not in session["channels"]:
        raise ValueError("missing LiDAR channel")
    if version < 3 and ("up_body" in session["channels"]) != (version == 2):
        raise ValueError("gravity channel/version mismatch")
    digests = _read(root / "digests.bin", count * 32)
    digest = sha256(digests)
    digest.update(_json({k: v for k, v in session.items() if k != "sha256"}))
    if len(digests) != count * 32 or session["sha256"] != digest.hexdigest():
        raise ValueError("recording index digest mismatch")
    # A sensor-only directory can be mounted as a whole in the blind worker.
    # Reject an accidental truth or scene file before exposing any frame.
    with os.scandir(root) as entries:
        for entry in entries:
            name = entry.name
            if name in ("manifest.json", "digests.bin"):
                continue
            if not (len(name) == 12 and name.endswith(".frame") and name[:6].isascii()
                    and name[:6].isdigit() and int(name[:6]) < count):
                raise ValueError("unexpected file in sensor directory")

    def replay():
        previous = (-1, -1.)
        previous_image = (-1, -1.)
        seen = set()
        for i in range(count):
            data = _read(root / f"{i:06d}.frame", _MAX_BYTES)
            if sha256(data).digest() != digests[32*i:32*(i+1)]:
                raise ValueError(f"frame {i} digest mismatch")
            frame = _decode(data, session, previous)
            if version >= 3:
                previous_image = _image_order(frame, previous_image)
                seen.update(k for k in _DTYPES if getattr(frame, k) is not None)
                if i == count - 1 and sorted(seen) != session["channels"]:
                    raise ValueError("manifest channels do not match the recorded frames")
            previous = (frame.seq, frame.stamp)
            yield frame

    return json.loads(_json(session)), replay()
