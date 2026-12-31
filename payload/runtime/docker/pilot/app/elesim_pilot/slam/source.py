"""Read a selected boot through Pilot's existing encoded camera broker.

The caller owns discovery and liveness. Start a new source on a boot or
calibration change. All DDS operations belong to the same capture worker.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import math
import re
import time

import numpy as np

from elesim_protocol import (
    CAPABILITY_LIDAR, CAPABILITY_STREAM_RGBD, MEDIA_KIND_RGBD, MEDIA_TRANSPORT_DDS,
    DdsEncodedRgbdSubscriber, DdsTransportError, EncodedRgbdFrame, EndpointDescriptor,
    RgbdEncodedMetadata, rgbd_from_encoded_frame,
)

from ..vision.rgbd.edge import _without_depth_for_preview
from .recording import Observation
from .timing import StereoPairs, _identity, _time, rectified_camera


def available_modes(descriptor) -> tuple[str, ...]:
    """Advertised candidates only. Capture metadata still gates each grab."""
    if descriptor is None:
        return ()
    if not isinstance(descriptor, EndpointDescriptor):
        descriptor = EndpointDescriptor.from_dict(descriptor)
    if descriptor.role not in ("sim", "robot") or not descriptor.instance_id:
        return ()
    laser = ("lidar",) if CAPABILITY_LIDAR in descriptor.capabilities else ()
    if CAPABILITY_STREAM_RGBD not in descriptor.capabilities:
        return laser
    streams = descriptor.streams or {}

    def encoded(name):
        stream = streams.get(name)
        return (stream is not None and stream.transport == MEDIA_TRANSPORT_DDS
                and stream.media_kind == MEDIA_KIND_RGBD and stream.format == "encoded-rgbd-v1")

    if not encoded("rgbd"):
        return laser
    if (encoded("rgbd_right") and streams["rgbd_right"].endpoint != streams["rgbd"].endpoint
            and streams["rgbd_right"].security == streams["rgbd"].security):
        return laser + ("rgbd", "stereo")
    return laser + ("rgbd",)


def _optics(calibration_id):
    # Robot advertises the publishing rotation and the measured rectified
    # baseline in micrometres. Sim's existing digest refers to the native eye.
    _identity(calibration_id)
    match = re.fullmatch(r"zedm-v1:r(0|180):b([0-9]+):[0-9a-f]{64}", calibration_id)
    if match:
        micrometres = int(match[2])
        if micrometres > 1_000_000 or match[2] != str(micrometres):
            raise ValueError("invalid camera baseline")
        baseline = micrometres / 1_000_000
        return "robot", match[1] == "180", baseline or None
    if re.fullmatch(r"[0-9a-f]{64}", calibration_id):
        return "sim", False, None
    raise ValueError("unrecognized camera calibration")


def _native_image(frame, rotate):
    intr = frame.intrinsics
    k = [[intr.fx, 0., intr.cx], [0., intr.fy, intr.cy], [0., 0., 1.]]
    return rectified_camera(frame.color_bgr, k, rotate_180=rotate)


class BrokerSource:
    """Consume RGB-D, or pass only synchronized colors when right_topic is set.

    Supplied rotation and baseline are checks, never overrides. wrist_digest
    identifies the local FK and hand-eye model independently of the camera ID.
    depth_optional retains registered depth for wrist inspection when present.
    """

    def __init__(self, topic, settings, source, boot, *, rotate_180=None, right_topic="",
                 baseline_m=None, wrist_digest=None, role=None, color_only=False,
                 depth_optional=False):
        self.source, self.boot = _identity(source, boot)
        if any(c.isspace() for c in source + boot):
            raise ValueError("invalid source or boot ID")
        if wrist_digest is not None:
            _identity(wrist_digest)
        if role not in (None, "robot", "sim"):
            raise ValueError("expected Sim or Robot")
        if rotate_180 is not None and type(rotate_180) is not bool:
            raise ValueError("invalid camera rotation")
        if baseline_m is not None and not _time(baseline_m):
            raise ValueError("expected positive stereo baseline")
        if (not isinstance(right_topic, str) or right_topic == topic
                or not isinstance(topic, str) or not topic.strip()
                or any(c.isspace() for c in topic + right_topic)):
            raise ValueError("invalid camera broker topics")
        self._topics = {"left": topic}
        if type(color_only) is not bool or (color_only and right_topic):
            raise ValueError("color-only source requires a single left eye")
        if type(depth_optional) is not bool or (depth_optional and (color_only or right_topic)):
            raise ValueError("optional depth requires a single RGB-D stream")
        self._color_only = color_only
        self._depth_optional = depth_optional
        if right_topic:
            self._topics["right"] = right_topic
        self._settings = settings
        self._role, self._rotate, self._baseline = role, rotate_180, baseline_m
        self._wrist_digest = wrist_digest
        self.camera_calibration = ""
        self._accepted_at = None
        self._subscribers = {}
        self._cleanup = ExitStack()
        self._closed = False
        self._pairs = None
        self._intrinsics = {}
        self._stats = dict(samples=0, accepted=0, rejected=0, gaps=0, dropped_eyes=0, last_error="",
                           last_seq=-1, last_stamp=0., valid_depth_fraction=None)

    @property
    def metadata(self):
        return dict(source=self.source, boot=self.boot, T_BL=None, baseline_m=self._baseline,
                    calibration=self._wrist_digest or self.camera_calibration)

    @property
    def diagnostics(self):
        return dict(**self._stats, source=self.source, boot=self.boot, role=self._role,
                    camera_calibration=self.camera_calibration, rotate_180=self._rotate,
                    baseline_m=self._baseline, mode="color" if self._color_only else
                    "stereo" if "right" in self._topics else "rgbd")

    def start(self):
        if self._closed:
            raise RuntimeError("camera source closed")
        if self._subscribers:
            return
        try:
            for side, topic in self._topics.items():
                sub = DdsEncodedRgbdSubscriber(topic, endpoint_id="pilot-slam-" + side,
                    settings=self._settings, expected_source_id=self.source, expected_boot_id=self.boot)
                self._cleanup.callback(sub.close)
                sub.connect()
                self._subscribers[side] = sub
        except Exception:
            self.close()
            raise

    def close(self):
        self._closed = True
        self._subscribers.clear()
        self._pairs = None
        self._cleanup.close()

    def stop_optional_depth(self):
        if self._depth_optional:
            self._depth_optional = False
            self._color_only = True

    def discard_pending(self):
        if self._pairs is not None:
            self._pairs.discard_pending()
            self._stats["dropped_eyes"] = self._pairs.dropped

    def _decode(self, side, raw):
        if not isinstance(raw, EncodedRgbdFrame) or not isinstance(raw.metadata, RgbdEncodedMetadata):
            raise ValueError("expected encoded broker frame")
        if (raw.source_id, raw.source_boot_id) != (self.source, self.boot):
            raise ValueError("camera source or boot mismatch")
        if (type(raw.seq) is not int or raw.seq <= self._stats["last_seq"]
                or _time(raw.ts) <= self._stats["last_stamp"]):
            raise ValueError("missing or stale camera sequence or timestamp")
        # Compare intervals, never absolute clocks across machines. Reject
        # before either stereo queue or the accepted-time watermark advances.
        if (self._accepted_at is not None and
                raw.ts - self._stats["last_stamp"] > time.monotonic() - self._accepted_at + .5):
            raise ValueError("camera capture clock jumped forward")
        if raw.width * raw.height > 4_194_304:
            raise ValueError("camera image exceeds recording budget")
        meta = raw.metadata
        key = meta.calibration_id
        if self.camera_calibration and key != self.camera_calibration:
            raise ValueError("camera calibration changed")
        role, rotate, baseline = _optics(key)
        if self._role is not None and role != self._role:
            raise ValueError("unexpected camera role")
        if self._rotate is not None and rotate != self._rotate:
            raise ValueError("camera orientation mismatch")
        if self._baseline is not None and (baseline is None or
                not math.isclose(baseline, self._baseline, abs_tol=.5e-6)):
            raise ValueError("stereo baseline mismatch")
        intr = (raw.width, raw.height, meta.fx, meta.fy, meta.cx, meta.cy)
        if self._intrinsics.get(side, intr) != intr:
            raise ValueError("intrinsics changed within camera calibration")
        # Publishers omit arm_q for missing or unbracketed measurements. Never
        # substitute a previous pose or a joint command, even on a frozen image.
        q = np.asarray(meta.arm_q)
        if q.shape != (4,) or q.dtype.kind not in "fiu" or not np.isfinite(q).all():
            raise ValueError("missing measured arm_q at capture")
        # Keep only the allowlisted data, including in the bounded pair buffer.
        raw = replace(raw, metadata=RgbdEncodedMetadata(
            meta.fx, meta.fy, meta.cx, meta.cy, key, tuple(map(float, q))))
        if "right" in self._topics:
            if baseline is None or (side == "right" and raw.has_depth):
                raise ValueError("invalid stereo baseline or right-eye stream")
            raw = _without_depth_for_preview(raw)
        elif self._color_only:
            raw = _without_depth_for_preview(raw)
        elif not raw.has_depth and not self._depth_optional:
            raise ValueError("missing RGB-D depth")
        frame = rgbd_from_encoded_frame(raw)
        if frame.depth_raw is not None and (frame.depth_raw.shape != frame.color_bgr.shape[:2]
                or frame.depth_raw.dtype != {"16uc1": np.uint16, "32fc1": np.float32}[
                    raw.depth_encoding.strip().lower()]):
            raise ValueError("invalid registered depth layout")
        if raw.color_encoding.strip().lower() == "rgb8":
            frame = replace(frame, color_bgr=frame.color_bgr[:, :, ::-1])
        self.camera_calibration = key
        self._role, self._rotate, self._baseline = role, rotate, baseline
        self._intrinsics[side] = intr
        return frame

    def _observation(self, side, raw):
        frame = self._decode(side, raw)
        depth = right_image = right_k = None
        if "right" in self._topics:
            if self._pairs is None:
                self._pairs = StereoPairs(self.source, self.boot, self.camera_calibration, capacity=2)
            try:
                pair = self._pairs.push(side, frame)
            finally:
                self._stats["dropped_eyes"] = self._pairs.dropped
            if pair is None:
                return None
            frame, right = pair
            if frame.arm_q != right.arm_q or frame.color_bgr.shape != right.color_bgr.shape:
                raise ValueError("conflicting stereo pose or dimensions")
            right_image, right_k = _native_image(right, self._rotate)
        elif frame.depth_raw is not None:
            depth = frame.depth_raw.astype(np.float32) * np.float32(frame.depth_scale)
            depth[~np.isfinite(depth) | (depth <= 0)] = 0
            if self._rotate:
                depth = np.ascontiguousarray(depth[::-1, ::-1])
            valid = np.count_nonzero(depth)
            self._stats["valid_depth_fraction"] = valid / depth.size
            if self._depth_optional and not valid:
                depth = None
        elif self._depth_optional:
            self._stats["valid_depth_fraction"] = None
        image, k = _native_image(frame, self._rotate)
        return Observation(frame.seq, frame.ts, np.asarray(frame.arm_q), image, k,
                           depth_m=depth, right_bgr=right_image, right_K=right_k)

    def read(self, timeout_s=.1) -> Observation | None:
        """Poll each latest-only eye once under a shared receive deadline."""
        if not self._subscribers:
            raise RuntimeError("camera source not running")
        deadline = time.monotonic() + _time(timeout_s)
        for index, (side, subscriber) in enumerate(self._subscribers.items()):
            remaining = max(0., deadline - time.monotonic())
            budget = int(remaining * 1000 / (len(self._subscribers) - index))
            try:
                raw = subscriber.recv_latest(timeout_ms=budget)
                if raw is None:
                    continue
                self._stats["samples"] += 1
                observation = self._observation(side, raw)
            except (DdsTransportError, TypeError, ValueError, OverflowError) as exc:
                self._stats["rejected"] += 1
                self._stats["last_error"] = str(exc)[:256]
                continue
            if observation is not None:
                if self._stats["accepted"]:
                    self._stats["gaps"] += observation.seq - self._stats["last_seq"] - 1
                self._stats["accepted"] += 1
                self._accepted_at = time.monotonic()
                self._stats.update(last_seq=observation.seq, last_stamp=observation.stamp)
                return observation
        return None
