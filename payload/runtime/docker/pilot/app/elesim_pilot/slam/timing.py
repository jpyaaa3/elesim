"""Source-local measurement alignment for the movable camera.

All timestamps supplied to histories are already in one session's seconds.
No receiver monotonic time is compared to a different host's clock.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
import math
from threading import Lock

import numpy as np


def _time(value: float) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(value) or value < 0):
        raise ValueError("invalid sensor time")
    return float(value)


def interval_roundoff(lo, hi):
    """Each source timestamp can have rounded by half a float64 ULP."""
    if np.isscalar(lo) and np.isscalar(hi):
        return .5 * math.ulp(lo) + .5 * math.ulp(hi)
    return .5 * np.spacing(np.asarray(lo, float)) + .5 * np.spacing(np.asarray(hi, float))


def _identity(*keys: str) -> tuple[str, ...]:
    if any(not isinstance(k, str) or not k.strip() or len(k) > 128 for k in keys):
        raise ValueError("invalid sensor identity")
    return keys


@dataclass(frozen=True)
class CaptureClock:
    """Optional provenance for a corrected observation timestamp, in seconds."""

    raw_s: float
    received_s: float
    clock_kind: str
    uncertainty_s: float
    fallback: bool = False

    def __post_init__(self):
        for v in (self.raw_s, self.received_s, self.uncertainty_s):
            _time(v)
        _identity(self.clock_kind)
        if type(self.fallback) is not bool:
            raise ValueError("invalid clock fallback flag")


@dataclass(frozen=True)
class ClockFit:
    """An affine fit from independently matched clock samples, never DDS arrival pairs."""

    raw_origin_s: float
    session_origin_s: float
    rate: float
    max_residual_s: float

    @classmethod
    def fit(cls, raw_s, session_s, *, max_residual_s: float) -> ClockFit:
        raw, session = (np.asarray(v, dtype=float) for v in (raw_s, session_s))
        if (raw.shape != session.shape or raw.ndim != 1 or not 3 <= raw.size <= 4096
                or any(not np.isfinite(v).all() or v[0] <= 0 or np.any(np.diff(v) <= 0)
                       for v in (raw, session))):
            raise ValueError("invalid or discontinuous clock anchors")
        x, y = raw - raw.mean(), session - session.mean()
        rate = float(x @ y / (x @ x))
        residual = float(np.max(np.abs(y - rate*x)))
        if not math.isfinite(rate) or rate <= 0 or not residual <= _time(max_residual_s):
            raise ValueError("clock fit exceeds synchronization budget")
        return cls(float(raw.mean()), float(session.mean()), rate, residual)

    def correct(self, raw_s: float) -> float:
        if _time(raw_s) == 0:
            raise ValueError("missing sensor timestamp")
        return _time(self.session_origin_s + (raw_s - self.raw_origin_s) * self.rate)


class JointHistory:
    """Bounded, measured-only linear and angular interpolation. New session requires clear()."""

    def __init__(self, max_gap_s: float = 0.05, capacity: int = 256):
        if type(capacity) is not int or not 2 <= capacity <= 4096 or not _time(max_gap_s):
            raise ValueError("invalid joint history bounds")
        self._max_gap_s = max_gap_s
        self._samples = deque(maxlen=capacity)
        self._identity = None
        self._lock = Lock()

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
            self._identity = None

    def can_interpolate(self, lo, hi):
        """Check scalar or vector brackets using the resolution of their source clock."""
        gap = np.subtract(hi, lo, dtype=float)
        return (gap > 0.) & (gap <= self._max_gap_s + interval_roundoff(lo, hi))

    def add(self, stamp, q, *, source, boot, q_source="measured") -> None:
        key = _identity(source, boot)
        stamp = _time(stamp)
        q = np.array(q, dtype=float, copy=True)
        if q_source not in ("measured", "simulated") or q.shape != (4,) or not np.isfinite(q).all():
            raise ValueError("invalid joint measurement")
        with self._lock:
            if self._identity is not None and self._identity != key:
                raise ValueError("joint source or boot changed")
            if self._samples and self._samples[-1][0] >= stamp:
                raise ValueError("non-increasing joint time")
            self._identity = key
            self._samples.append((stamp, q))

    def at(self, stamp, *, source, boot) -> np.ndarray:
        key = _identity(source, boot)
        stamp = _time(stamp)
        with self._lock:
            if self._identity != key:
                raise ValueError("no measurements from this source and boot")
            i = bisect_left(self._samples, stamp, key=lambda sample: sample[0])
            if i < len(self._samples) and self._samples[i][0] == stamp:
                return self._samples[i][1].copy()
            if not 0 < i < len(self._samples):
                raise ValueError("unbracketed camera exposure")
            t0, q0 = self._samples[i-1]
            t1, q1 = self._samples[i]
        if not self.can_interpolate(t0, t1):
            raise ValueError("gap in joint history")
        delta = q1 - q0
        # The first axis is a prismatic link. Only revolute joints wrap at pi.
        delta[1:] = np.arctan2(np.sin(delta[1:]), np.cos(delta[1:]))
        return q0 + (stamp - t0) / (t1 - t0) * delta


class StereoPairs:
    """Match decoded eyes from the same grab, even if the relay drops one side."""

    def __init__(self, source, boot, calibration, capacity=4, max_age_s=.1):
        self._identity = _identity(source, boot, calibration)
        if type(capacity) is not int or not 1 <= capacity <= 64 or not _time(max_age_s):
            raise ValueError("invalid stereo bounds")
        self._capacity = capacity
        self._age = max_age_s
        self._pending = {}
        self._latest_ts = 0.
        self._last = -1
        self._last_ts = -1.
        self._lock = Lock()
        self.dropped = 0

    def discard_pending(self):
        """Forget unmatched eyes, preserving the sequence and time watermarks."""
        with self._lock:
            self.dropped += len(self._pending)
            self._pending.clear()

    def push(self, side, frame):
        if side not in ("left", "right"):
            raise ValueError("invalid stereo side")
        if (frame.source_id, frame.source_boot_id, frame.calibration_id) != self._identity:
            raise ValueError("stereo session mismatch")
        seq = frame.seq
        if type(seq) is not int or not 0 <= seq < 2**64:
            raise ValueError("invalid stereo sequence")
        ts = _time(frame.ts)
        with self._lock:
            if seq <= self._last or ts <= self._last_ts or ts < self._latest_ts - self._age:
                self.dropped += 1
                return None
            self._latest_ts = max(self._latest_ts, ts)
            for old in list(self._pending):
                if self._pending[old][1].ts < self._latest_ts - self._age:
                    del self._pending[old]
                    self.dropped += 1
            if seq not in self._pending:
                self._pending[seq] = (side, frame)
                if len(self._pending) > self._capacity:
                    del self._pending[min(self._pending)]
                    self.dropped += 1
                return None
            first, other = self._pending.pop(seq)
            if first == side or ts != other.ts:
                self.dropped += 1
                raise ValueError("conflicting stereo grab")
            self._last = seq
            self._last_ts = ts
            for old in [k for k in self._pending if k < seq]:
                del self._pending[old]
                self.dropped += 1
            return (frame, other) if side == "left" else (other, frame)


def rectified_camera(bgr, K, *, rotate_180: bool):
    """Undo the Robot publishing rotation for either eye or the registered depth."""
    image = np.asarray(bgr)
    matrix = np.array(K, dtype=float, copy=True)
    if (image.ndim not in (2, 3) or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or type(rotate_180) is not bool):
        raise ValueError("invalid camera orientation input")
    if rotate_180:
        image = image[::-1, ::-1]
        matrix[0, 2] = image.shape[1] - 1 - matrix[0, 2]
        matrix[1, 2] = image.shape[0] - 1 - matrix[1, 2]
    return np.ascontiguousarray(image), matrix
