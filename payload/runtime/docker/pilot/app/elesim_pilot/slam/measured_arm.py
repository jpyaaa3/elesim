"""Source-clock arm history for point-by-point rejection during RGB loss."""
from __future__ import annotations

from collections import deque
from threading import Lock

from elesim_protocol import ProtocolError


class MeasuredArm:
    """Keep telemetry on the selected Robot timeline. No target or body pose inputs."""

    def __init__(self, source, boot):
        self.identity = (source, boot)
        self._lock = Lock()
        self._window = deque(maxlen=64)
        self._last_mono = -1.
        self._offset = None

    def clear(self):
        with self._lock:
            self._window.clear()

    def accept(self, payload, *, source_id, source_boot_id):
        if (source_id, source_boot_id) != self.identity or "slam_arm_samples" not in payload:
            return
        from elesim_protocol.payloads import validate_slam_arm_samples

        try:
            rows = validate_slam_arm_samples(payload)
        except ProtocolError:
            return
        with self._lock:
            if rows[-1][1] <= self._last_mono:
                return
            if rows[0][1] > self._last_mono:
                # Non-overlap may indicate a Robot-side fault/reset. Never
                # interpolate between two batches without a common sample.
                self._window.clear()
                self._offset = None
            for wall, mono, *q in rows:
                if mono <= self._last_mono:
                    continue
                offset = wall - mono
                if (self._offset is None or abs(offset-self._offset) >= .002
                        or (self._window and wall <= self._window[-1][0])):
                    self._window.clear()
                    self._offset = offset
                self._last_mono = mono
                self._window.append((wall, tuple(q)))

    def awaiting(self, frame):
        if frame.lidar is None:
            return False
        end = frame.lidar_stamp if frame.lidar_stamp is not None else frame.stamp
        if frame.point_time_s is not None and len(frame.point_time_s):
            end += float(frame.point_time_s.max())
        with self._lock:
            # Older firmware never supplies this window. Do not wait on it.
            return bool(self._window and 0. < end-self._window[-1][0] <= .25)

    def samples(self, stamp, photos=()):
        with self._lock:
            recent = [(t, q) for t, q in self._window if abs(t-stamp) <= .25]
        # Do not splice a photo across a reset of the encoder history.
        # Without encoder coverage the optical channel remains a fallback.
        values = dict(recent or photos)
        if len(values) > 64:
            times = sorted(values, key=lambda t: abs(stamp-t))[:64]
        else:
            times = values.keys()
        return tuple((t, values[t]) for t in sorted(times))
