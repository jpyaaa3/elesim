"""Yaw-free vertical reference and exact pairing of delayed IMU telemetry."""
from __future__ import annotations

from collections import OrderedDict
from threading import Lock
import math
import time

import numpy as np


def direction(value):
    u = np.asarray(value)
    if (u.shape != (3,) or u.dtype.kind not in 'fiu' or not np.isfinite(u).all()
            or abs(np.linalg.norm(u) - 1.) > 1e-5):
        raise ValueError("expected unit up direction")
    return u / np.linalg.norm(u)


def leveled_from_initial(up):
    """Express initial forward as +X projected onto the plane perpendicular to up."""
    z = direction(up)
    y = np.cross(z, [1., 0., 0.])
    if np.linalg.norm(y) < .1:
        raise ValueError("initial body heading too close to vertical")
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.stack([np.cross(y, z), y, z])
    return T


class GravityPairing:
    """Either arrival order, exact camera identity, one bounded recent window.

    Only the camera driver supplies stationary, native optical observations.
    The wrist rotation here is measured at exposure, never at telemetry receipt.
    """

    def __init__(self, source, boot):
        self.source, self.boot = source, boot
        self._lock = Lock()
        self._frames, self._measurements = OrderedDict(), OrderedDict()
        self._last = -1

    def accept(self, payload, *, source_id, source_boot_id):
        if (source_id, source_boot_id) != (self.source, self.boot):
            return
        obs = payload.get("slam_gravity")
        if not isinstance(obs, dict):
            return
        seq, stamp, key = (obs.get(k) for k in ("seq", "stamp", "calibration_id"))
        if (type(seq) is not int or not 0 <= seq < 2**64 or type(stamp) not in (int, float)
                or not 0 < stamp < 1e12 or not math.isfinite(stamp)
                or type(key) is not str or not 1 <= len(key) <= 256):
            return
        try:
            up = direction(obs.get("up_optical"))
        except (TypeError, ValueError, OverflowError):
            return
        with self._lock:
            if seq <= self._last:
                return
            self._last = seq
            self._measurements[seq, stamp, key] = (time.monotonic(), up)
            if len(self._measurements) > 32:
                self._measurements.popitem(last=False)

    def associate(self, frame, calibration, mount):
        with self._lock:
            now = time.monotonic()
            # Telemetry keys are camera IDs even on a LiDAR-driven timeline.
            # The consumer's pending queue is indexed by the scan ID.
            seq = frame.seq if frame.image_seq is None else frame.image_seq
            stamp = frame.stamp if frame.image_stamp is None else frame.image_stamp
            self._frames[seq, stamp, calibration] = (now, mount[:3, :3].copy(), frame.seq)
            if len(self._frames) > 32:
                self._frames.popitem(last=False)
        return self.poll()

    def poll(self):
        """Complete an exact match even if the last picture preceded the IMU."""
        with self._lock:
            now = time.monotonic()
            matches = []
            for key in tuple(self._measurements):
                when, up = self._measurements[key]
                if now - when > .5:
                    del self._measurements[key]
                elif key in self._frames:
                    seen, rotation, node = self._frames.pop(key)
                    del self._measurements[key]
                    if now - seen <= .5:
                        matches.append((node, direction(rotation @ up)))
            return matches
