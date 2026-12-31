"""Body scans drive mapping. A source-clock matched left photo is optional."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
import time

import numpy as np

from elesim_protocol import DdsTransportError
from elesim_protocol.lidar import DdsLidarSubscriber, validate_scan

from .recording import Observation
from .source import BrokerSource
from .timing import CaptureClock, _identity, _time


class LidarSource:
    """One bounded scan and photo window, owned by the mapping worker.

    The producer must put capture timestamps on the same source clock. Receipt
    times bound waiting only. They cannot determine the temporal association.
    """
    MAX_SKEW = .010
    WAIT = .12
    BLACKOUT_WAIT = .008
    PHOTO_POLL_MS = 2
    QUEUE = 4

    def __init__(self, topic, settings, source, boot, *, wrist_digest, role, inspection=False):
        self.source, self.boot, self._wrist = _identity(source, boot, wrist_digest)
        if role not in ("robot", "sim"):
            raise ValueError("expected a robot or simulation sensor")
        if type(inspection) is not bool or (inspection and not topic):
            raise ValueError("wrist inspection requires a camera topic and a boolean flag")
        self._inspection = inspection
        self._waiting_s = self.WAIT
        self._settings = settings
        self._camera = (BrokerSource(topic, settings, source, boot,
                                     color_only=not inspection, depth_optional=inspection,
                                     wrist_digest=wrist_digest, role=role) if topic else None)
        self._laser = None
        self._closed = False
        self._scans = deque()
        self._photos = deque()
        # Only exposure times and measured q survive unmatched photo eviction.
        self._joint_samples = deque(maxlen=64)
        self._reference = None
        self._last = None
        self._stats = dict(accepted=0, rejected=0, gaps=0, last_error="", matched_images=0,
                           discarded_images=0, max_pair_skew_s=0., short_wait_scans=0,
                           total_pair_wait_s=0., max_pair_wait_s=0.)

    @property
    def camera_calibration(self):
        return self._camera.camera_calibration if self._camera else ""

    @property
    def metadata(self):
        if self._reference is None:
            raise RuntimeError("waiting for LiDAR calibration")
        return dict(source=self.source, boot=self.boot, baseline_m=None,
                    calibration=self._wrist, lidar_calibration=self._reference[0],
                    T_BL=self._reference[1].copy())

    @property
    def diagnostics(self):
        camera = self._camera.diagnostics if self._camera else {}
        return dict(**self._stats, rejected_identity=getattr(self._laser, "rejected_identity", 0),
                    last_image_seq=camera.get("last_seq", -1),
                    image_rejections=camera.get("rejected", 0),
                    image_error=camera.get("last_error", ""))

    def start(self):
        if self._closed or self._laser is not None:
            raise RuntimeError("LiDAR source closed or already active")
        self._laser = DdsLidarSubscriber(settings=self._settings, endpoint_id="pilot-slam-lidar",
                                         expected_source_id=self.source, expected_boot_id=self.boot)
        try:
            if self._camera:
                self._camera.start()
        except Exception:
            self.close()
            raise

    def close(self):
        self._closed = True
        self.discard_pending()
        try:
            if self._camera:
                self._camera.close()
        finally:
            if self._laser:
                self._laser.close()

    def _admit(self, scan, received):
        validate_scan(scan)
        if (scan.source_id, scan.source_boot_id) != (self.source, self.boot):
            raise ValueError("LiDAR source or boot mismatch")
        if scan.uncertainty_s > self.MAX_SKEW:
            raise ValueError("unverified LiDAR capture time")
        if self._reference is not None:
            calibration, mount, clock, deskewed = self._reference
            if (scan.calibration_id != calibration or scan.clock_kind != clock
                    or scan.deskewed != deskewed or not np.array_equal(scan.body_from_lidar, mount)):
                raise ValueError("LiDAR calibration, clock or timing model changed")
        if self._last is not None:
            seq, stamp, raw, arrival = self._last
            if scan.seq <= seq or scan.ts <= stamp or scan.raw_time_s <= raw:
                raise ValueError("repeated or stale LiDAR observation")
            if scan.ts - stamp > received - arrival + .5:
                raise ValueError("LiDAR capture clock jumped forward")
            self._stats["gaps"] += scan.seq-seq-1
        self._reference = (scan.calibration_id, scan.body_from_lidar.copy(),
                           scan.clock_kind, scan.deskewed)
        self._last = (scan.seq, scan.ts, scan.raw_time_s, received)
        self._scans.append((received, scan))

    def _pair(self, now, *, flush=False):
        if not self._scans:
            return None
        arrival, scan = self._scans[0]
        while self._photos:
            when, photo = self._photos[0]
            if now - when <= .5 and photo.stamp >= scan.ts-self.MAX_SKEW:
                break
            self._photos.popleft()
            self._stats["discarded_images"] += 1
        error, index = min(((abs(pic.stamp-scan.ts), i)
                            for i, (_, pic) in enumerate(self._photos)), default=(np.inf, -1))
        matched = error + scan.uncertainty_s <= self.MAX_SKEW
        if (not matched and self._camera and not flush and len(self._scans) < self.QUEUE
                and now - arrival < self._waiting_s
                and (not self._photos or self._photos[-1][1].stamp <= scan.ts+self.MAX_SKEW)):
            return None
        self._scans.popleft()
        waited = now-arrival
        self._stats["total_pair_wait_s"] += waited
        self._stats["max_pair_wait_s"] = max(self._stats["max_pair_wait_s"], waited)
        if self._waiting_s == self.BLACKOUT_WAIT:
            self._stats["short_wait_scans"] += 1
        if (self._camera and not self._inspection and not matched and not flush and not self._photos
                and (waited >= self.WAIT or len(self._scans) == self.QUEUE-1)):
            # After a full wait in silence let the next body scans through.
            # A returning photo reopens the normal window, even if too late
            # for its own scan. The source-clock test never changes.
            self._waiting_s = self.BLACKOUT_WAIT
        self._stats["accepted"] += 1
        obs = Observation(scan.seq, scan.ts, lidar=scan.xyz_m, point_time_s=scan.point_time_s,
                          lidar_stamp=scan.ts, deskewed=scan.deskewed,
                          capture_clock=CaptureClock(scan.raw_time_s, arrival, scan.clock_kind,
                                                     scan.uncertainty_s))
        if matched:
            self._stats["discarded_images"] += index
            for _ in range(index + 1):
                _, photo = self._photos.popleft()
            self._stats["matched_images"] += 1
            self._stats["max_pair_skew_s"] = max(error, self._stats["max_pair_skew_s"])
            obs = replace(obs, q=photo.q, bgr=photo.bgr, K=photo.K,
                          depth_m=photo.depth_m if self._inspection else None,
                          image_seq=photo.seq, image_stamp=photo.stamp)
        return obs

    def drain(self):
        """Finish only scans already admitted before the operator's stop."""
        return self._pair(time.monotonic(), flush=True)

    def stop_inspection(self):
        if self._inspection:
            self._camera.stop_optional_depth()
            self._inspection = False

    def joint_samples(self, stamp):
        # The tracker accepts offsets within 200 ms. Retain one measurement
        # gap on both sides, never extrapolate from an old photo.
        return tuple((t, q) for t, q in self._joint_samples if abs(t-stamp) <= .25)

    def discard_pending(self):
        self._waiting_s = self.WAIT
        self._joint_samples.clear()
        self._scans.clear()
        self._photos.clear()

    def read(self, timeout_s=.1):
        if not self._laser or self._closed:
            raise RuntimeError("LiDAR source not running")
        deadline = time.monotonic() + _time(timeout_s)
        while True:
            if self._camera:
                photo = self._camera.read(timeout_s=0.)
                if photo is not None:
                    self._waiting_s = self.WAIT
                    if len(self._photos) >= self.QUEUE:
                        self._photos.popleft()
                        self._stats["discarded_images"] += 1
                    self._photos.append((time.monotonic(), photo))
                    self._joint_samples.append((photo.stamp, photo.q.copy()))
            now = time.monotonic()
            ready = self._pair(now)
            if ready is not None:
                return ready
            try:
                poll_until = deadline
                if self._scans:
                    poll_until = min(deadline, self._scans[0][0] + self._waiting_s)
                # The DDS wait below is for LiDAR only. A photo arriving
                # just after its scan cannot wake it. Poll just while a
                # queued scan needs RGB, otherwise leave the reader idle.
                poll_ms = self.PHOTO_POLL_MS if self._scans else 20
                timeout_ms = max(0, min(poll_ms, math.ceil(1000*(poll_until-now))))
                scan = self._laser.recv_latest(timeout_ms=timeout_ms)
                if scan is not None:
                    self._admit(scan, time.monotonic())
            except (DdsTransportError, TypeError, ValueError, OverflowError) as exc:
                self._stats["rejected"] += 1
                self._stats["last_error"] = str(exc)[:256]
            if time.monotonic() >= deadline:
                return self._pair(time.monotonic())
