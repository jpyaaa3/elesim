"""One measured pose in flight and one replaceable deadline for virtual LiDAR."""
from __future__ import annotations

from concurrent.futures import Future
from functools import partial
import math
import threading
import time
from time import monotonic, perf_counter

from elesim_protocol.lidar import DdsLidarPublisher, LidarScan
from elesim_sim.vision.sim_camera.pose_dispatch import MeasuredFrame


class _PublicationWindow:
    """Let one pending DDS write use spare pacing time, without stalling physics."""

    # Keep waiting shorter than a 10 ms tick even if Sim pauses or runs late.
    MAX_WAIT_S = .008
    MIN_SLACK_S = .0015

    def __init__(self):
        self.deadline = 0.
        self.wakeup = threading.Event()

    def offer(self, deadline):
        self.deadline = deadline
        if deadline - perf_counter() >= self.MIN_SLACK_S:
            self.wakeup.set()

    def wait(self):
        # Only the serial sensor worker clears this event. Recheck after
        # clearing so an offer that raced with clear is still observed.
        self.wakeup.clear()
        if self.deadline - perf_counter() < self.MIN_SLACK_S:
            self.wakeup.wait(self.MAX_WAIT_S)


class LidarWorker:
    """The physics owner captures poses. This worker owns ray casting and DDS."""

    def __init__(self, *, hz, settings, endpoint_id, boot_id, stride=1, separate_process=False,
                 pace_publication=False, geometry_factory=None,
                 publisher_factory=DdsLidarPublisher):
        if not 1. <= hz <= 30. or not endpoint_id or not boot_id:
            raise ValueError("virtual LiDAR needs a valid rate and a live Sim identity")
        if type(separate_process) is not bool:
            raise ValueError("expected a boolean LiDAR process setting")
        self._isolated = separate_process and geometry_factory is None
        if self._isolated:
            from .lidar_process import LidarProcess
            geometry_factory = partial(LidarProcess, stride=stride)
        elif geometry_factory is None:
            from .lidar_geometry import LidarGeometry
            geometry_factory = partial(LidarGeometry, stride=stride)
        self.publication_window = _PublicationWindow() if pace_publication else None
        self._period = 1. / hz
        self._geometry = geometry_factory
        self._publisher = publisher_factory
        self._identity = dict(settings=settings, endpoint_id=endpoint_id, boot_id=boot_id)
        self._condition = threading.Condition()
        self._closing = self._writing = False
        self._generation = 0
        self._pose_available = False
        self._epoch = self._configuration = self._pending = None
        self._next_sim = self._next_wall = 0.
        self._stamp, self._sequence = 0., 0
        self.published = self.replaced = self.discarded = self.failures = 0
        self._thread = threading.Thread(target=self._run, name="sim-lidar", daemon=True)
        self._thread.start()

    def suspend(self):
        """Invalidate unfinished scans before reset or scene teardown."""
        with self._condition:
            self._epoch = self._pending = None
            self._pose_available = False
            self._generation += 1
            # No lock is held during DDS publish. Only the explicit scene
            # boundary waits for a publish that already crossed the fence.
            if not self._condition.wait_for(lambda: not self._writing, timeout=2.):
                raise TimeoutError("LiDAR publication did not finish before scene change")

    def reset(self, epoch):
        self.suspend()
        with self._condition:
            self._epoch = epoch
            self._next_sim = self._next_wall = 0.

    def configure(self, spec, epoch, *, timeout_s):
        """Block only at startup or an explicit scene rebuild/rollback barrier."""
        if not math.isfinite(timeout_s) or timeout_s <= 0.:
            raise ValueError("expected positive LiDAR configuration timeout")
        self.suspend()
        ready = Future()
        with self._condition:
            if self._closing or self._configuration is not None:
                raise RuntimeError("LiDAR worker unavailable for scene configuration")
            self._configuration = spec, epoch, ready, monotonic() + timeout_s, self._generation
            self._condition.notify()
        try:
            # The geometry deadline governs admission. Allow the bounded
            # terminate/kill sequence to finish before reporting a failed build.
            ready.result(timeout=timeout_s + (1.2 if self._isolated else 0.))
        except TimeoutError:
            with self._condition:
                if ready.cancel():
                    if self._configuration is not None and self._configuration[2] is ready:
                        self._configuration = None
                    raise
            ready.result(timeout=0.)  # The worker already resolved this future.

    def awaiting_shared_pose(self, camera_hz):
        """After a skipped tick, defer only an equal-rate, periodic camera.

        A successful pose, not a published scan, establishes the cadence.
        Scene changes and pose failures release the camera until the next
        good sample. The sensor worker never waits for a renderer.
        """
        return self._pose_available and camera_hz > 0. and self._period == 1. / camera_hz

    def capture(self, sim_time_s, measured, *, request_wall_s=None):
        """Gate the request on the physics owner, before sampling the actual pose."""
        now = time.monotonic() if request_wall_s is None else request_wall_s
        if now < self._next_wall or sim_time_s + 1e-9 < self._next_sim:
            return None
        self._pose_available = False
        tick = math.floor((sim_time_s + 1e-9) / self._period)
        self._next_sim = (tick + 1) * self._period
        self._next_wall = now + self._period
        with self._condition:
            if self._closing or self._epoch is None:
                return None
        try:
            ticket = measured()
            metadata = ticket.metadata if isinstance(ticket, MeasuredFrame) else ticket
            with self._condition:
                if self._closing or self._epoch != metadata.epoch:
                    return None
                if self._pending is not None:
                    self.replaced += 1
                self._pose_available = True
                self._pending = ticket
                self._condition.notify()
            return ticket
        except Exception as exc:
            self._error(exc)
            return None

    def _error(self, exc):
        self.failures += 1
        if self.failures == 1:
            print(f"[sim-lidar] scan failed: {exc}", flush=True)

    def _publish(self, ticket, geometry, publisher):
        sample = ticket.resolved if isinstance(ticket, MeasuredFrame) else ticket
        stamp = float(sample.capture_time_s)
        if not self._stamp < stamp or time.time() - stamp > 1.:
            self.discarded += 1
            return
        points = geometry.scan(sample)
        if not len(points):
            self.discarded += 1
            return
        scan = LidarScan(
            source_id=self._identity["endpoint_id"], source_boot_id=self._identity["boot_id"],
            seq=self._sequence, ts=stamp, calibration_id=geometry.calibration_id,
            body_from_lidar=geometry.body_from_lidar, xyz_m=points,
            raw_time_s=stamp, clock_kind="sim_wall", uncertainty_s=0., deskewed=True,
        )
        if self.publication_window is not None:
            # Never wait under the submission lock. A reset or a scene swap
            # during the wait still invalidates this scan at the fence below.
            self.publication_window.wait()
        with self._condition:
            if self._closing or self._epoch != sample.epoch or time.time() - stamp > 1.:
                self.discarded += 1
                return
            self._writing = True
        try:
            self._sequence += 1
            self._stamp = stamp
            if not publisher.publish(scan):
                raise RuntimeError("LiDAR publisher is closed")
            self.published += 1
        finally:
            with self._condition:
                self._writing = False
                self._condition.notify_all()

    def _run(self):
        publisher = geometry = None
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closing or self._configuration is not None
                                             or self._pending is not None)
                    if self._closing:
                        return
                    config, self._configuration = self._configuration, None
                    ticket, self._pending = self._pending, None
                if config is not None:
                    spec, epoch, ready, deadline, generation = config

                    def cancelled():
                        return self._closing or self._generation != generation or ready.cancelled()

                    try:
                        if self._isolated:
                            if geometry is not None:
                                geometry.close()
                            geometry = None
                            geometry = self._geometry(spec, timeout_s=deadline-monotonic(),
                                                      cancelled=cancelled)
                        else:
                            geometry = self._geometry(spec)
                        if publisher is None:
                            publisher = self._publisher(**self._identity)
                        with self._condition:
                            if cancelled() or monotonic() > deadline:
                                raise TimeoutError("LiDAR configuration expired or superseded")
                            self._epoch = epoch
                            self._next_sim = self._next_wall = 0.
                            ready.set_result(None)
                    except Exception as exc:
                        if self._isolated and geometry is not None:
                            geometry.close()
                        geometry = None
                        with self._condition:
                            if not ready.cancelled():
                                ready.set_exception(exc)
                    continue
                try:
                    self._publish(ticket, geometry, publisher)
                except Exception as exc:
                    self._error(exc)
        finally:
            try:
                if self._isolated and geometry is not None:
                    geometry.close()
            finally:
                if publisher is not None:
                    publisher.close()

    def close(self):
        with self._condition:
            self._closing = True
            self._pending = None
            if self._configuration is not None:
                self._configuration[2].set_exception(RuntimeError("LiDAR worker closed"))
                self._configuration = None
            self._condition.notify_all()
        self._thread.join(3.)
        if self._thread.is_alive():
            raise TimeoutError("LiDAR worker did not stop")

    def diagnostics(self):
        return dict(published=self.published, replaced=self.replaced,
                    discarded=self.discarded, failures=self.failures)
