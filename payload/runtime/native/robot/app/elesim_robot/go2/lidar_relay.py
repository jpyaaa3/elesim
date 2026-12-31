"""Robot-side observation relay. Only authenticated local scans enter EleSim DDS."""
from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np

from elesim_protocol.lidar import DdsLidarPublisher, LidarScan
from .lidar_cloud import LidarConfig, MAX_POINT_OFFSET_S
from .lidar_ipc import LidarClient


class RobotLidar:
    def __init__(self, config: LidarConfig, path: str, *, settings, endpoint_id: str,
                 boot_id: str, bridge_boot_id: str, expected_uid: int, connected: Callable[[], bool]):
        self._config, self._settings = config, settings
        self._mount = np.asarray(config.body_from_lidar).reshape(4, 4)
        self._calibration = config.calibration_id
        self._source, self._boot = endpoint_id, boot_id
        self._bridge_boot, self._connected = bridge_boot_id, connected
        self._stats = dict(published=0, rejected=0, errors=0, last_error="")
        self._client = LidarClient(path, expected_uid=expected_uid, boot_id=bridge_boot_id,
                                   on_scan=self._on_scan)
        self._publisher = None

    @property
    def diagnostics(self):
        return dict(self._stats, ipc=self._client.diagnostics)

    def start(self) -> None:
        if self._publisher is not None or not self._connected():
            raise RuntimeError("expected a new relay with a live Unitree control connection")
        self._publisher = DdsLidarPublisher(settings=self._settings, endpoint_id=self._source,
                                            boot_id=self._boot)
        try:
            self._client.start()
        except BaseException:
            self.close()
            raise

    def _on_scan(self, scan: LidarScan):
        # The IPC reader has checked shape, identity, age and stream order.
        # The config can differ across daemon restarts. Never silently relabel it.
        c = self._config
        if (not self._connected() or scan.source_id != "unitree"
                or scan.source_boot_id != self._bridge_boot or len(scan.xyz_m) < 60
                or scan.calibration_id != self._calibration
                or not np.array_equal(scan.body_from_lidar, self._mount)
                or scan.clock_kind != "unitree_ros" or scan.uncertainty_s != c.uncertainty_s
                or scan.ts != scan.raw_time_s + c.stamp_offset_s or scan.deskewed != c.deskewed
                or (scan.point_time_s is not None) != bool(c.time_field)
                or (scan.point_time_s is not None
                    and np.max(np.abs(scan.point_time_s)) > MAX_POINT_OFFSET_S)):
            self._stats["rejected"] += 1
            self._stats["last_error"] = "inactive bridge or mismatched LiDAR measurement"
            return
        try:
            public = replace(scan, source_id=self._source, source_boot_id=self._boot)
            if not self._publisher.publish(public):
                raise RuntimeError("LiDAR publisher closed")
            self._stats["published"] += 1
        except Exception as exc:
            self._stats["errors"] += 1
            self._stats["last_error"] = str(exc)[:160]

    def close(self) -> None:
        try:
            self._client.close()
        finally:
            publisher, self._publisher = self._publisher, None
            if publisher is not None:
                publisher.close()
