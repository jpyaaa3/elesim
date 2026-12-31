"""Unitree-side observation only. The control executor never handles a cloud."""
from __future__ import annotations

from contextlib import ExitStack
import threading
import time

from .lidar_cloud import LidarConfig, cloud_scan
from .lidar_ipc import LidarServer


class PrivateLidar:
    def __init__(self, config: LidarConfig, path: str, *, context, expected_uid: int, boot_id: str):
        self._config, self._context, self._boot = config, context, boot_id
        self._server = LidarServer(path, expected_uid=expected_uid, boot_id=boot_id)
        self._stats = dict(received=0, rejected=0, dropped=0, last_error="")
        self._stop = threading.Event()
        self._resources = ExitStack()
        self._thread = None

    @property
    def diagnostics(self):
        return dict(self._stats, ipc=self._server.diagnostics)

    def start(self) -> None:
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2

        if self._stop.is_set() or self._thread is not None or not self._context.ok():
            raise RuntimeError("expected a new LiDAR stream with an active private ROS context")
        with ExitStack() as resources:
            self._server.start()
            resources.callback(self._server.close)
            node = Node("elesim_go2_lidar", context=self._context, use_global_arguments=False,
                        enable_rosout=False, start_parameter_services=False)
            resources.callback(node.destroy_node)
            qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.BEST_EFFORT,
                             durability=DurabilityPolicy.VOLATILE)
            node.create_subscription(PointCloud2, "/utlidar/cloud", self._on_cloud, qos)
            executor = SingleThreadedExecutor(context=self._context)
            resources.callback(executor.shutdown, timeout_sec=1.)
            executor.add_node(node)
            resources.callback(executor.remove_node, node)
            worker = threading.Thread(target=self._spin, args=(executor,),
                                      name="unitree-cloud", daemon=True)
            worker.start()
            self._thread = worker
            self._resources = resources.pop_all()

    def _on_cloud(self, message):
        self._stats["received"] += 1
        try:
            scan = cloud_scan(message, self._config, boot_id=self._boot,
                              seq=self._stats["received"], received_s=time.time())
            if not self._server.submit(scan):
                self._stats["dropped"] += 1
        except Exception as exc:
            self._stats["rejected"] += 1
            self._stats["last_error"] = str(exc)[:160]

    def _spin(self, executor):
        log_at = time.monotonic() + 5.
        while not self._stop.is_set() and self._context.ok():
            try:
                executor.spin_once(timeout_sec=.05)
            except Exception as exc:
                self._stats["last_error"] = str(exc)[:160]
                self._stop.wait(.1)
            if time.monotonic() >= log_at:
                print(f"[unitree-lidar] {self.diagnostics}", flush=True)
                log_at = time.monotonic() + 5.

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.)
        self._resources.close()
