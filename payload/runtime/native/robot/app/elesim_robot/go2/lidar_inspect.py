"""Bounded metadata-only observation for the dedicated Unitree bridge."""
from __future__ import annotations

from contextlib import ExitStack
from threading import Event
import time


_SECONDS = 5.
_CLOUD = "/utlidar/cloud"
_IMU = "/utlidar/imu"


def _label(value):
    return value[:128] if isinstance(value, str) else ""


def _publishers(node, topic):
    # Our own subscription would appear in a graph-wide topic query even
    # without a sensor. Only report offered endpoints on the two inputs.
    sources = node.get_publishers_info_by_topic(topic)
    offers = []
    for source in sources[:8]:
        qos = source.qos_profile
        offers.append(dict(type=_label(source.topic_type), reliability=qos.reliability.name,
                           durability=qos.durability.name, history=qos.history.name, depth=qos.depth))
    return dict(publisher_count=len(sources), publishers=offers)


class _Stream:
    """Keep a bounded description and aggregates, never a ROS message."""

    def __init__(self, topic: str, expected_type: str):
        self.topic = topic
        self.expected_type = expected_type
        self.messages = self.invalid_stamps = self.nonincreasing_stamps = self.frame_changes = 0
        self.first = self.last = self.previous_stamp = None
        self.min_delta = self.max_delta = None
        self.frame_id = ""
        self.layout = {}

    def _describe(self, msg):
        if self.topic == _CLOUD:
            fields = [dict(name=_label(f.name), datatype=f.datatype, count=f.count, offset=f.offset)
                      for f in msg.fields[:64]]
            self.layout = dict(width=msg.width, height=msg.height, point_step=msg.point_step,
                               row_step=msg.row_step, data_bytes=len(msg.data), is_dense=msg.is_dense,
                               is_bigendian=msg.is_bigendian, fields=fields, field_count=len(msg.fields))
        else:
            # Imu has a fixed IDL. Inspect its type description only.
            self.layout = dict(fields=msg.get_fields_and_field_types())

    def observe(self, msg):
        now, received = time.monotonic(), time.time()
        frame_id = _label(msg.header.frame_id)
        if not self.messages:
            self.first = now
            self.frame_id = frame_id
            self._describe(msg)
        elif self.frame_id != frame_id:
            self.frame_changes += 1
            self.frame_id = frame_id
        self.messages += 1
        self.last = now
        stamp = msg.header.stamp
        if (not 0 <= stamp.sec < 2**31 or not 0 <= stamp.nanosec < 10**9
                or not (stamp.sec or stamp.nanosec)):
            self.invalid_stamps += 1
            return
        ns = stamp.sec * 10**9 + stamp.nanosec
        if self.previous_stamp is not None and ns <= self.previous_stamp:
            self.nonincreasing_stamps += 1
        self.previous_stamp = ns
        # This is a clock difference, not a measured transport delay.
        delta = received - ns / 1e9
        self.min_delta = delta if self.min_delta is None else min(self.min_delta, delta)
        self.max_delta = delta if self.max_delta is None else max(self.max_delta, delta)

    def report(self, node):
        span = self.last - self.first if self.messages else 0.
        return dict(topic=self.topic, expected_type=self.expected_type, messages=self.messages,
                    received_hz=(self.messages-1) / span if span > 0. else None,
                    frame_id=self.frame_id, frame_changes=self.frame_changes,
                    invalid_stamps=self.invalid_stamps, nonincreasing_stamps=self.nonincreasing_stamps,
                    arrival_minus_stamp_s=dict(min=self.min_delta, max=self.max_delta),
                    **self.layout, **_publishers(node, self.topic))


def inspect_lidar(stop_event: Event, *, domain_id: int) -> dict:
    """Run after the daemon has selected the private interface and domain."""
    if type(domain_id) is not int or not 0 <= domain_id <= 232:
        raise ValueError("expected a private Unitree domain")

    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, PointCloud2

    with ExitStack() as resources:
        context = Context()
        context.init(args=[], domain_id=domain_id)
        resources.callback(context.shutdown)
        node = rclpy.create_node("elesim_unitree_lidar_inspect", context=context,
                                 use_global_arguments=False, enable_rosout=False, start_parameter_services=False)
        resources.callback(node.destroy_node)
        executor = SingleThreadedExecutor(context=context)
        resources.callback(executor.shutdown, timeout_sec=.5)
        executor.add_node(node)
        resources.callback(executor.remove_node, node)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        cloud = _Stream(_CLOUD, "sensor_msgs/msg/PointCloud2")
        imu = _Stream(_IMU, "sensor_msgs/msg/Imu")
        node.create_subscription(PointCloud2, cloud.topic, cloud.observe, qos)
        node.create_subscription(Imu, imu.topic, imu.observe, qos)
        start = time.monotonic()
        while not stop_event.is_set() and context.ok():
            left = start + _SECONDS - time.monotonic()
            if left <= 0:
                break
            executor.spin_once(timeout_sec=min(left, .05))
        return dict(duration_s=time.monotonic()-start, interrupted=stop_event.is_set(),
                    cloud=cloud.report(node), imu=imu.report(node),
                    limitations="First-message layout and uncorrected arrival minus header times only. "
                                "Cannot infer calibration, point units, valid point counts, clock offset, "
                                "latency, deskew status or sensor model.")
