"""Isolated, latest-only DDS endpoints shared by bounded sensor streams."""
from __future__ import annotations

from typing import Optional
import uuid

from .dds_transport import DdsRuntimeSettings, DdsTransportError, peer_node_key, ros_name_component


def _validate_topic(value: object) -> str:
    topic = str(value).strip()
    if (
        not topic.startswith("/")
        or len(topic) > 512
        or any(character.isspace() for character in topic)
    ):
        raise ValueError("DDS sensor topic must be an absolute ROS topic")
    return topic


class SensorEndpoint:
    def __init__(
        self,
        *,
        topic: str,
        endpoint_id: str,
        settings: Optional[DdsRuntimeSettings],
        node_suffix: str,
        sensor_kind: str,
    ) -> None:
        self.topic = _validate_topic(topic)
        self.endpoint_id = str(endpoint_id).strip() or sensor_kind
        self.settings = settings or DdsRuntimeSettings.from_env(
            endpoint_id=self.endpoint_id
        )
        ros_args = self.settings.apply_environment()
        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.duration import Duration
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import (
                DurabilityPolicy,
                HistoryPolicy,
                QoSProfile,
                ReliabilityPolicy,
            )
        except ImportError as exc:
            raise DdsTransportError(
                "ROS 2 sensor transport is unavailable. Source the ROS 2 and "
                "EleSim interfaces overlays before starting this role."
            ) from exc
        self._context = Context()
        try:
            self._context.init(
                args=list(ros_args),
                domain_id=self.settings.domain_id,
            )
        except TypeError:
            self._context.init(args=list(ros_args))
        node_name = (
            f"elesim_{sensor_kind}_{node_suffix}_"
            f"{peer_node_key(self.endpoint_id)}_"
            f"{ros_name_component(uuid.uuid4().hex, fallback='node')}"
        )[:255]
        self._node = rclpy.create_node(
            node_name,
            context=self._context,
            namespace=self.settings.namespace,
            use_global_arguments=True,
        )
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            lifespan=Duration(seconds=1.0),
        )
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._executor.remove_node(self._node)
        except Exception:
            pass
        try:
            self._node.destroy_node()
        finally:
            try:
                self._executor.shutdown(timeout_sec=1.0)
            except Exception:
                pass
            if self._context.ok():
                self._context.shutdown()
