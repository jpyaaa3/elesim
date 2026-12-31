from __future__ import annotations

import math
import threading
import time
from dataclasses import replace
from typing import Any, Optional, Tuple

from elesim_robot.go2.config import Go2HardwareConfig
from elesim_robot.go2.obstacles_avoid_api import build_obstacles_avoid_parameter
from elesim_robot.go2.ros_env import bootstrap_ros_python_path, ros_import_hint
from elesim_robot.go2.odom_parser import OdomSample, odom_msg_to_sample, world_to_elesim
from elesim_robot.go2.lowstate_parser import lowstate_motor_sample_genesis_order
from elesim_robot.go2.sport_state_parser import sportmodestate_to_sample
from elesim_robot.go2.sport_api import (
    API_MOVE,
    API_STOP_MOVE,
    build_move_parameter,
    fill_unitree_request,
    shutdown_api_id,
    gait_on_start_api_id,
    sport_pose_api_id,
    stand_api_id,
    velocity_below_deadband,
)
from elesim_protocol.tracing import sampled_traced, traced


def _ros_topic(name: str) -> str:
    topic = str(name).strip()
    if not topic:
        return topic
    if not topic.startswith("/"):
        topic = "/" + topic
    return topic


def _age_s(now_s: float, last_s: float) -> Optional[float]:
    if last_s <= 0.0:
        return None
    return max(0.0, float(now_s) - float(last_s))


def _fmt_age(now_s: float, last_s: float) -> str:
    age = _age_s(now_s, last_s)
    if age is None:
        return "never"
    return f"{age:.3f}s ago"


class UnitreeRos2Bridge:
    """Jetson-side bridge: elesim go2_vel -> unitree_ros2 Sport API; pose topic -> base state."""

    def __init__(
        self,
        cfg: Go2HardwareConfig,
        *,
        ros_args: tuple[str, ...] = (),
    ) -> None:
        self._cfg = cfg
        self._ros_args = tuple(str(value) for value in ros_args)
        self._pose_source = str(cfg.pose_source).strip().lower()
        self._lock = threading.Lock()
        self._last_valid_pose: Optional[OdomSample] = None
        self._reported_pose_source = None
        self._pose_received_at = 0.0
        self._latest: Optional[OdomSample] = None
        self._latest_leg_q: Optional[Tuple[float, ...]] = None
        self._latest_leg_dq: Optional[Tuple[float, ...]] = None
        self._latest_leg_torque_nm: Optional[Tuple[float, ...]] = None
        self._target_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._cmd_period = 1.0 / max(float(cfg.cmd_hz), 1.0)
        self._t_last_cmd = 0.0
        self._started = False
        self._stop_event = threading.Event()
        self._spin_thread: Optional[threading.Thread] = None
        self._node: Any = None
        self._pub: Any = None
        self._obstacles_pub: Any = None
        self._Request: Any = None
        self._sport_request_topic = _ros_topic(cfg.sport_request_topic)
        self._obstacles_request_topic = _ros_topic(cfg.obstacles_avoid_request_topic)
        self._obstacles_avoid_api_id = int(cfg.obstacles_avoid_api_id)
        self._pose_topic = (
            _ros_topic(cfg.sport_state_topic)
            if self._pose_source == "sportmodestate"
            else _ros_topic(cfg.odom_topic)
        )
        self._lowstate_topic = _ros_topic(cfg.lowstate_topic)
        self._pose_rx_count = 0
        self._lowstate_rx_count = 0
        self._api_pub_count = 0
        self._t_last_pose_rx = 0.0
        self._t_last_lowstate_rx = 0.0
        self._t_last_status_log = 0.0
        self._last_api_id = 0
        self._last_api_parameter = ""
        self._spin_ok = False
        self._spin_error = ""
        self._context: Any = None
        self._executor: Any = None
        self._lidar = None

    def start(self) -> None:
        if self._started:
            return
        self._import_ros()
        self._init_ros_context()
        self._node = self._RosNode(
            "elesim_go2_bridge",
            context=self._context,
        )
        self._executor = self._SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._pub = self._node.create_publisher(self._Request, self._sport_request_topic, 10)
        self._obstacles_pub = self._node.create_publisher(self._Request, self._obstacles_request_topic, 10)
        if self._pose_source == "sportmodestate":
            self._node.create_subscription(
                self._SportModeState,
                self._pose_topic,
                self._on_sportmodestate,
                10,
            )
        else:
            self._node.create_subscription(
                self._Odometry,
                self._pose_topic,
                self._on_odom,
                10,
            )
        if bool(self._cfg.leg_sync):
            self._node.create_subscription(
                self._LowState,
                self._lowstate_topic,
                self._on_lowstate,
                10,
            )
        self._stop_event.clear()
        self._spin_thread = threading.Thread(target=self._spin_loop, name="go2-ros2-spin", daemon=True)
        self._spin_thread.start()
        self._started = True
        stand_id = stand_api_id(self._cfg.stand_on_start)
        if stand_id is not None:
            self._publish_api(stand_id, "")
        gait_id = gait_on_start_api_id(self._cfg.gait_on_start)
        if gait_id is not None:
            self._publish_api(gait_id, "")
        print(
            "[go2_bridge] started | sport=%s pose=%s(%s) leg_sync=%s lowstate=%s cmd_hz=%.1f status_log=%.1fs gait_on_start=%s"
            % (
                self._sport_request_topic,
                self._pose_source,
                self._pose_topic,
                bool(self._cfg.leg_sync),
                self._lowstate_topic if bool(self._cfg.leg_sync) else "-",
                float(self._cfg.cmd_hz),
                float(self._cfg.status_log_interval_s),
                str(self._cfg.gait_on_start).strip().lower(),
            )
        )

    def start_lidar(self, *, boot_id: str, expected_uid: int) -> None:
        from .lidar_bridge import PrivateLidar

        if not self._started or self._cfg.lidar is None or self._lidar is not None:
            raise RuntimeError("private LiDAR requires a running, configured bridge")
        lidar = PrivateLidar(self._cfg.lidar, self._cfg.lidar_socket_path,
                             context=self._context, expected_uid=expected_uid, boot_id=boot_id)
        lidar.start()
        self._lidar = lidar

    def stop(self) -> None:
        if not self._started:
            return
        shutdown_id = shutdown_api_id(self._cfg.shutdown_mode)
        if shutdown_id is not None:
            try:
                self._publish_api(shutdown_id, "")
            except Exception:
                pass
        self._stop_event.set()
        if self._lidar is not None:
            try:
                self._lidar.close()
            except Exception as exc:
                print(f"[go2_bridge] LiDAR cleanup failed: {exc}", flush=True)
            self._lidar = None
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=2.0)
            self._spin_thread = None
        try:
            if self._executor is not None and self._node is not None:
                self._executor.remove_node(self._node)
        except Exception:
            pass
        try:
            if self._node is not None:
                self._node.destroy_node()
        except Exception:
            pass
        self._node = None
        self._pub = None
        self._obstacles_pub = None
        self._started = False
        if self._executor is not None:
            try:
                self._executor.shutdown(timeout_sec=1.0)
            except Exception:
                pass
            self._executor = None
        if self._context is not None:
            try:
                if self._context.ok():
                    self._context.shutdown()
            except Exception:
                pass
            self._context = None
        print("[go2_bridge] stopped")

    @sampled_traced("go2.set_velocity", sample_key="go2.set_velocity", every=10, kind="producer")
    def set_velocity(self, vx: float, vy: float, wz: float) -> None:
        with self._lock:
            self._target_vel = (float(vx), float(vy), float(wz))
        if self._should_stop(vx, vy, wz):
            if bool(self._cfg.stop_on_zero_vel):
                self._publish_api(API_STOP_MOVE, "")
            return
        self._publish_move(vx, vy, wz)
        self._t_last_cmd = time.time()

    @traced("go2.call_sport_pose", kind="producer")
    def call_sport_pose(self, pose: str) -> None:
        api_id = sport_pose_api_id(pose)
        if api_id is None:
            raise ValueError(f"unknown GO2 sport pose: {pose}")
        with self._lock:
            was_driving = not self._should_stop(*self._target_vel)
            self._target_vel = (0.0, 0.0, 0.0)
        # StopMove resets the firmware posture. Preserve the starting posture
        # when transitioning directly between seated, standing and prone.
        if was_driving and self._cfg.stop_on_zero_vel:
            self._publish_api(API_STOP_MOVE, "")
        self._publish_api(int(api_id), "")
        self._t_last_cmd = time.time()
        print("[go2_bridge] sport_pose=%s api_id=%d" % (str(pose).strip().lower(), int(api_id)))

    @traced("go2.set_obstacles_avoid", kind="producer")
    def set_obstacles_avoid(self, enabled: bool) -> None:
        parameter = build_obstacles_avoid_parameter(enable=bool(enabled))
        self._publish_obstacles_avoid_api(int(self._obstacles_avoid_api_id), parameter)
        print(
            "[go2_bridge] obstacles_avoid enable=%s api_id=%d topic=%s"
            % (bool(enabled), int(self._obstacles_avoid_api_id), self._obstacles_request_topic)
        )

    def tick_cmd(self, now_s: Optional[float] = None) -> None:
        if not self._started:
            return
        now = float(now_s if now_s is not None else time.time())
        with self._lock:
            vx, vy, wz = self._target_vel
        if self._should_stop(vx, vy, wz):
            return
        if (now - self._t_last_cmd) < self._cmd_period:
            return
        self._publish_move(vx, vy, wz)
        self._t_last_cmd = now

    def latest_state(self) -> Optional[OdomSample]:
        with self._lock:
            if (self._latest is not None and self._latest.pose_source == "measured"
                    and time.monotonic() - self._pose_received_at > self._cfg.pose_timeout_s):
                return self._fallback_pose("Body pose timed out", time.time())
            return self._latest

    def maybe_log_status(self, now_s: Optional[float] = None) -> None:
        interval = float(self._cfg.status_log_interval_s)
        if interval <= 0.0:
            return
        now = float(now_s if now_s is not None else time.time())
        with self._lock:
            if self._t_last_status_log > 0.0 and (now - self._t_last_status_log) < interval:
                return
            self._t_last_status_log = now
            pose_rx = int(self._pose_rx_count)
            lowstate_rx = int(self._lowstate_rx_count)
            api_pub = int(self._api_pub_count)
            t_pose = float(self._t_last_pose_rx)
            t_low = float(self._t_last_lowstate_rx)
            target_vel = tuple(float(v) for v in self._target_vel)
            sample = self._latest
            leg_q = self._latest_leg_q
            leg_torque_nm = self._latest_leg_torque_nm
            last_api_id = int(self._last_api_id)
            last_api_parameter = str(self._last_api_parameter)
            spin_ok = bool(self._spin_ok)
            spin_error = str(self._spin_error)

        pose_age = _fmt_age(now, t_pose)
        low_age = _fmt_age(now, t_low)
        spin_state = "ok" if spin_ok else ("failed" if spin_error else "starting")

        if sample is None:
            pos_txt = "none"
            rpy_txt = "none"
            lin_txt = "none"
            ang_txt = "none"
        else:
            pos_txt = "(%.3f, %.3f, %.3f)" % (sample.pos[0], sample.pos[1], sample.pos[2])
            rpy_txt = "(%.3f, %.3f, %.3f)" % (sample.rpy[0], sample.rpy[1], sample.rpy[2])
            lin_txt = "(%.3f, %.3f, %.3f)" % (
                sample.lin_vel_body[0],
                sample.lin_vel_body[1],
                sample.lin_vel_body[2],
            )
            ang_txt = "(%.3f, %.3f, %.3f)" % (
                sample.ang_vel_body[0],
                sample.ang_vel_body[1],
                sample.ang_vel_body[2],
            )

        if leg_q is not None and len(leg_q) == 12:
            legs_txt = "12 joints FL=(%.2f,%.2f,%.2f)" % (leg_q[0], leg_q[1], leg_q[2])
        elif leg_q is not None:
            legs_txt = f"{len(leg_q)} joints"
        else:
            legs_txt = "none"
        if leg_torque_nm is not None and len(leg_torque_nm) == 12:
            legs_txt += " torque FL=(%.2f,%.2f,%.2f)Nm" % (
                float(leg_torque_nm[0]),
                float(leg_torque_nm[1]),
                float(leg_torque_nm[2]),
            )

        warn = ""
        if pose_rx == 0:
            warn = f" | WARNING: no pose on {self._pose_topic}"
        elif t_pose > 0.0 and (now - t_pose) > max(1.0, interval * 2.0):
            warn = f" | WARNING: pose stale ({pose_age})"
        if bool(self._cfg.leg_sync) and lowstate_rx == 0:
            warn += f" | WARNING: no lowstate on {self._lowstate_topic}"

        print(
            "[go2_bridge] status | spin=%s | pub=%s pose_rx=%d(%s) lowstate_rx=%d(%s) api_pub=%d"
            % (spin_state, self._sport_request_topic, pose_rx, pose_age, lowstate_rx, low_age, api_pub)
        )
        print(
            "[go2_bridge]   target_vel=%s | pos=%s rpy=%s | vel_body=%s ang_body=%s | legs=%s"
            % (
                "(%.2f, %.2f, %.2f)" % target_vel,
                pos_txt,
                rpy_txt,
                lin_txt,
                ang_txt,
                legs_txt,
            )
        )
        if last_api_id > 0:
            param_short = last_api_parameter if len(last_api_parameter) <= 80 else (last_api_parameter[:77] + "...")
            print("[go2_bridge]   last_api id=%d param=%s%s" % (last_api_id, param_short, warn))
        else:
            print("[go2_bridge]   last_api=none%s" % warn)
        if spin_error:
            print("[go2_bridge]   spin_error=%s" % spin_error)

    def _should_stop(self, vx: float, vy: float, wz: float) -> bool:
        return velocity_below_deadband(vx, vy, wz, float(self._cfg.vel_deadband))

    def _publish_move(self, vx: float, vy: float, wz: float) -> None:
        self._publish_api(API_MOVE, build_move_parameter(vx, vy, wz))

    def _publish_api(self, api_id: int, parameter: str) -> None:
        self._publish_request(self._pub, int(api_id), str(parameter), identity_id=0, noreply=True)

    def _publish_obstacles_avoid_api(self, api_id: int, parameter: str) -> None:
        self._publish_request(self._obstacles_pub, int(api_id), str(parameter), identity_id=1, noreply=False)

    def _publish_request(
        self,
        pub: Any,
        api_id: int,
        parameter: str,
        *,
        identity_id: int,
        noreply: bool,
    ) -> None:
        if pub is None or self._Request is None:
            return
        msg = self._Request()
        fill_unitree_request(
            msg,
            api_id=int(api_id),
            parameter=str(parameter),
            identity_id=int(identity_id),
            noreply=bool(noreply),
        )
        pub.publish(msg)
        with self._lock:
            self._api_pub_count += 1
            self._last_api_id = int(api_id)
            self._last_api_parameter = str(parameter)

    def _on_odom(self, msg: Any) -> None:
        now = time.time()
        try:
            stamp = msg.header.stamp
            ts = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        except Exception:
            ts = now
        try:
            pose = msg.pose.pose
            twist = msg.twist.twist
            sample = odom_msg_to_sample(
                position=(pose.position.x, pose.position.y, pose.position.z),
                orientation_quat_xyzw=(
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w,
                ),
                lin_vel_world=(twist.linear.x, twist.linear.y, twist.linear.z),
                ang_vel_world=(twist.angular.x, twist.angular.y, twist.angular.z),
                timestamp_s=ts,
                offset_xyz=self._cfg.world_frame_offset_xyz,
                yaw_deg=float(self._cfg.world_frame_yaw_deg),
            )
        except Exception as exc:
            with self._lock:
                self._store_pose(self._fallback_pose(str(exc), now), now)
            return
        with self._lock:
            self._store_pose(sample, now)

    def _attach_leg_state(self, sample: OdomSample) -> OdomSample:
        if self._latest_leg_q is not None:
            return replace(
                sample,
                leg_q=self._latest_leg_q,
                leg_dq=self._latest_leg_dq,
                leg_torque_nm=self._latest_leg_torque_nm,
            )
        return sample

    def _fallback_pose(self, reason: str, now: float) -> OdomSample:
        last = self._last_valid_pose
        if last is None:
            pos, rpy = world_to_elesim(
                self._cfg.fallback_position_xyz, self._cfg.fallback_rpy,
                self._cfg.world_frame_offset_xyz, self._cfg.world_frame_yaw_deg)
            source = "configured_default"
        else:
            pos, rpy, source = last.pos, last.rpy, "last_valid"
        return OdomSample(
            pos=pos, rpy=rpy, lin_vel_body=(0., 0., 0.),
            ang_vel_body=(0., 0., 0.), timestamp_s=now,
            pose_source=source, pose_reason=str(reason)[:512])

    def _store_pose(self, sample: OdomSample, now: float) -> None:
        """Caller holds the lock; never turn a substituted pose into history."""
        if not math.isfinite(sample.timestamp_s) or not all(math.isfinite(v) for vector in (
                sample.pos, sample.rpy, sample.lin_vel_body, sample.ang_vel_body)
                for v in vector):
            sample = self._fallback_pose("Non-finite body state", now)
        if sample.pose_source == "measured":
            self._last_valid_pose = sample
            self._pose_received_at = time.monotonic()
            self._pose_rx_count += 1
            self._t_last_pose_rx = now
        self._latest = self._attach_leg_state(sample)
        if self._reported_pose_source != sample.pose_source:
            self._reported_pose_source = sample.pose_source
            print(f"[go2_bridge] body pose source={sample.pose_source} "
                  f"reason={sample.pose_reason or 'valid measured pose'}", flush=True)

    @sampled_traced(
        "go2.sportmodestate.receive",
        sample_key="go2.sportmodestate.receive",
        every=50,
        kind="consumer",
    )
    def _on_sportmodestate(self, msg: Any) -> None:
        now = time.time()
        try:
            sample = sportmodestate_to_sample(
                msg,
                offset_xyz=self._cfg.world_frame_offset_xyz,
                yaw_deg=float(self._cfg.world_frame_yaw_deg),
            )
        except Exception as exc:
            with self._lock:
                self._store_pose(self._fallback_pose(str(exc), now), now)
            return
        with self._lock:
            self._store_pose(sample, now)

    @sampled_traced("go2.lowstate.receive", sample_key="go2.lowstate.receive", every=50, kind="consumer")
    def _on_lowstate(self, msg: Any) -> None:
        now = time.time()
        try:
            motor_sample = lowstate_motor_sample_genesis_order(msg)
        except Exception as exc:
            print(f"[go2_bridge] lowstate parse failed: {exc}")
            return
        with self._lock:
            self._lowstate_rx_count += 1
            self._t_last_lowstate_rx = now
            self._latest_leg_q = motor_sample.q
            self._latest_leg_dq = motor_sample.dq
            self._latest_leg_torque_nm = motor_sample.torque_nm
            if self._latest is not None:
                self._latest = replace(
                    self._latest,
                    leg_q=motor_sample.q,
                    leg_dq=motor_sample.dq,
                    leg_torque_nm=motor_sample.torque_nm,
                )

    def _import_ros(self) -> None:
        bootstrap_ros_python_path(config_workspace=str(self._cfg.ros_workspace))
        try:
            import rclpy
            from nav_msgs.msg import Odometry
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from unitree_api.msg import Request
            from unitree_go.msg import LowState, SportModeState
        except ImportError as exc:
            raise RuntimeError(ros_import_hint(config_workspace=str(self._cfg.ros_workspace))) from exc
        self._rclpy = rclpy
        self._RosContext = Context
        self._SingleThreadedExecutor = SingleThreadedExecutor
        self._Odometry = Odometry
        self._SportModeState = SportModeState
        self._LowState = LowState
        self._Request = Request
        self._RosNode = Node

    def _init_ros_context(self) -> None:
        self._context = self._RosContext()
        domain_id = self._cfg.ros_domain_id
        try:
            if domain_id is None:
                self._context.init(args=list(self._ros_args))
            else:
                self._context.init(
                    args=list(self._ros_args),
                    domain_id=int(domain_id),
                )
        except TypeError:
            # Older Humble patch releases only read ROS_DOMAIN_ID. Refuse to
            # pretend an explicitly different Unitree domain was selected.
            if domain_id is not None:
                raise RuntimeError(
                    "this rclpy build cannot create the explicit Unitree ROS "
                    "domain; upgrade ROS 2 because sharing the EleSim DDS "
                    "domain is forbidden"
                )
            self._context.init(args=list(self._ros_args))

    def _spin_loop(self) -> None:
        try:
            self._spin_ok = True
            while (
                not self._stop_event.is_set()
                and self._context is not None
                and self._context.ok()
            ):
                self._executor.spin_once(timeout_sec=0.05)
        except Exception as exc:
            self._spin_error = str(exc)
            print(f"[go2_bridge] spin failed: {exc}")
        finally:
            self._spin_ok = False
