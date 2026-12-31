from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    from .lidar_cloud import LidarConfig


@dataclass(frozen=True)
class Go2HardwareConfig:
    enabled: bool = False
    backend: str = "unitree_ros2"
    sport_request_topic: str = "/api/sport/request"
    # pose_source: odom (nav_msgs/Odometry) | sportmodestate (unitree_go SportModeState)
    pose_source: str = "odom"
    odom_topic: str = "/odom"
    sport_state_topic: str = "/sportmodestate"
    leg_sync: bool = True
    lowstate_topic: str = "/lowstate"
    cmd_hz: float = 20.0
    vel_deadband: float = 0.02
    stop_on_zero_vel: bool = True
    # Accepted for compatibility with older installations. Sport Move forwards the admitted command.
    vel_feedback_enable: bool = False
    vel_feedback_kp_vx: float = 0.8
    vel_feedback_kp_vy: float = 0.8
    vel_feedback_kp_wz: float = 1.0
    vel_feedback_max_vx: float = 0.6
    vel_feedback_max_vy: float = 0.6
    vel_feedback_max_wz: float = 1.0
    vel_feedback_max_corr_vx: float = 0.15
    vel_feedback_max_corr_vy: float = 0.15
    vel_feedback_max_corr_wz: float = 0.25
    vel_heading_hold_enable: bool = False
    vel_heading_hold_kp: float = 2.5
    vel_heading_hold_ki: float = 0.4
    vel_heading_hold_kd: float = 0.15
    vel_heading_hold_max_wz: float = 0.5
    vel_heading_hold_integral_max: float = 0.35
    stand_on_start: str = "none"
    # Gait mode applied after stand_on_start: none | static_walk | trot_run | economic_gait
    gait_on_start: str = "none"
    shutdown_mode: str = "damp"
    world_frame_offset_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    world_frame_yaw_deg: float = 0.0
    # Absolute path to the unitree_ros2 workspace root.
    ros_workspace: str = ""
    # Unitree DDS is confined to a dedicated physical interface and domain.
    network_interface: str = ""
    ros_domain_id: int | None = None
    ipc_socket_path: str = "/run/elesim-unitree/bridge.sock"
    ipc_robot_user: str = "elesim"
    ipc_bridge_user: str = "elesim-unitree"
    ipc_heartbeat_interval_s: float = 0.1
    obstacles_avoid_request_topic: str = "/api/obstacles_avoid/request"
    obstacles_avoid_api_id: int = 1001
    # Periodic ROS2 link diagnostics on Jetson (0 = disabled).
    status_log_interval_s: float = 0.0

    pose_timeout_s: float = 0.5
    # Used only until a finite measured body pose has been received. These
    # are in the source world frame, before world_frame_offset/yaw.
    fallback_position_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.32)
    fallback_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # A missing profile leaves both the private subscription and public
    # capability off. Never derive physical calibration from the Sim model.
    lidar: LidarConfig | None = None

    @property
    def lidar_socket_path(self) -> str:
        return self.ipc_socket_path + ".lidar"

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("go2.enabled requires a boolean")
        if self.lidar is not None:
            from .lidar_cloud import LidarConfig
            if not isinstance(self.lidar, LidarConfig):
                raise ValueError("go2.lidar requires a calibrated LiDAR profile")
        if (type(self.pose_timeout_s) not in (float, int) or not math.isfinite(self.pose_timeout_s)
                or self.pose_timeout_s <= 0):
            raise ValueError("go2.pose_timeout_s must be finite and positive")
        for name in ("fallback_position_xyz", "fallback_rpy"):
            if not isinstance(getattr(self, name), (tuple, list)):
                raise ValueError(f"go2.{name} requires a vector")
            if any(type(v) not in (float, int) for v in getattr(self, name)):
                raise ValueError(f"go2.{name} must contain numeric values")
            values = tuple(float(v) for v in getattr(self, name))
            if len(values) != 3 or not all(math.isfinite(v) for v in values):
                raise ValueError(f"go2.{name} must contain three finite values")
            object.__setattr__(self, name, values)

    def is_active(self, *, use_go2: bool) -> bool:
        return bool(self.enabled) and bool(use_go2) and str(self.backend).strip().lower() == "unitree_ros2"
