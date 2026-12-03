"""Arm speed calibration shared by physical and simulated endpoints."""
from dataclasses import dataclass
import math


@dataclass(frozen=True, kw_only=True)
class ArmSpeedProfile:
    profile_vel_linear: int = 240
    profile_vel_roll: int = 240
    profile_vel_seg1: int = 60
    profile_vel_seg2: int = 60
    max_linear_m_s: float = .20
    max_roll_rad_s: float = 3.5
    max_bend_rad_s: float = 1.


def motor_speed_limits(profile, mapping):
    """Native controller's four software slew ceilings in motor degrees/s."""
    def convert(rate, motor_span, joint_span):
        if not all(math.isfinite(x) and x > 0 for x in (rate, motor_span, joint_span)):
            raise ValueError('arm speed and axis spans must be finite and positive')
        return rate * motor_span / joint_span

    return (
        convert(profile.max_linear_m_s, mapping.linear_u_max - mapping.linear_u_min,
                mapping.linear_q_max_m - mapping.linear_q_min_m),
        convert(profile.max_roll_rad_s, mapping.roll_u_max - mapping.roll_u_min,
                mapping.roll_q_max_rad - mapping.roll_q_min_rad),
        convert(profile.max_bend_rad_s, mapping.seg_u_max - mapping.seg_u_min,
                mapping.seg1_q_max_rad - mapping.seg1_q_min_rad),
        convert(profile.max_bend_rad_s, mapping.seg_u_max - mapping.seg_u_min,
                mapping.seg2_q_max_rad - mapping.seg2_q_min_rad),
    )
