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


@dataclass(frozen=True, kw_only=True)
class PhysicalArmProfile:
    """Dynamixel register defaults shared by Robot and Pilot, in motor ID order."""
    profile_vel_linear: int = 218
    profile_vel_roll: int = 218
    profile_vel_seg1: int = 122
    profile_vel_seg2: int = 218
    profile_vel_claw: int = 20
    profile_acc_linear: int = 10
    profile_acc_roll: int = 10
    profile_acc_seg1: int = 6
    profile_acc_seg2: int = 6
    profile_acc_claw: int = 5

    @property
    def arm_velocity(self):
        return (self.profile_vel_linear, self.profile_vel_roll,
                self.profile_vel_seg1, self.profile_vel_seg2)

    @property
    def arm_acceleration(self):
        return (self.profile_acc_linear, self.profile_acc_roll,
                self.profile_acc_seg1, self.profile_acc_seg2)


@dataclass(frozen=True, kw_only=True)
class PhysicalArmLimits(PhysicalArmProfile):
    max_linear_m_s: float = ArmSpeedProfile.max_linear_m_s
    max_roll_rad_s: float = ArmSpeedProfile.max_roll_rad_s
    max_bend_rad_s: float = 1.046


MOTOR_DEG_S_PER_UNIT = 0.229 * 6.0


def physical_joint_rates(profile, mapping):
    """Match native motion_limits.h including model limits and register truncation."""
    caps = (profile.max_linear_m_s, profile.max_roll_rad_s,
            profile.max_bend_rad_s, profile.max_bend_rad_s)
    rates = []
    for units, rpm, motor_cap, cap in zip(profile.arm_velocity, (50, 50, 28, 50),
                                          motor_speed_limits(profile, mapping), caps, strict=True):
        if type(units) is not int or units <= 0:
            raise ValueError("arm profile velocities must be positive integers")
        applied = min(units, int(rpm / 0.229), max(1, int(motor_cap / MOTOR_DEG_S_PER_UNIT)))
        rates.append(min(cap, applied * MOTOR_DEG_S_PER_UNIT * cap / motor_cap))
    return rates
