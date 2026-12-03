"""Apply Robot's software slew ceiling and Dynamixel position profile."""
import math

from elesim_protocol.arm_speed import motor_speed_limits

# A Profile Velocity register unit is 0.229 rev/min, or 1.374 motor degrees/s.
MOTOR_DEG_S_PER_UNIT = 0.229 * 6.0


def command_rates(params, mapping) -> tuple[float, ...]:
    software_caps = (params.max_linear_m_s, params.max_roll_rad_s,
                     params.max_bend_rad_s, params.max_bend_rad_s)
    profile_units = (params.profile_vel_linear, params.profile_vel_roll,
                     params.profile_vel_seg1, params.profile_vel_seg2)
    sim_caps = (math.inf, params.roll_rate, params.bend_rate, params.bend_rate)
    rates = []
    for joint_cap, motor_cap, units, sim_cap in zip(
        software_caps, motor_speed_limits(params, mapping), profile_units, sim_caps
    ):
        if type(units) is not int or units <= 0 or not sim_cap > 0:
            raise ValueError("arm profile velocities and command rate caps must be positive")
        # Same register rounding and lower bound as ArmController::torque_on.
        max_units = max(1, math.floor(motor_cap / MOTOR_DEG_S_PER_UNIT))
        motor_deg_s = min(units, max_units) * MOTOR_DEG_S_PER_UNIT
        rates.append(min(joint_cap, sim_cap, motor_deg_s * joint_cap / motor_cap))
    return tuple(rates)
