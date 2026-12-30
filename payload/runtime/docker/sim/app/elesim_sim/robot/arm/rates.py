"""Use the same capped register rates as Robot and Pilot."""
import math

from elesim_protocol.arm_speed import physical_joint_rates


def command_rates(params, mapping) -> tuple[float, ...]:
    limits = (math.inf, params.roll_rate, params.bend_rate, params.bend_rate)
    if not all(x>0 for x in limits):
        raise ValueError("arm rate caps must be positive")
    if any(type(a) is not int or not 1<=a<=32737 for a in params.arm_acceleration):
        raise ValueError("invalid XM540 Profile Acceleration")
    return tuple(min(rate,cap) for rate,cap in zip(physical_joint_rates(params,mapping),limits,strict=True))
