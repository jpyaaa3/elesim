"""Closed operator surface for the exhibition profile (protocol 6)."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Mapping

from .arm_speed import PhysicalArmProfile
from .messages import ProtocolError, SimMappingConfig


DEMO_CONTROL = "demo_control"
STOP_ACTIONS = frozenset({"stop", "estop", "torque_off", "sport_stop"})
ACTIONS = STOP_ACTIONS | {"slider", "home", "open", "close", "torque_on", "prepare", "execute",
                          "reset_sim", "sport_move", "sport_pose"}
SPORT_CAPABILITY = "motion.demo-sport.v1"
SPORT_LIMITS = (.8, .35, .8)
SPORT_POSES = ("stand_up", "stand_down", "sit_down")
AXES = ("linear", "roll", "s1", "s2")
ARM_CURRENT_LIMIT_MA = 4400
TICKET_TTL_S = .5
MEASURED_ARM = "arm.demo-measured.v1"
MAX_MEASUREMENT_AGE_S = .35
SIM_SYSTEM = "elesim_demo_sim"
ROBOT_SYSTEMS = frozenset({"demo_robot", "elesim_demo"})


def motion_target(system_id: str) -> str:
    """The instance manager writes a Sim target even on Robot deployments."""
    return "robot-go2" if system_id in ROBOT_SYSTEMS else "sim-default"


SIM_CAPABILITY = "simulation.demo_d100.v2"
# Pinned forward samples in little-endian binary32 wire order. Both ends
# verify the same outbound leg before deriving the shorter return.
D100_FORWARD = "3fc440612e8cde8eb0c2485f08b7fe91ef9f7cce1b7389dc290ead773e39fde3"
D100_RETURN = "dd31b331db3e6c04e7663cef74d21012bc2f171ec84fd22e1984b210dd95e6f6"
D100_OUTBOUND = 2001
D100_STILL_FROM = 1469
D100_XY = (.43752877067342133, .11664705352129567)


def coherent_mount(raw):
    """Compare the two source-local acquisition times without comparing host clocks."""
    body = raw.get("go2")
    if not isinstance(body, Mapping):
        return False
    arm, base = raw.get("measurement_time_s"), body.get("timestamp")
    return (all(type(s) in (float, int) and math.isfinite(s) for s in (arm, base))
            and abs(arm - base) <= MAX_MEASUREMENT_AGE_S)


def sport_velocity(values):
    if (not isinstance(values, (list, tuple)) or len(values) != 3
            or any(type(v) not in (float, int) or not -limit <= v <= limit
                   for v, limit in zip(values, SPORT_LIMITS))):
        raise ProtocolError("invalid demo sport velocity")
    return tuple(float(v) for v in values)


def demo_motion_body(payload):
    """Validate the measured-motion extension before using the canonical body."""
    stamp = payload.get("demo_sample_s")
    if type(stamp) not in (float, int) or not math.isfinite(stamp) or stamp < 0:
        raise ProtocolError("invalid demo_sample_s")
    body = dict(payload)
    del body["demo_sample_s"]
    if body.get("command") == "target":
        if body.get("source") == "demo_sport":
            if body.keys() == {"command", "source", "go2_vel"}:
                sport_velocity(body["go2_vel"])
                return body
            if (body.keys() == {"command", "source", "go2_sport_pose"}
                    and body["go2_sport_pose"] in SPORT_POSES):
                return body
        if body.get("source") == "curobo" and body.keys() == {"command", "source", "q", "arm_stream"}:
            from .payloads import validate_arm_stream
            validate_arm_stream(body)
            return body
        if (body.get("source") in ("manual_arm", "curobo")
                and body.keys() == {"command", "source", "q"}):
            return body
        if (body.get("source") == "target" and type(body.get("claw_closed")) is bool
                and body.keys() == {"command", "source", "claw_closed"}):
            return body
    if (body.keys() == {"command", "resume"} and body["command"] == "torque_on"
            and body["resume"] is False):
        return body
    raise ProtocolError("expected one demo arm, gripper, sport or torque-on action")


def require_arm_profile(hardware, mapping):
    directions = (1, 1, 1, -1)
    if (mapping != SimMappingConfig(command_direction=directions)
            or tuple(hardware.motor_direction) != directions
            or any(getattr(hardware, key) != value
                   for key, value in asdict(PhysicalArmProfile()).items())
            or not 0 < hardware.current_limit_ma <= ARM_CURRENT_LIMIT_MA):
        raise ValueError("Demo requires the calibrated D100 arm mapping and motor profile")


def check_id(value: object, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise ProtocolError(f"invalid demo {field}")
    return value


@dataclass(frozen=True)
class DemoCommand:
    action: str
    ticket: str = ""
    axis: str = ""
    value: float = 0.
    plan_id: str = ""
    velocity: tuple[float, ...] = ()
    pose: str = ""

    @classmethod
    def from_kwargs(cls, fields: Mapping) -> DemoCommand:
        action = fields.get("action")
        if not isinstance(action, str) or action not in ACTIONS:
            raise ProtocolError("unknown demo action")
        required = {"action"}
        if action not in STOP_ACTIONS:
            required.add("ticket")
        if action == "slider":
            required.update(("axis", "value"))
        if action == "execute":
            required.add("plan_id")
        if action == "sport_move":
            required.add("velocity")
        if action == "sport_pose":
            required.add("pose")
        if set(fields) != required:
            raise ProtocolError("unexpected or missing demo fields")
        if action in STOP_ACTIONS:
            return cls(action)
        ticket = check_id(fields["ticket"], "ticket")
        if action == "sport_move":
            velocity = sport_velocity(fields["velocity"])
            if not any(velocity):
                raise ProtocolError("use sport_stop for zero velocity")
            return cls(action, ticket, velocity=velocity)
        if action == "sport_pose":
            if fields["pose"] not in SPORT_POSES:
                raise ProtocolError("unknown demo Sport Mode posture")
            return cls(action, ticket, pose=fields["pose"])
        if action == "slider":
            value = fields["value"]
            if (fields["axis"] not in AXES or type(value) not in (float, int)
                    or not -360 <= value <= 360 or not math.isfinite(value)):
                raise ProtocolError("invalid demo slider axis or motor angle")
            return cls(action, ticket, fields["axis"], float(value))
        if action == "execute":
            return cls(action, ticket, plan_id=check_id(fields["plan_id"], "plan_id"))
        return cls(action, ticket)
