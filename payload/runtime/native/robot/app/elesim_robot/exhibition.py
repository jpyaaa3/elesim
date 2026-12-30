"""Narrow the native Robot surface without bypassing its lease or safety loop."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
import time

from elesim_protocol.exhibition import (
    ARM_CURRENT_LIMIT_MA, ROBOT_SYSTEMS, MAX_MEASUREMENT_AGE_S, coherent_mount, demo_motion_body, require_arm_profile,
)
from elesim_protocol.messages import ProtocolError


def managed_robot(config):
    """Both native services must reject non-hardware graphs before opening devices."""
    if config.dds.system_id not in ROBOT_SYSTEMS:
        raise ValueError("Robot requires demo_robot or elesim_demo")
    profile = demo_profile(config)
    return replace(profile, go2=replace(profile.go2, stand_on_start="none", gait_on_start="none",
                                        shutdown_mode="stop", stop_on_zero_vel=True))


def demo_profile(config):
    """Enforce the mounted configuration and preserve stricter site thresholds."""
    require_arm_profile(config.arm, config.mapping)
    if config.dds.system_id in ("elesim_demo_trial", "elesim_demo_sim") or config.dds.domain_id in (43, 44):
        raise ValueError("Robot is not allowed in the rehearsal graph")
    if (config.endpoint_id != "robot-go2" or not config.arm.claw_enabled
            or not config.go2.is_active(use_go2=config.use_go2)
            or not config.camera.enabled or config.camera.backend != "zed"
            or config.safety.command_deadman_s > .5 or config.safety.read_failure_limit > 3
            or config.safety.monitor_period_s > .05):
        raise ValueError("Demo requires the mounted Robot, ZED, gripper and local protections")
    if (not config.dds.network_interface
            or config.dds.network_interface == config.go2.network_interface
            or config.dds.domain_id == config.go2.ros_domain_id):
        raise ValueError("Demo DDS and private Unitree must use separate interfaces and domains")
    current = config.arm.current_limit_ma
    roll = config.arm.roll_current_limit_ma
    if roll is not None and roll > ARM_CURRENT_LIMIT_MA:
        raise ValueError("Roll current limit exceeds the demo profile")
    arm = replace(config.arm, current_limit_ma=current,
                  roll_current_limit_ma=current if roll is None else roll)
    return replace(config, arm=arm)


class DemoAdmission:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.published = deque(maxlen=64)
        self._latest = -1.
        self.blocked = ""

    def observe(self, lease, state):
        stamp = state.get("measurement_monotonic_s")
        if (lease and type(stamp) in (float, int) and math.isfinite(stamp)
                and stamp > self._latest and 0 <= self.clock() - stamp <= MAX_MEASUREMENT_AGE_S
                and coherent_mount(state)
                and state.get("q_source") == "measured" and state.get("go2_pose_source") == "measured"
                and state.get("lease_active") is True and state.get("hardware_read_failures") == 0
                and not state.get("safety_fault") and not state.get("read_error")):
            self._latest = stamp
            self.published.append((lease, stamp))

    def apply(self, runtime, message):
        raw = message.payload or {}
        command = raw.get("command")
        if command == "estop":
            return runtime.apply(message)
        if (message.source_id != "pilot-main" or runtime.pilot_id != message.source_id
                or not runtime.active_lease or message.lease_id != runtime.active_lease):
            return False, "demo_pilot_or_lease_mismatch"
        if command == "torque_off":
            return runtime.apply(message)
        if runtime.active_lease == self.blocked:
            return False, "Demo stopped. Release and obtain a fresh lease"
        try:
            canonical = demo_motion_body(raw)
        except ProtocolError as exc:
            return False, str(exc)
        stamp = raw["demo_sample_s"]
        age = self.clock() - stamp
        if ((runtime.active_lease, stamp) not in self.published
                or not 0 <= age <= MAX_MEASUREMENT_AGE_S):
            self.blocked = runtime.active_lease
            runtime.stop_motion()
            return False, f"Unconfirmed or stale Demo sample ({age*1000:.1f} ms). Stop and reconnect"
        if canonical.get("source") == "demo_sport":
            if runtime.go2 is None:
                return False, "go2_bridge_unavailable"
        elif command == "target" and not runtime.torque_enabled:
            return False, "arm_torque_off"
        return runtime.apply(replace(message, payload=canonical))
