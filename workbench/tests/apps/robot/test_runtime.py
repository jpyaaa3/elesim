from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from elesim_protocol import (
    ControlU,
    Envelope,
    SimMappingConfig,
    make_envelope,
    motor_deg_to_sim_q,
)
from elesim_robot.arm.dynamixel import DXL_CURRENT_UNIT_MA, deg_to_tick_0_360
from elesim_robot.config import HardwareConfig, SafetyConfig
from elesim_robot.runtime import RobotRuntime


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class FakeArm:
    class Config:
        id_linear = 1
        id_roll = 2
        id_seg1 = 3
        id_seg2 = 4
        id_claw = 5

    def __init__(self) -> None:
        self.cfg = self.Config()
        self.ids = [1, 2, 3, 4, 5]
        self.direction = {motor_id: 1 for motor_id in self.ids}
        self.target: tuple[float, ...] | None = None
        self.claw_target: float | None = None
        self.safe_hold_count = 0
        self.torque_off_count = 0
        self.torque_on_count = 0
        self.position_mode_count = 0
        self.close_count = 0
        self.positions = {motor_id: deg_to_tick_0_360(180.0) for motor_id in self.ids}
        self.currents_raw = {motor_id: 0 for motor_id in self.ids}
        self.read_error: Exception | None = None
        self.safe_hold_error: Exception | None = None
        self.torque_off_error: Exception | None = None
        self.close_error: Exception | None = None

    def command_4dof_deg(self, *target: float) -> None:
        self.target = tuple(target)

    def command_claw_deg(self, degrees: float) -> None:
        self.claw_target = degrees

    def safe_hold_arm(self) -> None:
        self.safe_hold_count += 1
        if self.safe_hold_error is not None:
            raise self.safe_hold_error

    def torque_off_all(self) -> None:
        self.torque_off_count += 1
        if self.torque_off_error is not None:
            raise self.torque_off_error

    def torque_on_all(self) -> None:
        self.torque_on_count += 1

    def set_operating_modes(self) -> None:
        self.position_mode_count += 1

    def set_profiles(self) -> None:
        pass

    def close(self) -> None:
        self.close_count += 1
        if self.close_error is not None:
            raise self.close_error

    def get_present_positions(self) -> dict[int, int]:
        if self.read_error is not None:
            raise self.read_error
        return dict(self.positions)

    def get_present_current(self, motor_id: int) -> int:
        if self.read_error is not None:
            raise self.read_error
        return int(self.currents_raw[motor_id])


class FakeNativeArm(FakeArm):
    native_safety = True

    def __init__(self) -> None:
        super().__init__()
        self.selected_models: list[tuple[str, int]] = []
        self.native_fault = ""
        self.rebooted_motor_ids: list[int] = []
        self.reboot_error: Exception | None = None
        self.clear_fault_error: Exception | None = None

    def select_imu_model(self, model) -> None:
        self.selected_models.append((model.model_id, model.version))

    def snapshot(self):
        return SimpleNamespace(
            sampled_at=100.0, ticks=dict(self.positions),
            currents_ma={key: 0 for key in self.ids},
            claw_load_permille=0,
            torque_enabled=False, read_failures=0, fault=self.native_fault, valid=False,
            model_id="identity", model_version=1, imu_valid=False,
        )

    def reboot_faulted_motor(self) -> int:
        if self.reboot_error is not None:
            raise self.reboot_error
        self.rebooted_motor_ids.append(5)
        self.native_fault = ""
        return 5

    def clear_fault(self) -> None:
        if self.clear_fault_error is not None:
            raise self.clear_fault_error
        self.native_fault = ""


class FakeGo2:
    def __init__(self) -> None:
        self.velocities: list[tuple[float, float, float]] = []
        self.tick_times: list[float | None] = []
        self.stop_count = 0
        self.velocity_error: Exception | None = None
        self.tick_error: Exception | None = None
        self.stop_error: Exception | None = None

    def set_velocity(self, vx: float, vy: float, wz: float) -> None:
        self.velocities.append((float(vx), float(vy), float(wz)))
        if self.velocity_error is not None:
            raise self.velocity_error

    def tick_cmd(self, now: float | None = None) -> None:
        self.tick_times.append(now)
        if self.tick_error is not None:
            raise self.tick_error

    def stop(self) -> None:
        self.stop_count += 1
        if self.stop_error is not None:
            raise self.stop_error

    def latest_state(self):
        return None

    def call_sport_pose(self, _name: str) -> None:
        pass

    def set_obstacles_avoid(self, _enabled: bool) -> None:
        pass


def command(payload: dict[str, object], *, seq: int = 2, lease: str = "lease-a") -> Envelope:
    return make_envelope(
        "motion_command",
        "pilot-a",
        target_id="robot-a",
        payload=payload,
        seq=seq,
        lease_id=lease,
    )


def runtime(
    *,
    clock: FakeClock | None = None,
    safety: SafetyConfig | None = None,
    go2: FakeGo2 | None = None,
) -> tuple[RobotRuntime, FakeArm]:
    arm = FakeArm()
    value = RobotRuntime(
        mapping=SimMappingConfig(),
        hardware_config=HardwareConfig(),
        safety_config=safety or SafetyConfig(),
        go2_bridge=go2,
        clock=clock or FakeClock(),
    )
    value.hw = arm
    return value, arm


def test_arm_sample_wall_time_retains_measurement_age_for_rgbd_pairing(monkeypatch):
    from elesim_robot.runtime import ArmSnapshot
    from elesim_protocol import SimQ
    clock = FakeClock()
    value, _ = runtime(clock=clock)
    value._arm_snapshot = ArmSnapshot(clock()-0.125, {}, {}, {}, SimQ(0, 0, 0, 0))
    monkeypatch.setattr("elesim_robot.runtime.time.time", lambda: 1000.0)
    state = value.state()
    assert state["measurement_time_s"] == pytest.approx(999.875)
    assert state["measurement_monotonic_s"] == 99.875
    assert state["q_source"] == "measured"


def test_camera_uses_cached_measured_arm_without_reading_targets_or_motors():
    from elesim_robot.runtime import ArmSnapshot
    from elesim_protocol import SimQ

    value, _ = runtime()
    assert value.camera_arm_measurement() is None
    value._arm_snapshot = ArmSnapshot(12., {}, {}, {}, SimQ(.03, .21, .1, -.2))
    assert value.camera_arm_measurement() == (12., (.03, .21, .1, -.2))
    value._read_failures = 1
    assert value.camera_arm_measurement() is None
    value._read_failures = 0
    value.safety_fault = "lost motor"
    assert value.camera_arm_measurement() is None


@pytest.mark.parametrize("measured_legs", [False, True])
def test_go2_measurement_carries_leg_velocity_and_torque_without_synthesis(measured_legs):
    bridge = FakeGo2()
    sample = SimpleNamespace(pos=(1., 2., 3.), rpy=(.1, .2, .3),
        lin_vel_body=(.4, .5, .6), ang_vel_body=(.7, .8, .9), timestamp_s=100.,
        leg_q=tuple(range(12)) if measured_legs else None,
        leg_dq=(.25,) * 12 if measured_legs else None,
        leg_torque_nm=(1.5,) * 12 if measured_legs else None)
    bridge.latest_state = lambda: sample
    value, _ = runtime(go2=bridge)
    telemetry = value.state()["go2"]
    if measured_legs:
        assert telemetry["leg_q"] == list(range(12))
        assert telemetry["leg_dq"] == [.25] * 12
        assert telemetry["leg_torque_nm"] == [1.5] * 12
    else:
        assert not {"leg_q", "leg_dq", "leg_torque_nm"}.intersection(telemetry)


@pytest.mark.parametrize("closed,degrees", [(False, 340.0), (True, 230.0)])
def test_logical_gripper_state_uses_physical_open_and_closed_positions(closed, degrees):
    value, arm = runtime()
    value.grant_lease("pilot-a", "lease-a")
    assert value.apply(command({"command": "target", "claw_closed": closed}))[0]
    assert arm.claw_target == degrees


@pytest.mark.parametrize("degrees,closed", [(340.0, False), (230.0, True)])
def test_gripper_feedback_comes_from_measured_motor_position(degrees, closed):
    value, arm = runtime()
    arm.positions[5] = deg_to_tick_0_360(degrees)
    value.tick()
    assert value.state()["claw_closed"] is closed


def test_runtime_accepts_only_canonical_q_target() -> None:
    value, arm = runtime()
    value.grant_lease("pilot-a", "lease-a")

    ok, reason = value.apply(command({"command": "target", "q": [-0.1, 0.0, 0.1, -0.1]}))
    assert (ok, reason) == (True, "target")
    assert arm.target is not None

    ok, reason = value.apply(
        command(
            {"command": "target", "u": {"linear": 10, "roll": 20, "s1": 30, "s2": 40}},
            seq=3,
        )
    )
    assert (ok, reason) == (False, "legacy_u_not_supported")


@pytest.mark.parametrize(
    "q, reason",
    (
        ([-0.1, 0.0, 0.0], "bad_q"),
        ([-1.0, 0.0, 0.0, 0.0], "q_out_of_bounds"),
        ([-0.1, 10.0, 0.0, 0.0], "q_out_of_bounds"),
    ),
)
def test_runtime_rejects_malformed_or_out_of_range_q_without_hardware_write(
    q: list[float], reason: str
) -> None:
    value, arm = runtime()
    value.grant_lease("pilot-a", "lease-a")

    assert value.apply(command({"command": "target", "q": q})) == (False, reason)
    assert arm.target is None


@pytest.mark.parametrize("invalid", [math.nan, math.inf])
def test_runtime_rejects_nonfinite_q_after_envelope_validation(invalid):
    value, arm = runtime()
    value.grant_lease("pilot-a", "lease-a")
    request = command({"command": "target", "q": [-0.1, 0.0, 0.0, 0.0], "claw_closed": True})
    # The wire rejects nonfinite values earlier. Exercise Robot's own guard.
    request.payload["q"][1] = invalid
    assert value.apply(request) == (False, "bad_q")
    assert arm.target is None and arm.claw_target is None


def test_runtime_rejects_wrong_lease_without_touching_hardware() -> None:
    value, arm = runtime()
    value.grant_lease("pilot-a", "lease-a")
    ok, reason = value.apply(command({"command": "target", "q": [0, 0, 0, 0]}, lease="wrong"))
    assert (ok, reason) == (False, "lease_mismatch")
    assert arm.target is None


@pytest.mark.parametrize(("bad_field", "reason"), [
    ({"go2_sport_pose": ""}, "bad_go2_sport_pose"),
    ({"go2_obstacles_avoid_enable": "enable"}, "bad_go2_obstacles_state"),
])
def test_runtime_rejects_invalid_target_before_writing_arm_or_claw(bad_field, reason):
    value, arm = runtime(go2=FakeGo2())
    value.grant_lease("pilot-a", "lease-a")
    request = command(dict(command="target", q=[-.1, 0., .1, -.1], claw_closed=True, **bad_field))
    assert value.apply(request) == (False, reason)
    assert arm.target is None
    assert arm.claw_target is None


def test_runtime_rejects_sim_linear_velocity_without_hardware_write() -> None:
    value, arm = runtime()
    value.grant_lease("pilot-a", "lease-a")
    target = {"command": "target", "q": [-0.1, 0.0, 0.1, -0.1], "linear_velocity_m_s": 0.002}
    assert value.apply(command(target)) == (False, "linear_velocity_is_simulation_only")
    assert arm.target is None


def test_runtime_rejects_mock_hug_target_without_touching_hardware() -> None:
    value, arm = runtime()
    value.grant_lease("pilot-a", "lease-a")

    ok, reason = value.apply(
        command(
            {
                "command": "target",
                "q": [-0.1, 0.0, 0.1, -0.1],
                "mock_hug": {
                    "solution_id": "solution-a",
                    "object_revision": 1,
                    "object_sha256": "a" * 64,
                    "final_q": [-0.1, 0.0, 0.1, -0.1],
                },
            }
        )
    )

    assert (ok, reason) == (False, "mock_hug_is_simulation_only")
    assert arm.target is None


def test_only_explicit_manual_goals_use_direct_write():
    value, _ = runtime()
    native = FakeNativeArm()
    calls = []
    native.manual_q = lambda q: calls.append("manual")
    native.command_q = lambda q: calls.append("stream")
    value.hw = native
    value.grant_lease("pilot-a", "lease-a")
    payload = dict(command="target", source="manual_arm", q=[-.1, 0., 0., 0.])
    assert value.apply(command(payload)) == (False, "arm_torque_off")
    value.torque_enabled = True
    for seq, source in enumerate(("manual_arm", "slider", "curobo", "target"), 3):
        request = command(dict(payload, source=source), seq=seq)
        assert value.apply(request)[0]
        assert not value.apply(request)[0]
    assert calls == ["manual", "stream", "stream", "stream"]


@pytest.fixture
def tuning_runtime():
    value, _ = runtime()
    native = FakeNativeArm()
    sample = native.snapshot()
    sample.torque_enabled = True
    sample.torque_by_id = dict.fromkeys(range(1, 5), True)
    native.snapshot = lambda: sample
    native.set_motor_tuning = Mock()
    value.hw = native
    value.grant_lease("pilot-a", "lease-a")
    value.torque_enabled = True
    return value, native, sample


@pytest.mark.parametrize("changes, position, current", [
    ({"position": {"d": 2, "i": 0, "p": 900}}, (900, 0, 2), None),
    ({"goal_current_ma": 0}, None, 0),
    ({"goal_current_ma": 300, "position": {"p": 150, "i": 2, "d": 7}}, (150, 2, 7), 300),
])
def test_motor_tuning_preserves_torque_and_motion_authority(tuning_runtime, changes, position, current):
    value, native, _ = tuning_runtime
    payload = {"command": "set_motor_tuning", "motor_id": 3, **changes}
    assert value.apply(command(payload, lease="wrong")) == (False, "lease_mismatch")
    assert value.apply(command(payload)) == (True, "motor_tuning_applied")
    assert value.apply(command(payload)) == (False, "stale_sequence")
    native.set_motor_tuning.assert_called_once_with(3, position=position, goal_current_ma=current)
    assert native.torque_on_count == native.torque_off_count == native.safe_hold_count == 0
    assert native.target is None and native.claw_target is None and value.torque_enabled


def test_motor_tuning_requires_native_confirmed_axis_torque_and_no_fault(tuning_runtime):
    value, native, sample = tuning_runtime
    payload = {"command": "set_motor_tuning", "motor_id": 3, "goal_current_ma": 300}
    value.hw = FakeArm()
    assert value.apply(command(payload)) == (False, "native_arm_unavailable")
    value.hw = native
    value.torque_enabled = False
    assert value.apply(command(payload, seq=3)) == (False, "arm_torque_off")
    value.torque_enabled = True
    for seq, observed in enumerate((False, None), 4):
        sample.torque_by_id[3] = observed
        assert value.apply(command(payload, seq=seq)) == (False, "motor_torque_not_confirmed")
    sample.torque_by_id[3] = True
    sample.fault = "native fault before monitor tick"
    assert value.apply(command(payload, seq=6)) == (False, "safety_fault_latched")
    sample.fault = ""
    value.safety_fault = "latched"
    assert value.apply(command(payload, seq=7)) == (False, "safety_fault_latched")
    native.set_motor_tuning.assert_not_called()


def test_motor_tuning_validates_before_writing_and_respects_roll_override(tuning_runtime):
    value, native, _ = tuning_runtime
    value.hardware_config = replace(value.hardware_config, current_limit_ma=2500, roll_current_limit_ma=4400)
    payload = {"command": "set_motor_tuning", "motor_id": 1, "goal_current_ma": 4400}
    invalid = command(payload.copy())
    invalid.payload["motor_id"] = 5
    assert value.apply(invalid) == (False, "invalid_motor_tuning")
    assert value.apply(command(payload, seq=3)) == (False, "goal_current_exceeds_motor_limit")
    assert value.apply(command(dict(payload, motor_id=2), seq=4)) == (True, "motor_tuning_applied")
    native.set_motor_tuning.assert_called_once_with(2, position=None, goal_current_ma=4400)
    native.set_motor_tuning.side_effect = ValueError("device limit exceeded")
    ok, reason = value.apply(command(dict(payload, motor_id=2), seq=5))
    assert not ok and "device limit exceeded" in reason
    assert not value.safety_fault and value.torque_enabled and not native.torque_off_count


@pytest.mark.parametrize("hold", [False, True])
def test_motor_tuning_failures_preserve_communication_hold_or_trip_fault(tuning_runtime, hold):
    value, native, sample = tuning_runtime

    def failed_write(*args, **kwargs):
        if hold:
            sample.fault = "missing feedback"
            sample.communication_hold = True
        raise RuntimeError("tuning verification failed")

    native.set_motor_tuning.side_effect = failed_write
    ok, reason = value.apply(command({"command": "set_motor_tuning", "motor_id": 2, "goal_current_ma": 300}))
    assert not ok and reason == value.safety_fault
    assert ("missing feedback" if hold else "tuning verification failed") in reason
    assert native.torque_off_count == (0 if hold else 1)


def test_imu_model_requires_native_arm_and_reports_exact_selection() -> None:
    value, _arm = runtime()
    value.grant_lease("pilot-a", "lease-a")
    payload = {"command": "set_imu_model", "selection_id": "selection-a", "model": {
        "schema_version": 1, "id": "identity", "version": 1,
        "program": {"nodes": [
            {"op": "q", "index": index} for index in range(4)
        ], "outputs": [0, 1, 2, 3]},
    }}
    assert value.apply(command(payload)) == (False, "native_arm_unavailable")
    native = FakeNativeArm()
    value.hw = native
    assert value.apply(command(payload, seq=3)) == (True, "imu_model_applied")
    assert native.selected_models == [("identity", 1)]
    state = value.state()
    assert state["imu_model_selection_id"] == "selection-a"
    assert state["imu_model"] == {"id": "identity", "version": 1}
    assert state["imu_feedback_connected"] is False


def test_lease_revoke_holds_position_mode_arm_instead_of_writing_velocity_register() -> None:
    value, arm = runtime()
    value.grant_lease("pilot-a", "lease-a")
    value.torque_enabled = True

    value.revoke_lease()

    assert arm.safe_hold_count == 1
    assert value.active_lease == ""


@pytest.mark.parametrize("replacing", [False, True])
def test_a_stop_failure_cannot_leave_the_previous_motion_lease_admitted(replacing):
    go2 = FakeGo2()
    value, arm = runtime(go2=go2)
    value.grant_lease("pilot-a", "lease-a")
    value.torque_enabled = True
    go2.velocity_error = RuntimeError("bridge unavailable")

    with pytest.raises(RuntimeError, match="bridge unavailable"):
        if replacing:
            value.grant_lease("pilot-b", "lease-b")
        else:
            value.revoke_lease()

    assert value.active_lease == value.pilot_id == ""
    assert arm.safe_hold_count == 1
    assert value.apply(command({"command": "torque_on"})) == (False, "lease_mismatch")


def test_measured_motor_positions_are_reported_as_canonical_q() -> None:
    value, arm = runtime()
    motor = ControlU(125.0, 90.0, 270.0, 180.0)
    arm.positions.update(
        {
            1: deg_to_tick_0_360(motor.u_linear),
            2: deg_to_tick_0_360(motor.u_roll),
            3: deg_to_tick_0_360(motor.u_s1),
            4: deg_to_tick_0_360(motor.u_s2),
        }
    )

    value.tick()
    state = value.state()

    expected = motor_deg_to_sim_q(motor, value.mapping)
    assert state["q"] == pytest.approx(
        [expected.linear_m, expected.roll_rad, expected.theta1_rad, expected.theta2_rad],
        abs=5e-4,
    )
    assert state["q_source"] == "measured"


def test_port_search_lists_usb_devices_without_opening_the_bus(monkeypatch):
    from pathlib import Path

    value, arm = runtime()
    value.grant_lease("pilot-a", "lease-a")
    monkeypatch.setattr(Path, "glob", lambda _, pattern: [Path("/dev/ttyUSB0")] if "USB" in pattern else [])
    monkeypatch.setattr(Path, "is_char_device", lambda _: True)
    assert value.apply(command({"command": "ports"})) == (True, "ports: /dev/ttyUSB0")
    assert value.hw is arm and not value.safety_fault


def test_overcurrent_trips_without_controller_or_telemetry_request() -> None:
    safety = replace(SafetyConfig(), monitor_period_s=0.0)
    value, arm = runtime(safety=safety)
    value.torque_enabled = True
    arm.currents_raw[3] = int(math.ceil(4400.0 / DXL_CURRENT_UNIT_MA))

    value.tick()

    assert "current limit exceeded" in value.safety_fault
    assert arm.torque_off_count == 1
    assert value.torque_enabled is False


def test_fallback_current_monitor_respects_roll_override() -> None:
    value, arm = runtime(safety=replace(SafetyConfig(), monitor_period_s=0.0))
    value.hardware_config = HardwareConfig(current_limit_ma=2500, roll_current_limit_ma=4400)
    value.torque_enabled = True
    arm.currents_raw[2] = 1500
    value.tick()
    assert value.torque_enabled and not value.safety_fault
    arm.currents_raw[2] = 1700
    value.tick()
    assert "current limit exceeded" in value.safety_fault
    assert not value.torque_enabled


def test_repeated_hardware_read_failure_is_fail_safe_without_lease() -> None:
    safety = replace(SafetyConfig(), monitor_period_s=0.0, read_failure_limit=2)
    value, arm = runtime(safety=safety)
    value.torque_enabled = True
    arm.read_error = RuntimeError("serial disconnected")

    value.tick()
    assert value.safety_fault == ""
    value.tick()

    assert "hardware telemetry unavailable" in value.safety_fault
    assert arm.torque_off_count == 1


def test_safety_fault_is_latched_and_blocks_torque_on() -> None:
    value, arm = runtime(safety=replace(SafetyConfig(), monitor_period_s=0.0))
    value.grant_lease("pilot-a", "lease-a")
    value.torque_enabled = True
    arm.currents_raw[1] = -int(math.ceil(4400.0 / DXL_CURRENT_UNIT_MA))
    value.tick()

    assert value.apply(command({"command": "torque_on"})) == (False, "safety_fault_latched")
    assert arm.torque_on_count == 0


def test_motor_reboot_requires_latched_fault_and_torque_off_then_keeps_torque_off():
    value, _arm = runtime()
    arm = FakeNativeArm()
    value.hw = arm
    value.grant_lease("pilot-a", "lease-a")
    value.safety_fault = (
        "hardware telemetry unavailable: Dynamixel ID 5: "
        "[RxPacketError] Hardware error occurred."
    )
    arm.native_fault = value.safety_fault

    assert value.apply(command({"command": "reboot_faulted_motor"})) == (
        True, "motor_id_5_rebooted; torque_off_verified"
    )
    assert arm.rebooted_motor_ids == [5]
    assert value.safety_fault == ""
    assert value.torque_enabled is False


@pytest.mark.parametrize("operation, fault, torque, reason", [
    ("reboot_faulted_motor", "hardware error", True, "torque_must_be_off"),
    ("reboot_faulted_motor", "", False, "no_safety_fault_latched"),
    ("clear_fault", "hardware error", True, "torque_must_be_off"),
])
def test_unsafe_fault_recovery_is_rejected(operation, fault, torque, reason):
    value, _arm = runtime()
    arm = FakeNativeArm()
    value.hw = arm
    value.grant_lease("pilot-a", "lease-a")
    value.safety_fault = arm.native_fault = fault
    value.torque_enabled = torque
    assert value.apply(command({"command": operation})) == (False, reason)
    assert value.safety_fault == arm.native_fault == fault
    assert value.torque_enabled is torque
    assert arm.rebooted_motor_ids == []


def test_clear_safety_fault_requires_torque_off_and_leaves_torque_off():
    value, _ = runtime()
    arm = FakeNativeArm()
    value.hw = arm
    value.grant_lease("pilot-a", "lease-a")
    value.safety_fault = "motor current limit exceeded: ID 1"
    arm.native_fault = value.safety_fault

    assert value.apply(command({"command": "clear_fault"})) == (True, "fault_cleared")
    assert value.safety_fault == ""
    assert value.torque_enabled is False
    assert arm.torque_on_count == 0


def test_clear_safety_fault_reports_failed_current_health_check_and_keeps_latch():
    value, _ = runtime()
    arm = FakeNativeArm()
    arm.clear_fault_error = RuntimeError("motor current limit exceeded: ID 1")
    value.hw = arm
    value.grant_lease("pilot-a", "lease-a")
    value.safety_fault = "motor current limit exceeded: ID 1"
    arm.native_fault = value.safety_fault

    ok, reason = value.apply(command({"command": "clear_fault"}))

    assert not ok
    assert "safety fault clear failed" in reason
    assert value.safety_fault == "motor current limit exceeded: ID 1"
    assert value.torque_enabled is False
    assert arm.torque_on_count == 0


def test_go2_velocity_deadman_is_not_extended_by_unrelated_arm_commands() -> None:
    clock = FakeClock()
    go2 = FakeGo2()
    safety = replace(SafetyConfig(), command_deadman_s=0.5, monitor_period_s=10.0)
    value, _arm = runtime(clock=clock, safety=safety, go2=go2)
    value.grant_lease("pilot-a", "lease-a")
    go2.velocities.clear()
    assert value.apply(command({"command": "go2_velocity", "vx": 0.2, "vy": 0.0, "wz": 0.0}))[0]
    clock.advance(0.4)
    assert value.apply(command({"command": "target", "q": [-0.1, 0.0, 0.0, 0.0]}, seq=3))[0]
    assert go2.velocities == [(0.2, 0.0, 0.0)]
    clock.advance(0.11)

    value.tick()

    assert go2.velocities[-1] == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "velocity",
    ((100.0, 0.0, 0.0), (0.0, -100.0, 0.0), (0.0, 0.0, 100.0)),
)
def test_invalid_go2_velocity_is_rejected_atomically(velocity: tuple[float, float, float]) -> None:
    go2 = FakeGo2()
    value, _arm = runtime(go2=go2)
    value.grant_lease("pilot-a", "lease-a")
    go2.velocities.clear()

    ok, reason = value.apply(
        command(
            {"command": "go2_velocity", "vx": velocity[0], "vy": velocity[1], "wz": velocity[2]}
        )
    )

    assert (ok, reason) == (False, "go2_velocity_out_of_bounds")
    assert go2.velocities == []


def test_close_continues_arm_hold_and_hardware_close_after_go2_failure() -> None:
    go2 = FakeGo2()
    value, arm = runtime(go2=go2)
    value.torque_enabled = True
    value._go2_motion_active = True
    value._go2_command_at = value.clock()
    go2.velocity_error = RuntimeError("bridge unavailable")

    with pytest.raises(RuntimeError, match="bridge unavailable"):
        value.close()

    assert arm.safe_hold_count == 1
    assert arm.close_count == 1
    assert go2.stop_count == 1
    assert value._go2_motion_active is False
    assert value._go2_command_at is None


def test_emergency_stop_disables_arm_torque_after_go2_failure() -> None:
    go2 = FakeGo2()
    value, arm = runtime(go2=go2)
    value.torque_enabled = True
    go2.tick_error = RuntimeError("bridge disconnected")

    with pytest.raises(RuntimeError, match="bridge disconnected"):
        value.emergency_stop()

    assert arm.torque_off_count == 1
    assert value.torque_enabled is False


def test_safety_fault_records_all_shutdown_failures_without_raising() -> None:
    go2 = FakeGo2()
    value, arm = runtime(go2=go2)
    value.torque_enabled = True
    value._command_go2_velocity((0.2, 0.0, 0.0))
    go2.velocity_error = RuntimeError("bridge unavailable")
    arm.torque_off_error = RuntimeError("arm bus unavailable")

    value._trip_safety_fault("motor overcurrent")

    assert value.torque_enabled is False
    assert go2.velocities[-1] == (0.0, 0.0, 0.0)
    assert arm.torque_off_count == 1
    assert "motor overcurrent" in value.safety_fault
    assert "GO2 stop" in value.safety_fault
    assert "bridge unavailable" in value.safety_fault
    assert "arm torque disable" in value.safety_fault
    assert "arm bus unavailable" in value.safety_fault


@pytest.mark.parametrize("driving", (False, True))
def test_native_arm_fault_preserves_stationary_go2_posture(driving: bool) -> None:
    go2 = FakeGo2()
    value, _arm = runtime(go2=go2)
    arm = FakeNativeArm()
    value.hw = arm
    if driving:
        value._command_go2_velocity((0.2, 0.0, 0.0))
    go2.velocities.clear()
    arm.native_fault = "Dynamixel ID 3: Hardware error occurred."

    value.tick()
    value.tick()

    assert value.safety_fault == arm.native_fault
    assert arm.torque_off_count == 1
    assert go2.velocities == ([(0.0, 0.0, 0.0)] if driving else [])


def test_posture_retires_the_previous_go2_velocity_deadman() -> None:
    clock = FakeClock()
    go2 = FakeGo2()
    poses = []
    go2.call_sport_pose = poses.append
    value, _arm = runtime(clock=clock, go2=go2)
    value.grant_lease("pilot-a", "lease-a")
    value._command_go2_velocity((0.2, 0.0, 0.0))
    go2.velocities.clear()

    assert value.apply(command({"command": "target", "go2_sport_pose": "stand_up"})) == (
        True, "target_meta",
    )
    clock.advance(value.safety.command_deadman_s + 1.0)
    value.tick()

    assert poses == ["stand_up"]
    assert go2.velocities == []


def test_arm_torque_switch_preserves_drive_and_original_deadman():
    clock = FakeClock()
    go2 = FakeGo2()
    safety = replace(SafetyConfig(), command_deadman_s=0.5, monitor_period_s=10.)
    value, arm = runtime(clock=clock, safety=safety, go2=go2)
    value.grant_lease("pilot-a", "lease-a")
    go2.velocities.clear()
    assert value.apply(command({"command": "target", "go2_vel": [.2, 0., 0.]}))[0]
    clock.advance(.4)
    for seq, action in enumerate(("torque_on", "torque_off"), 3):
        assert value.apply(command({"command": action}, seq=seq)) == (True, action)
    assert arm.torque_on_count == arm.torque_off_count == 1
    assert not value.torque_enabled
    assert go2.velocities == [(.2, 0., 0.)]
    clock.advance(.11)
    value.tick()
    assert go2.velocities[-1] == (0., 0., 0.)


def test_no_claw_rejects_standalone_commands_and_keeps_arm_targets():
    value, arm = runtime()
    value.hardware_config = HardwareConfig(claw_enabled=False)
    value.grant_lease("pilot-a", "lease-a")
    for seq, payload in enumerate([dict(command="claw", degrees=230), dict(command="target", claw_closed=True)], 1):
        assert value.apply(command(payload, seq=seq)) == (False, "claw_not_installed")
    assert value.apply(command(dict(command="target", q=[-.1, 0., .1, -.1], claw_closed=False), seq=3))[0]
    assert arm.target is not None and arm.claw_target is None
    with pytest.raises(ValueError, match="claw_enabled"):
        HardwareConfig(claw_enabled="false")


def test_bad_go2_pose_is_diagnostic_only_until_recovery():
    from elesim_protocol.payloads import ProtocolError, TelemetryPayload
    from elesim_robot.go2.config import Go2HardwareConfig
    from elesim_robot.go2.unitree_ros2_bridge import UnitreeRos2Bridge
    from elesim_robot.go2.unitree_ipc_protocol import sample_from_payload, sample_to_payload

    bridge = UnitreeRos2Bridge(Go2HardwareConfig())
    client = FakeGo2()
    client.latest_state = lambda: sample_from_payload(sample_to_payload(bridge.latest_state()))
    value, _ = runtime(go2=client)
    good = SimpleNamespace(position=[1., 2., 3.], imu_state=SimpleNamespace(
        rpy=[0.] * 3, gyroscope=[0.] * 3), velocity=[0.] * 3)
    for source in ("configured_default", "last_valid"):
        bridge._on_sportmodestate(SimpleNamespace(position=[math.nan] * 3))
        state = value.state()
        assert state["go2_pose_source"] == source
        assert "go2" not in state and state["go2_pose_reason"]
        TelemetryPayload.from_payload(state)
        with pytest.raises(ProtocolError):
            TelemetryPayload.from_payload(dict(state, go2_base_pos=[0.] * 3))
        if source == "last_valid":
            assert state["go2_fallback"]["position"] == good.position
        bridge._on_sportmodestate(good)
        assert value.state()["go2_pose_source"] == "measured"
        assert value.state()["go2"]["position"] == good.position
    bridge._pose_received_at -= 1.
    assert value.state()["go2_pose_source"] == "last_valid"
    assert "go2" not in value.state()


def test_state_reports_configured_current_limits():
    from dataclasses import replace
    value, _ = runtime()
    assert value.state()["motor_current_limits_ma"] == dict.fromkeys("1234", 4400)
    value.hardware_config = replace(value.hardware_config, current_limit_ma=2500, roll_current_limit_ma=4400)
    assert value.state()["motor_current_limits_ma"] == {"1":2500,"2":4400,"3":2500,"4":2500}


def test_native_communication_hold_keeps_estop_and_hard_fault_priority():
    value, _ = runtime()
    arm = FakeNativeArm()
    value.hw = arm
    state = arm.snapshot()
    state.torque_enabled = True
    state.communication_hold = True
    state.fault = "missing feedback"
    state.torque_by_id = {1: None, 2: False, 3: True, 4: False}
    arm.snapshot = lambda: state
    value.grant_lease("pilot-a", "lease-a")
    value._monitor_hardware(value.clock())
    assert value.safety_fault == state.fault and value.torque_enabled
    assert value.state()["safety_fault"] == "missing feedback; torque [1=UNKNOWN, 2=OFF, 3=ON, 4=OFF]"
    assert arm.torque_off_count == 0
    assert value.apply(command({"command": "torque_on"})) == (False, "safety_fault_latched")
    value.emergency_stop()
    assert arm.torque_off_count == 1
    state.communication_hold = False
    state.fault = "overcurrent"
    value._monitor_hardware(value.clock())
    assert value.safety_fault == "overcurrent"
    assert arm.torque_off_count == 2


def test_live_profile_requires_all_axes_and_reports_verified_profile(tuning_runtime):
    value, native, sample = tuning_runtime
    native.set_arm_profile = Mock()
    payload = {"command": "set_arm_profile", "profile": "compliant"}
    sample.torque_by_id[4] = False
    assert value.apply(command(payload, seq=1)) == (False, "motor_torque_not_confirmed")
    native.set_arm_profile.assert_not_called()
    sample.torque_by_id[4] = True
    assert value.apply(command(payload, seq=2))[0]
    native.set_arm_profile.assert_called_once_with("compliant")
    assert value.state()["arm_profile"] == "compliant"
    assert not value.apply(command(payload, seq=2))[0]
    assert value.apply(command(dict(payload, profile="normal"), seq=3))[0]
    assert value.state()["arm_profile"] == "normal"
    assert value.apply(command({"command": "set_motor_tuning", "motor_id": 3,
                                "goal_current_ma": 500}, seq=4))[0]
    assert value.state()["arm_profile"] == "custom"
