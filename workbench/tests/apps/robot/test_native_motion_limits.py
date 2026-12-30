import ctypes
import math
import shutil
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from elesim_protocol import SimMappingConfig, linear_effective_q_bounds
from elesim_robot.arm.dynamixel import NativeArm, _native_config
from elesim_robot.config import HardwareConfig, SafetyConfig, load_config

ROOT = Path(__file__).resolve().parents[4]
NATIVE = ROOT / "payload/runtime/native/robot/native_arm"


@pytest.fixture(scope="module")
def controller_library(tmp_path_factory):
    root = tmp_path_factory.mktemp("native-sdk-double")
    include = root / "dynamixel_sdk"
    include.mkdir()
    shutil.copyfile(Path(__file__).with_name("native_sdk_stub.h"), include / "dynamixel_sdk.h")
    wrapper = root / "probe.cpp"
    wrapper.write_text('''
#include "dynamixel_sdk/dynamixel_sdk.h"
#include "motion_limits.h"
#include "current_trace.h"
extern "C" const char* probe_current_window() {
  elesim_arm::CurrentTrace<2> window;
  window.observe(1., {{0,-2152,0,0}, 1777, true});
  window.observe(1.05, {{0,538,0,0}, 1800, true});
  window.observe(1.10, {{0,0,0,0}, 1810, false});
  static const auto line = window.format_window({2500,2500,2500,2500});
  return line.c_str();
}
extern "C" unsigned fake_read(int id, int address) { return dynamixel::registers[id][address]; }
extern "C" void probe_profiles(int32_t* profiles, double* rates) {
  elesim_arm::constrain_arm_profiles(profiles, rates);
}
extern "C" int fake_bad_enable() { return dynamixel::enabled_before_hold; }
extern "C" void fake_set_load_raw(int id, unsigned value) {
  dynamixel::registers[id][126] = value;
}
extern "C" void fake_set_position(int id, unsigned value) {
  dynamixel::registers[id][132] = value;
}
extern "C" void fake_set_torque(int id, unsigned value) {
  dynamixel::registers[id][64] = value;
}
extern "C" void fake_set_hardware_error(int id, int value) {
  dynamixel::hardware_errors[id] = value ? 1 : 0;
}
extern "C" unsigned fake_goal_at_reboot(int id) { return dynamixel::goal_at_reboot[id]; }
extern "C" int fake_reboot_count(int id) { return dynamixel::reboot_count[id]; }
extern "C" int fake_arm_writes() { return dynamixel::arm_writes.load(); }
extern "C" void fake_time_profile() { dynamixel::registers[3][10] = 4; }
extern "C" void fake_miss(int id) { dynamixel::missing_id = id; }
extern "C" void fake_fail_tx() { dynamixel::fail_tx = true; }
extern "C" void fake_reset() {
  dynamixel::fail_tx = false;
  dynamixel::missing_id = 0;
  dynamixel::arm_writes = 0;
  dynamixel::enabled_before_hold = 0;
  for (int id=1; id<=5; ++id) {
    dynamixel::hardware_errors[id] = 0;
    dynamixel::reboot_count[id] = 0;
    dynamixel::goal_at_reboot[id] = 0;
    for (int address=0; address<256; ++address) dynamixel::registers[id][address] = 0;
    dynamixel::registers[id][120] = 32001;
    dynamixel::registers[id][144] = 121;
    dynamixel::registers[id][146] = 38;
    dynamixel::registers[id][132] = id == 5 ? 3000 : 2048;
  }
}
extern "C" double probe_stalled_step(double elapsed) {
  double rates[4] = {10,10,10,10};
  return elesim_arm::limit_motor_step({0,0,0,0},{100,100,100,100},rates,elapsed)[0];
}
''')
    library = root / "libelesim_arm.so"
    subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-pthread", "-O1",
                    "-I", str(root), "-I", str(NATIVE), str(NATIVE / "control.cpp"),
                    str(NATIVE / "correction_model.cpp"), str(wrapper), "-o", str(library)],
                   check=True, capture_output=True)
    return library


def make_arm(path, *, safety=None, hardware=None):
    arm = NativeArm("test-only-no-hardware", hardware=hardware or HardwareConfig(), mapping=SimMappingConfig(),
                    safety=safety or SafetyConfig(), library_path=path)
    lib = arm._library
    lib.fake_reset()
    lib.fake_read.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.fake_read.restype = ctypes.c_uint
    arm.open()
    return arm, lib


def test_robot_profile_caps_match_local_slew(controller_library):
    robot = load_config(ROOT / "payload/config/robot/default.yaml")
    config = _native_config(robot.arm, robot.mapping, robot.safety)
    lib = ctypes.CDLL(str(controller_library))
    lib.probe_profiles.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)]
    lib.probe_profiles.restype = None
    assert config.max_motor_velocity_deg_s[0] == pytest.approx(200 * 2)
    lib.probe_profiles(config.profile_velocity, config.max_motor_velocity_deg_s)
    assert list(config.profile_velocity) == [218, 218, 122, 218, 20]
    assert list(config.max_motor_velocity_deg_s) == pytest.approx([299.532, 299.532, 167.628, 299.532])

    config.profile_velocity[:] = [240, 240, 240, 240, 20]
    config.max_motor_velocity_deg_s[:] = [0.5, 100, 400, 400]
    lib.probe_profiles(config.profile_velocity, config.max_motor_velocity_deg_s)
    assert list(config.profile_velocity) == [1, 72, 122, 218, 20]
    assert list(config.max_motor_velocity_deg_s) == pytest.approx([0.5, 98.928, 167.628, 299.532])


def test_two_degrees_per_mm_keeps_field_travel_limit_and_profile(controller_library):
    robot = load_config(ROOT / "payload/config/robot/default.yaml")
    hardware = replace(robot.arm, linear_u_max_deg=259., linear_u_limit_deg=199.)
    mapping = replace(robot.mapping, linear_u_max=259., linear_u_limit=199.,
                      linear_q_min_m=-.1295)
    config = _native_config(hardware, mapping, robot.safety)
    lib = ctypes.CDLL(str(controller_library))
    lib.probe_profiles.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)]
    lib.probe_profiles.restype = None
    lib.probe_profiles(config.profile_velocity, config.max_motor_velocity_deg_s)
    assert linear_effective_q_bounds(mapping) == pytest.approx((-.0995, 0.))
    assert config.linear_motor_limit_deg == 199.
    assert list(config.profile_velocity)[:4] == [218, 218, 122, 218]
    assert list(config.profile_acceleration)[:4] == [10, 10, 6, 6]


def test_torque_on_preloads_measured_hold_before_enabling_any_motor(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        assert lib.fake_bad_enable() == 0
        assert [lib.fake_read(i, 112) for i in range(1, 6)] == [218, 218, 122, 218, 20]
        for motor in range(1, 6):
            assert lib.fake_read(motor, 64) == 1, f"motor {motor} torque not enabled"
            assert lib.fake_read(motor, 116) == lib.fake_read(motor, 132)
    finally:
        arm.close()


@pytest.mark.parametrize("fault_id,raw", [(2, 1700), (1, 1000), (3, 1000), (4, 1000)])
def test_roll_current_override_preserves_per_motor_torque_cut(controller_library, fault_id, raw):
    arm, lib = make_arm(controller_library, hardware=HardwareConfig(roll_current_limit_ma=4400))
    lib.fake_set_load_raw.argtypes = [ctypes.c_int, ctypes.c_uint]
    try:
        arm.torque_on_all()
        lib.fake_set_load_raw(2, (-1500) & 0xFFFF)
        deadline = time.monotonic() + 1.
        while arm.snapshot().currents_ma.get(2) != -4035 and time.monotonic() < deadline:
            time.sleep(.01)
        snapshot = arm.snapshot()
        assert snapshot.currents_ma[2] == -4035
        assert snapshot.torque_enabled and not snapshot.fault
        lib.fake_set_load_raw(fault_id, raw)
        deadline = time.monotonic() + 1.
        while not arm.snapshot().fault and time.monotonic() < deadline:
            time.sleep(.01)
        snapshot = arm.snapshot()
        assert f"motor current limit exceeded: ID {fault_id} " in snapshot.fault
        assert not snapshot.torque_enabled
        assert all(lib.fake_read(motor_id, 64) == 0 for motor_id in range(1, 6))
    finally:
        arm.close()


def wait_for_roll(arm, ma):
    deadline = time.monotonic() + 2.
    while time.monotonic() < deadline:
        snapshot = arm.snapshot()
        if snapshot.currents_ma.get(2) == ma:
            return snapshot
        time.sleep(.005)
    pytest.fail(f"no sample for Roll current {ma} mA")


def test_periodic_current_log_includes_idle_and_motion_before_off(controller_library, capfd):
    arm, lib = make_arm(controller_library, safety=replace(SafetyConfig(), monitor_period_s=.01))
    try:
        lib.fake_set_load_raw(5, 990)
        lib.fake_set_load_raw(2, 100)
        assert not wait_for_roll(arm, 269).torque_enabled
        arm.torque_on_all()
        lib.fake_set_load_raw(2, (-800) & 0xffff)
        assert wait_for_roll(arm, -2152).torque_enabled
        lib.fake_set_load_raw(2, 200)
        wait_for_roll(arm, 538)
        arm.start_current_log()
        deadline = time.monotonic() + 3.
        while time.monotonic() < deadline:
            report = capfd.readouterr().err
            if "[robot-arm] current samples=" in report:
                break
            time.sleep(.01)
        else:
            pytest.fail("no live current report")
        assert arm.snapshot().torque_enabled and "current trace" not in report
        assert "max_abs_ma=1:0,2:2152,3:0,4:0 " in report
        assert "limit_ma=1:2500,2:2500,3:2500,4:2500 start_mono_ms=" in report
        assert "omitted=0 recent(ms,ma1,ma2,ma3,ma4,roll_tick,torque)=" in report
        assert ",0,269,0,0,2048,0" in report and ",0,-2152,0,0,2048,1" in report
        assert ",0,538,0,0,2048,1" in report
        lib.fake_set_position(2, 1777)
        lib.fake_set_load_raw(2, 1063)
        assert "ID 2 measured 2859 mA (limit 2500 mA)" in await_fault(arm, lib)
    finally:
        arm.close()
    tail = capfd.readouterr().err
    assert tail.count("current samples=") == tail.count("current trace samples=") == 1
    # The torque-cycle trace can still contain the earlier peak when fewer
    # than 32 scans completed. Only the drained periodic window must be new.
    periodic = next(line for line in tail.splitlines() if "[robot-arm] current samples=" in line)
    assert ",0,2859,-,-,1777,1" in periodic and "-2152" not in periodic


def test_log_drains_once_after_fault_and_reports_roll_override(controller_library):
    arm, lib = make_arm(controller_library, hardware=HardwareConfig(roll_current_limit_ma=4400))
    try:
        lib.fake_set_load_raw(2, 1063)
        wait_for_roll(arm, 2859)
        lib.fake_set_load_raw(3, 1063)
        assert "ID 3 measured 2859 mA (limit 2500 mA)" in await_fault(arm, lib)
        output = ctypes.create_string_buffer(32768)
        arm._call("elesim_arm_take_current_log", output, len(output))
        assert b"max_abs_ma=1:0,2:2859,3:2859,4:0 " in output.value
        assert b"limit_ma=1:2500,2:4400,3:2500,4:2500 " in output.value
        arm._call("elesim_arm_take_current_log", output, len(output))
        assert not output.value
    finally:
        arm.close()


def test_late_current_log_keeps_peak_even_if_raw_sample_was_overwritten(controller_library):
    lib = ctypes.CDLL(str(controller_library))
    lib.probe_current_window.restype = ctypes.c_char_p
    line = lib.probe_current_window()
    assert b"samples=3 max_abs_ma=1:0,2:2152,3:0,4:0 roll_peak_ms=0 " in line
    assert b"start_mono_ms=1000 omitted=1 " in line
    assert line.endswith(b"=50,0,538,0,0,1800,1|100,0,0,0,0,1810,0")


def test_stalled_periodic_writer_does_not_hold_arm_or_prevent_close(controller_library, monkeypatch):
    from types import SimpleNamespace
    from elesim_robot.arm import dynamixel

    writing, release = threading.Event(), threading.Event()

    def slow_write(fd, line):
        writing.set()
        release.wait(5)
        return len(line)

    monkeypatch.setattr(dynamixel, "os", SimpleNamespace(write=slow_write))
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        arm.start_current_log()
        assert writing.wait(3)
        lib.fake_set_load_raw(1, 1063)
        assert "ID 1 measured 2859 mA (limit 2500 mA)" in await_fault(arm, lib)
        arm.close()
        assert arm._log_thread.is_alive() and arm._handle is None
    finally:
        release.set()
        arm.close()
        arm._log_thread.join(1)
    assert not arm._log_thread.is_alive()


def test_current_trace_keeps_cutoff_sample_and_resets_across_torque_cycles(controller_library, capfd):
    arm, lib = make_arm(controller_library, safety=replace(SafetyConfig(), monitor_period_s=.01))
    try:
        lib.fake_set_load_raw(5, 990)
        arm.torque_on_all()
        lib.fake_set_load_raw(2, (-800) & 0xffff)
        assert wait_for_roll(arm, -2152).torque_enabled
        lib.fake_set_load_raw(2, 100)
        wait_for_roll(arm, 269)
        assert "current trace" not in capfd.readouterr().err
        arm.torque_off_all()
        arm.torque_off_all()
        report = capfd.readouterr().err
        assert report.count("current trace samples=") == 1
        assert "max_abs_ma=1:0,2:2152,3:0,4:0 " in report
        assert ",0,-2152,0,0,2048" in report and ",0,269,0,0,2048" in report

        arm.torque_on_all()
        lib.fake_set_position(2, 1777)
        lib.fake_set_load_raw(2, 1063)
        assert await_fault(arm, lib) == "motor current limit exceeded: ID 2 measured 2859 mA (limit 2500 mA)"
        snapshot = arm.snapshot()
        assert not snapshot.torque_enabled
        assert all(lib.fake_read(motor, 64) == 0 for motor in range(1, 6))
        report = capfd.readouterr().err
        assert report.count("current trace samples=") == 1
        assert "max_abs_ma=1:0,2:2859,3:-,4:- " in report
        assert "-2152" not in report and ",0,2859,-,-,1777" in report
    finally:
        arm.close()


def home_q():
    from elesim_protocol import ControlU, control_u_to_sim_q
    q = control_u_to_sim_q(ControlU(240., 180., 10., 10.), SimMappingConfig(command_direction=(1, 1, 1, -1)))
    return q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad


def await_fault(arm, lib):
    deadline = time.monotonic() + 2.
    while time.monotonic() < deadline:
        snapshot = arm.snapshot()
        if snapshot.fault:
            assert not snapshot.torque_enabled
            assert all(lib.fake_read(motor, 64) == 0 for motor in range(1, 6))
            return snapshot.fault
        time.sleep(.005)
    pytest.fail("expected a latched motor fault")


def test_demo_limits_survive_hold_sliders_home_and_time(controller_library, capfd):
    from elesim_robot.exhibition import demo_profile
    from elesim_robot.runtime import RobotRuntime

    normal = load_config(ROOT / "payload/config/robot/default.yaml")
    config = demo_profile(normal)
    assert normal.arm.roll_current_limit_ma is None and normal.arm.current_limit_ma == 4400
    assert config.arm.current_limit_ma == config.arm.roll_current_limit_ma == 4400
    assert demo_profile(config) == config
    robot = RobotRuntime(mapping=config.mapping, hardware_config=config.arm, safety_config=config.safety)
    arm, lib = make_arm(controller_library, hardware=config.arm, safety=config.safety)
    robot.hw = arm
    expected = {str(i): 4400 for i in range(1, 5)}

    def sample(raw, ma):
        lib.fake_set_load_raw(2, raw & 0xffff)
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline:
            robot.tick()
            state = robot.state()
            assert state["motor_current_limits_ma"] == expected
            assert not state["safety_fault"] and state["torque_enabled"]
            if state.get("motor_currents_ma", {}).get("2") == ma:
                return
            time.sleep(.005)
        pytest.fail(f"missing {ma} mA")

    try:
        robot.grant_lease("pilot-main", "first")
        arm.torque_on_all()
        robot.tick()
        robot.grant_lease("pilot-main", "second")
        for angle in (-.1, -.25, -.4):
            arm.manual_q((-.12, angle, *home_q()[2:]))
        arm.manual_q(home_q())
        sample(988, 2658)
        time.sleep(1.1)
        sample(1063, 2859)
        sample(-1500, -4035)
        arm.safe_hold_arm()
        arm.manual_q(home_q())
        sample(988, 2658)
        lib.fake_set_load_raw(2, 1636)
        assert "ID 2 measured 4401 mA (limit 4400 mA)" in await_fault(arm, lib)
        assert "2:4401" in capfd.readouterr().err
    finally:
        arm.close()

    # A stricter site setting must survive the exhibition profile.
    lower = demo_profile(replace(normal, arm=replace(normal.arm, current_limit_ma=2500)))
    arm, lib = make_arm(controller_library, hardware=lower.arm)
    try:
        arm.torque_on_all()
        lib.fake_set_load_raw(2, 988)
        assert "ID 2 measured 2658 mA (limit 2500 mA)" in await_fault(arm, lib)
    finally:
        arm.close()


@pytest.mark.parametrize("axis", [1, 2, 3, 4])
@pytest.mark.parametrize("sign", [-1, 1])
def test_demo_each_axis_uses_full_limit_and_logs_trip(controller_library, capfd, axis, sign):
    from elesim_robot.exhibition import demo_profile

    config = demo_profile(load_config(ROOT / "payload/config/robot/default.yaml"))
    arm, lib = make_arm(controller_library, hardware=config.arm)
    try:
        arm.start_current_log()
        arm.torque_on_all()
        lib.fake_set_load_raw(5, 990)
        # Adjacent raw readings at 2.69 mA/unit straddle 4400 mA.
        lib.fake_set_load_raw(axis, (sign * 1635) & 0xffff)
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline:
            state = arm.snapshot()
            assert not state.fault and state.torque_enabled
            if state.currents_ma.get(axis) == sign * 4398:
                break
            time.sleep(.005)
        else:
            pytest.fail(f"no 4398 mA sample on axis {axis}")
        lib.fake_set_load_raw(axis, (sign * 1636) & 0xffff)
        assert f"ID {axis} measured {sign * 4401} mA (limit 4400 mA)" in await_fault(arm, lib)
    finally:
        arm.close()
    report = capfd.readouterr().err
    assert "limit_ma=1:4400,2:4400,3:4400,4:4400 " in report
    assert f"{axis}:4401" in report and f",{sign * 4398}," in report


@pytest.mark.parametrize("roll", [-0.3, 0.3])
@pytest.mark.parametrize("direction", [-1, 1])
def test_roll_motor_polarity_matches_command_and_measured_feedback(controller_library, roll, direction):
    """Configured Roll polarity must match native command and readback."""
    from types import SimpleNamespace
    from elesim_robot.runtime import RobotRuntime

    hardware = HardwareConfig(motor_direction=(1, direction, 1, -1))
    arm, lib = make_arm(controller_library, hardware=hardware)
    try:
        assert arm.direction[2] == direction
        arm.torque_on_all()
        start = lib.fake_read(2, 116)
        arm.command_q((-0.1, roll, 0.0, 0.0))
        deadline = time.monotonic() + 0.5
        goal = start
        while goal == start and time.monotonic() < deadline:
            time.sleep(0.01)
            goal = lib.fake_read(2, 116)
        assert (goal - start) * roll * direction > 0

        # Feed back the SDK goal as a measured encoder sample through the
        # production telemetry conversion, without moving a physical motor.
        raw_ticks = {motor: lib.fake_read(motor, 132) for motor in range(1, 6)}
        raw_ticks[2] = goal
        sample = SimpleNamespace(
            ticks=raw_ticks, sampled_at=0.0, currents_ma={}, claw_load_permille=0,
        )
        runtime = SimpleNamespace(hw=arm, mapping=SimMappingConfig())
        snapshot = RobotRuntime._arm_snapshot_from_native(runtime, sample)
        assert snapshot.q.roll_rad * roll > 0
        canonical_ticks = goal if direction > 0 else 4095 - goal
        expected = (canonical_ticks / 4095.0 - 0.5) * math.pi
        assert snapshot.q.roll_rad == pytest.approx(expected)
    finally:
        arm.close()


def test_manual_goal_writes_once_and_auto_restarts_at_measurement(controller_library):
    arm, lib = make_arm(controller_library)
    goal = (-.1, math.pi / 2, math.pi / 5, -math.pi / 5)
    try:
        with pytest.raises(RuntimeError, match="torque"):
            arm.manual_q(goal)
        arm.torque_on_all()
        arm.command_q((-.05, -.8, 0., 0.))
        arm.manual_q(goal)
        writes = lib.fake_arm_writes()
        assert [lib.fake_read(i, 116) for i in range(1, 5)] == [
            round(200 * 4095 / 360), 4095, 4095, 4095]
        time.sleep(.04)
        assert lib.fake_arm_writes() == writes
        arm.manual_q((-.06, -1., 0., 0.))
        assert lib.fake_arm_writes() == writes + 1
        arm.command_q((-.1, .8, 0., 0.))
        deadline = time.monotonic() + 1.
        assert lib.fake_arm_writes() >= writes + 2
        while lib.fake_read(2, 116) == 2048 and time.monotonic() < deadline:
            time.sleep(.002)
        assert 2048 < lib.fake_read(2, 116) < 3000
        arm.manual_q(goal)
        arm.safe_hold_arm()
        time.sleep(.03)
        assert lib.fake_read(2, 116) == 2048
    finally:
        arm.close()


def test_manual_profile_and_bounds_checked_before_write(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        with pytest.raises(RuntimeError, match="bounds"):
            arm.manual_q((-.5, 0., 0., 0.))
        lib.fake_time_profile()
        with pytest.raises(RuntimeError, match="velocity profile"):
            arm.manual_q((-.1, .3, 0., 0.))
        assert lib.fake_arm_writes() == 0
    finally:
        arm.close()


def test_target_cannot_bypass_slew_limit_and_torque_off_discards_it(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        start = lib.fake_read(2, 116)
        now = time.monotonic()
        arm.command_q((-0.1, 1.0, 0.4, -0.4))
        time.sleep(0.08)
        elapsed = time.monotonic() - now
        limit = _native_config(HardwareConfig(), SimMappingConfig(), SafetyConfig()).max_motor_velocity_deg_s[1]
        change = abs(lib.fake_read(2, 116) - start)
        assert 0 < change <= limit * (elapsed + 0.025) * 4095 / 360 + 1
        # A stale queued target must not resume after torque is cycled.
        arm.torque_off_all()
        arm.torque_on_all()
        time.sleep(0.03)
        assert lib.fake_read(2, 116) == 2048
        config = _native_config(HardwareConfig(), SimMappingConfig(), SafetyConfig())
        profile_cap = math.floor(config.max_motor_velocity_deg_s[2] / (0.229 * 6.0))
        assert lib.fake_read(3, 112) == min(HardwareConfig().profile_vel_seg1, profile_cap)
    finally:
        arm.close()


def test_scheduler_stall_never_becomes_a_large_goal_jump(controller_library):
    lib = ctypes.CDLL(str(controller_library))
    lib.probe_stalled_step.argtypes = [ctypes.c_double]
    lib.probe_stalled_step.restype = ctypes.c_double
    assert lib.probe_stalled_step(10.0) == pytest.approx(0.2)
    assert lib.probe_stalled_step(0.005) == pytest.approx(0.05)


@pytest.mark.parametrize("motor_id", [5, 3])
def test_reboot_faulted_motor_rebases_goal_then_verifies_all_torque_off(controller_library, motor_id):
    from dataclasses import replace

    arm, lib = make_arm(
        controller_library, hardware=HardwareConfig(claw_enabled=motor_id == 5),
        safety=replace(SafetyConfig(), read_failure_limit=1, monitor_period_s=0.01),
    )
    lib.fake_set_hardware_error.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.fake_reboot_count.argtypes = [ctypes.c_int]
    lib.fake_reboot_count.restype = ctypes.c_int
    try:
        arm.torque_on_all()
        lib.fake_set_position(motor_id, 1777)
        lib.fake_set_hardware_error(motor_id, 1)
        deadline = time.monotonic() + 1.0
        fault = arm.snapshot().fault
        while not fault and time.monotonic() < deadline:
            time.sleep(0.01)
            fault = arm.snapshot().fault
        assert f"Dynamixel ID {motor_id}" in fault and "Hardware error occurred" in fault
        assert all(lib.fake_read(motor, 64) == 0 for motor in range(1, 6))

        assert arm.reboot_faulted_motor() == motor_id

        assert lib.fake_reboot_count(motor_id) == 1
        assert lib.fake_goal_at_reboot(motor_id) == 1777, "stale goal at SDK reboot entry"
        assert lib.fake_read(motor_id, 116) == 1777
        assert all(lib.fake_read(motor, 64) == 0 for motor in range(1, 6))
        state = arm.snapshot()
        assert state.fault == ""
        assert state.torque_enabled is False
    finally:
        arm.close()


def test_reboot_faulted_motor_requires_hardware_fault_and_torque_off(controller_library):
    arm, _lib = make_arm(controller_library)
    try:
        with pytest.raises(RuntimeError, match="no_rebootable_dynamixel_hardware_error"):
            arm.reboot_faulted_motor()
        arm.torque_on_all()
        with pytest.raises(RuntimeError, match="torque_must_be_off"):
            arm.reboot_faulted_motor()
    finally:
        arm.close()


def test_reboot_faulted_motor_checks_hardware_torque_registers(controller_library):
    from dataclasses import replace

    arm, lib = make_arm(
        controller_library,
        safety=replace(SafetyConfig(), read_failure_limit=1, monitor_period_s=0.01),
    )
    lib.fake_set_hardware_error.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.fake_set_torque.argtypes = [ctypes.c_int, ctypes.c_uint]
    try:
        lib.fake_set_hardware_error(5, 1)
        deadline = time.monotonic() + 1.0
        fault = arm.snapshot().fault
        while not fault and time.monotonic() < deadline:
            time.sleep(0.01)
            fault = arm.snapshot().fault
        assert "Hardware error occurred" in fault

        # Simulate a failed/externally overridden torque-off state while the
        # native software flag says off. Reboot must trust the register read.
        lib.fake_set_torque(2, 1)
        with pytest.raises(RuntimeError, match="torque_not_off_before_reboot_for_id_2"):
            arm.reboot_faulted_motor()
        assert lib.fake_read(5, 116) == 0  # No pre-reboot goal write occurred.
    finally:
        arm.close()


def test_gripper_contact_rebases_goal_without_dropping_arm_torque(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        lib.fake_set_load_raw(5, 400)  # XL430 Present Load: 40% estimated load.
        arm.command_claw_deg(230.0)
        time.sleep(0.30)

        sample = arm.snapshot()
        assert sample.claw_load_permille == 400
        assert 5 not in sample.currents_ma

        measured_tick = lib.fake_read(5, 132)
        assert lib.fake_read(5, 116) == measured_tick
        assert all(lib.fake_read(motor, 64) == 1 for motor in range(1, 5))

        # Repeated close intent must not reapply the fully-closed goal after contact.
        arm.command_claw_deg(230.0)
        assert lib.fake_read(5, 116) == measured_tick

        # An explicit open command releases the contact hold.
        arm.command_claw_deg(340.0)
        assert lib.fake_read(5, 116) > measured_tick
    finally:
        arm.close()


def test_gripper_sustained_load_holds_while_still_compressing_object(controller_library):
    arm, lib = make_arm(controller_library)
    lib.fake_set_load_raw.argtypes = [ctypes.c_int, ctypes.c_uint]
    lib.fake_set_position.argtypes = [ctypes.c_int, ctypes.c_uint]
    stop = threading.Event()
    mover = None
    try:
        arm.torque_on_all()
        lib.fake_set_load_raw(5, 400)  # 40% estimated load, above claw threshold.
        arm.command_claw_deg(230.0)

        def compress_object():
            while not stop.is_set():
                measured = lib.fake_read(5, 132)
                goal = lib.fake_read(5, 116)
                if measured > goal:
                    lib.fake_set_position(5, max(goal, measured - 12))
                time.sleep(0.015)

        mover = threading.Thread(target=compress_object)
        mover.start()
        time.sleep(0.25)
        stop.set()
        mover.join(timeout=1.0)

        measured_tick = lib.fake_read(5, 132)
        assert measured_tick < 3000  # The gripper was still moving at contact.
        assert lib.fake_read(5, 116) == measured_tick
        assert all(lib.fake_read(motor, 64) == 1 for motor in range(1, 5))
    finally:
        stop.set()
        if mover is not None:
            mover.join(timeout=1.0)
        arm.close()


def test_four_motor_bus_never_enables_or_commands_claw(controller_library):
    arm, lib = make_arm(controller_library, hardware=HardwareConfig(claw_enabled=False, baudrate=57600))
    try:
        arm.torque_on_all()
        assert all(lib.fake_read(i, 64) == 1 for i in range(1, 5))
        assert lib.fake_read(5, 64) == 0
        snapshot = arm.snapshot()
        assert set(snapshot.ticks) == {1, 2, 3, 4}
        assert snapshot.claw_load_permille is None
        with pytest.raises(RuntimeError, match="claw_not_installed"):
            arm.command_claw_deg(230)
        arm.torque_off_all()
        assert all(lib.fake_read(i, 64) == 0 for i in range(1, 6))
    finally:
        arm.close()


def wait_until(predicate):
    deadline = time.monotonic() + 2
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(.005)


@pytest.mark.parametrize("baudrate", [57600, 1000000])
@pytest.mark.parametrize("event", ["overcurrent", "alert", "off"])
def test_missing_axis_freezes_fresh_goals_without_auto_resume(controller_library, event, baudrate):
    arm, lib = make_arm(controller_library, hardware=HardwareConfig(claw_enabled=True, baudrate=baudrate))
    try:
        arm.torque_on_all()
        lib.fake_set_position(1, 2123)
        lib.fake_set_position(2, 2234)
        lib.fake_set_position(5, 3100)
        lib.fake_miss(2)
        wait_until(lambda: lib.fake_read(5, 116) == 3100)
        state = arm.snapshot()
        assert state.communication_hold and state.torque_enabled and not state.valid
        assert lib.fake_read(1, 116) == 2123 and lib.fake_read(2, 116) == 2048
        assert all(lib.fake_read(i, 64) for i in range(1, 6))
        lib.fake_set_position(1, 2150)
        arm.safe_hold_arm()
        with pytest.raises(RuntimeError, match="safety fault"):
            arm.torque_on_all()
        if event == "off":
            lib.fake_miss(0)
            wait_until(lambda: lib.fake_read(2, 116) == 2234)
            assert lib.fake_read(1, 116) == 2123
            assert arm.snapshot().communication_hold
            arm.torque_off_all()
            arm.clear_fault()
            assert not arm.snapshot().communication_hold
        else:
            if event == "alert":
                lib.fake_set_hardware_error(4, 1)
            else:
                lib.fake_set_load_raw(4, 1200)
            wait_until(lambda: not arm.snapshot().torque_enabled)
            assert not arm.snapshot().communication_hold
            assert "ID 4" in arm.snapshot().fault
        assert all(lib.fake_read(i, 64) == 0 for i in range(1, 6))
    finally:
        arm.close()


def test_hold_never_enables_torque_or_writes_goals_while_off(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        lib.fake_miss(3)
        wait_until(lambda: arm.snapshot().communication_hold)
        lib.fake_miss(0)
        time.sleep(.12)
        assert arm.snapshot().communication_hold
        assert not arm.snapshot().torque_enabled
        assert all(lib.fake_read(i, address) == 0 for i in arm.ids for address in (64, 116))
        arm.clear_fault()
        assert not arm.snapshot().fault
    finally:
        arm.close()


def test_partial_torque_loss_does_not_rearm_or_resume(controller_library, capfd):
    arm, lib = make_arm(controller_library, hardware=HardwareConfig(claw_enabled=True))
    try:
        arm.torque_on_all()
        for motor in range(1, 5):
            lib.fake_set_torque(motor, 0)
        lib.fake_set_position(5, 3150)
        wait_until(lambda: lib.fake_read(5, 116) == 3150)
        state = arm.snapshot()
        assert state.communication_hold and state.torque_enabled
        assert state.torque_by_id == {1: False, 2: False, 3: False, 4: False, 5: True}
        assert "realtime_ms=32001 voltage_dV=121 temperature_C=38 hardware_error=0" in capfd.readouterr().err
        lib.fake_miss(2)
        wait_until(lambda: arm.snapshot().torque_by_id[2] is None)
        with pytest.raises(RuntimeError):
            arm.torque_off_all()
        assert arm.snapshot().torque_by_id[2] is None
        with pytest.raises(RuntimeError):
            arm.clear_fault()
        lib.fake_miss(0)
        wait_until(lambda: arm.snapshot().torque_by_id[2] is False)
        assert arm.snapshot().communication_hold
        arm.clear_fault()
        assert not arm.snapshot().torque_enabled
    finally:
        arm.close()


def test_goal_tx_failure_holds_without_torque_cycle(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        lib.fake_set_position(1, 1900)
        lib.fake_fail_tx()
        with pytest.raises(RuntimeError):
            arm.manual_q((-.06, -1., 0., 0.))
        wait_until(lambda: lib.fake_read(1, 116) == 1900)
        assert arm.snapshot().communication_hold
        assert all(lib.fake_read(i, 64) for i in arm.ids)
    finally:
        arm.close()


def test_serial_only_install_rejects_timed_stream(controller_library):
    arm, lib = make_arm(controller_library, hardware=HardwareConfig(baudrate=57600))
    try:
        arm.torque_on_all()
        with pytest.raises(RuntimeError, match="invalid arm stream"):
            arm.enqueue_q(home_q(), index=0, count=5, period_us=10000)
        assert arm.stream_consumed() == -1 and lib.fake_arm_writes() == 0
    finally:
        arm.close()
