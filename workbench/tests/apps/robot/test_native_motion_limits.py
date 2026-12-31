import ctypes
import math
import shutil
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from elesim_protocol import SimMappingConfig, linear_effective_q_bounds, make_envelope
from elesim_robot.arm.dynamixel import NativeArm, _native_config
from elesim_robot.config import HardwareConfig, SafetyConfig, load_config
from elesim_robot.runtime import RobotRuntime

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
#include "current_trace.h"
#include "motion_limits.h"
extern "C" const char* probe_current_window() {
  elesim_arm::CurrentTrace<2> window;
  window.observe(1., {{0,-2152,0,0}, 1777, true});
  window.observe(1.05, {{0,538,0,0}, 1800, true});
  window.observe(1.10, {{0,0,0,0}, 1810, false});
  static const auto line = window.format_window({4400,4400,4400,4400});
  return line.c_str();
}
extern "C" unsigned fake_read(int id, int address) { return dynamixel::registers[id][address]; }
extern "C" void fake_register(int id, int address, unsigned value) {
  dynamixel::registers[id][address] = value;
}
extern "C" void fake_ignore_write(int address) { dynamixel::ignored_write_address = address; }
extern "C" void fake_roll_preload(int count) { dynamixel::roll_preload_changes = count; }
extern "C" void fake_overrun_once(int id) { dynamixel::single_overrun_id = id; }
extern "C" int fake_overrun_pending() { return dynamixel::single_overrun_id; }
extern "C" int fake_current_at_enable(int id) { return dynamixel::current_at_enable[id]; }
extern "C" int fake_current_at_pid_write() { return dynamixel::current_at_live_pid_write; }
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
extern "C" void fake_gain_failure(int mode) { dynamixel::gain_failure = mode; }
extern "C" int fake_enables() { return dynamixel::torque_enables; }
extern "C" void fake_clear_gains() {
  for (int id = 1; id <= 4; ++id)
    for (int addr = 76; addr <= 84; addr += 2) dynamixel::registers[id][addr] = 0;
}
extern "C" void fake_reset() {
  dynamixel::gain_failure = 0;
  dynamixel::ignored_write_address = -1;
  dynamixel::single_overrun_id = 0;
  dynamixel::current_at_live_pid_write = -1;
  dynamixel::torque_enables = 0;
  dynamixel::fail_tx = false;
  dynamixel::missing_id = 0;
  dynamixel::arm_writes = 0;
  dynamixel::enabled_before_hold = 0;
  for (int id=1; id<=5; ++id) {
    dynamixel::hardware_errors[id] = 0;
    dynamixel::reboot_count[id] = 0;
    dynamixel::goal_at_reboot[id] = 0;
    dynamixel::current_at_enable[id] = -1;
    for (int address=0; address<256; ++address) dynamixel::registers[id][address] = 0;
    dynamixel::registers[id][0] = id == 5 ? 1060 : id == 3 ? 1120 : 1130;
    dynamixel::registers[id][11] = 3;
    if (id <= 4) dynamixel::registers[id][38] = 2047;
    dynamixel::registers[id][48] = 4095;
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


def make_arm(path, *, safety=None, hardware=None, mapping=None):
    arm = NativeArm("test-only-no-hardware", hardware=hardware or HardwareConfig(), mapping=mapping or SimMappingConfig(),
                    safety=safety or SafetyConfig(), library_path=path)
    lib = arm._library
    lib.fake_reset()
    lib.fake_read.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.fake_read.restype = ctypes.c_uint
    lib.fake_register.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint]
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


def test_gains_are_reapplied_each_cycle_before_torque(controller_library):
    hardware = load_config(ROOT / "payload/config/robot/default.yaml").arm
    gains = list(hardware.motor_gains)
    gains[0] = replace(gains[0], position_p=16383, position_i=258, position_d=301,
                       velocity_p=460, velocity_i=1550)
    arm, lib = make_arm(controller_library, hardware=replace(hardware, motor_gains=tuple(gains)))
    try:
        for _ in range(2):
            lib.fake_clear_gains()
            arm.torque_on_all()
            for motor in range(1, 5):
                actual = [lib.fake_read(motor, addr) for addr in (76, 78, 80, 82, 84)]
                assert actual == ([1550, 460, 301, 258, 16383] if motor == 1
                                  else [1920, 100, (0, 0, 4, 2)[motor - 1], 0, 1200])
            arm.torque_off_all()
    finally:
        arm.close()


@pytest.mark.parametrize("mode, message", [(1, "ID 4"), (2, "ID 4"),
                                          (3, "gain mismatch ID 4 address 84 expected 1200")])
def test_gain_failure_prevents_even_first_torque_enable(controller_library, mode, message):
    arm, lib = make_arm(controller_library)
    try:
        lib.fake_gain_failure(mode)
        with pytest.raises(RuntimeError, match=message):
            arm.torque_on_all()
        assert lib.fake_enables() == 0
        assert all(lib.fake_read(i, 64) == 0 for i in arm.ids)
        assert not arm.snapshot().torque_enabled
    finally:
        arm.close()


@pytest.mark.parametrize("changes", [1, 2])
def test_roll_preload_requires_exact_readback_after_one_tick_change(controller_library, changes):
    arm, lib = make_arm(controller_library)
    try:
        lib.fake_set_position(2, 2126)
        lib.fake_roll_preload(changes)
        if changes == 1:
            arm.torque_on_all()
            assert lib.fake_bad_enable() == 0
            assert lib.fake_read(2, 116) == lib.fake_read(2, 132) == 2127
        else:
            with pytest.raises(RuntimeError, match="goal preload mismatch ID 2"):
                arm.torque_on_all()
            assert lib.fake_enables() == 0
    finally:
        lib.fake_roll_preload(0)
        arm.close()


def test_torque_on_preloads_measured_hold_before_enabling_any_motor(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        assert lib.fake_bad_enable() == 0
        assert [lib.fake_read(i, 11) for i in arm.ids] == [5, 5, 5, 5, 3]
        assert [lib.fake_current_at_enable(i) for i in arm.ids] == [1635] * 4 + [0]
        assert [lib.fake_read(i, 112) for i in range(1, 6)] == [218, 218, 122, 218, 20]
        for motor in range(1, 6):
            assert lib.fake_read(motor, 64) == 1, f"motor {motor} torque not enabled"
            assert lib.fake_read(motor, 116) == lib.fake_read(motor, 132)
    finally:
        arm.close()


@pytest.mark.parametrize("address, message", [
    (11, "mode mismatch"), (102, "Goal Current mismatch"), (116, "goal preload mismatch"),
])
def test_mode5_rejects_silent_write_loss_before_torque(controller_library, address, message):
    arm, lib = make_arm(controller_library)
    try:
        lib.fake_ignore_write(address)
        with pytest.raises(RuntimeError, match=message):
            arm.torque_on_all()
        assert lib.fake_enables() == 0
        assert all(lib.fake_read(i, 64) == 0 for i in arm.ids)
    finally:
        arm.close()


@pytest.mark.parametrize("motor, address, value, message", [
    (2, 0, 1060, "unexpected motor model"), (5, 0, 1130, "unexpected motor model"),
    (1, 10, 8, "Drive Mode"), (5, 10, 8, "Drive Mode"),
    (2, 20, -1025, "Homing Offset"), (4, 20, 1025, "Homing Offset"),
    (1, 38, 0, "Current Limit"), (3, 38, 2048, "Current Limit"),
    (2, 48, 4096, "position limits"), (2, 52, 4096, "position limits"),
    (3, 132, -1, "position outside"), (4, 132, 4096, "position outside"),
    (4, 52, 2049, "position outside"), (4, 48, 2047, "position outside"),
])
def test_mode5_preflight_rejects_unsafe_registers(controller_library, motor, address, value, message):
    arm, lib = make_arm(controller_library)
    try:
        lib.fake_register(motor, address, value)
        with pytest.raises(RuntimeError, match=message):
            arm.torque_on_all()
        assert lib.fake_enables() == 0
        assert all(lib.fake_read(i, 64) == 0 for i in arm.ids)
        if address == 10:
            assert lib.fake_read(motor, 116) == 0  # A goal write could switch on torque.
    finally:
        arm.close()


@pytest.mark.parametrize("bend", [-math.pi / 5, math.pi / 5])
def test_mode5_enforces_eeprom_position_limits_on_reversed_axis(controller_library, bend):
    arm, lib = make_arm(controller_library)
    try:
        lib.fake_register(4, 52, 2000)
        lib.fake_register(4, 48, 2100)
        arm.torque_on_all()
        with pytest.raises(RuntimeError):
            arm.manual_q((-.1, 0., 0., bend))
        assert lib.fake_arm_writes() == 0
    finally:
        arm.close()


def test_transient_encoder_crossing_is_confirmed_before_fault(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        lib.fake_overrun_once(4)
        wait_until(lambda: not lib.fake_overrun_pending())
        state = arm.snapshot()
        assert state.valid and state.torque_enabled and not state.fault
        assert state.ticks[4] == 2048
        assert lib.fake_enables() == len(arm.ids) and lib.fake_arm_writes() == 0
    finally:
        arm.close()


@pytest.mark.parametrize("tick", [-1, 4096])
def test_energized_multi_turn_feedback_cannot_be_clamped_to_a_valid_pose(controller_library, tick):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        lib.fake_register(3, 132, tick)
        wait_until(lambda: bool(arm.snapshot().fault))
        state = arm.snapshot()
        assert not state.valid and not state.torque_enabled and not state.communication_hold
        assert lib.fake_read(3, 116) == 2048
    finally:
        arm.close()


def test_goal_current_uses_per_motor_configuration_and_both_caps(controller_library):
    hardware = HardwareConfig(current_limit_ma=2500, roll_current_limit_ma=4400)
    gains = list(hardware.motor_gains)
    gains[3] = replace(gains[3], goal_current_ma=300)
    arm, lib = make_arm(controller_library, hardware=replace(hardware, motor_gains=tuple(gains)))
    try:
        lib.fake_register(3, 38, 500)
        arm.torque_on_all()
        assert [lib.fake_current_at_enable(i) for i in arm.ids] == [929, 1635, 500, 111, 0]
        assert [lib.fake_read(i, 38) for i in arm.ids] == [2047, 2047, 500, 2047, 0]
        for motor, ma in [(1, 2501), (2, 4401), (3, 1346)]:
            with pytest.raises(ValueError):
                arm.set_motor_tuning(motor, position=(500, 0, 0), goal_current_ma=ma)
        assert lib.fake_current_at_pid_write() == -1
        assert [lib.fake_read(i, 102) for i in arm.ids] == [929, 1635, 500, 111, 0]
        assert arm.snapshot().torque_enabled and not arm.snapshot().fault
        arm.set_motor_tuning(4, goal_current_ma=0)
        assert lib.fake_read(4, 102) == 0
        assert lib.fake_read(4, 64) == 1
        arm.torque_off_all()
        arm.torque_on_all()
        assert lib.fake_current_at_enable(4) == 111
    finally:
        arm.close()


def test_configured_goal_current_over_eeprom_limit_prevents_torque(controller_library):
    hardware = HardwareConfig()
    gains = list(hardware.motor_gains)
    gains[3] = replace(gains[3], goal_current_ma=300)
    arm, lib = make_arm(controller_library, hardware=replace(hardware, motor_gains=tuple(gains)))
    try:
        lib.fake_register(4, 38, 110)
        with pytest.raises(RuntimeError):
            arm.torque_on_all()
        assert lib.fake_enables() == 0
        assert lib.fake_read(4, 38) == 110
    finally:
        arm.close()


def test_explicit_startup_cap_above_eeprom_is_not_silently_reduced(controller_library):
    hardware = HardwareConfig()
    gains = list(hardware.motor_gains)
    gains[2] = replace(gains[2], goal_current_ma=1346)
    arm, lib = make_arm(controller_library, hardware=replace(hardware, motor_gains=tuple(gains)))
    try:
        lib.fake_register(3, 38, 500)  # 1345 mA
        with pytest.raises(RuntimeError, match="Goal Current exceeds"):
            arm.torque_on_all()
        assert lib.fake_enables() == 0
        assert lib.fake_read(3, 38) == 500
    finally:
        arm.close()


def test_robot_tuning_ack_requires_real_native_readback(controller_library):
    hardware = HardwareConfig()
    arm, lib = make_arm(controller_library, hardware=hardware)
    runtime = RobotRuntime(mapping=SimMappingConfig(), hardware_config=hardware)
    runtime.hw = arm

    def apply(seq, **payload):
        return runtime.apply(make_envelope(
            "motion_command", "pilot-a", target_id="robot-a", payload=payload,
            seq=seq, lease_id="lease-a",
        ))

    try:
        runtime.grant_lease("pilot-a", "lease-a")
        assert apply(1, command="torque_on") == (True, "torque_on")
        tuning = dict(command="set_motor_tuning", motor_id=4, goal_current_ma=300,
                      position={"p": 700, "i": 0, "d": 4})
        assert apply(2, **tuning) == (True, "motor_tuning_applied")
        assert [lib.fake_read(4, a) for a in (80, 82, 84, 102)] == [4, 0, 700, 111]
        assert lib.fake_enables() == 5 and lib.fake_arm_writes() == 0
        lib.fake_ignore_write(102)
        ok, reason = apply(3, command="set_motor_tuning", motor_id=4, goal_current_ma=500)
        assert not ok and "Goal Current mismatch" in reason
        assert runtime.safety_fault and not runtime.torque_enabled
    finally:
        runtime.close()


@pytest.mark.parametrize("motor", [1, 2, 3, 4])
def test_live_motor_tuning_preserves_motion_and_other_axes(controller_library, motor):
    arm, lib = make_arm(controller_library)
    try:
        with pytest.raises(RuntimeError):
            arm.set_motor_tuning(motor, position=(300, 0, 1))
        arm.torque_on_all()
        arm.manual_q((-.07, .2, -.1, .15))
        addresses = (11, 38, 64, 76, 78, 80, 82, 84, 102, 108, 112, 116)

        def registers():
            return {(i, address): lib.fake_read(i, address) for i in arm.ids for address in addresses}

        expected = registers()
        arm.set_motor_tuning(motor, position=(711, 259, 17), goal_current_ma=300)
        assert lib.fake_current_at_pid_write() == 111  # Lower the cap first.
        expected.update({(motor, 80): 17, (motor, 82): 259, (motor, 84): 711, (motor, 102): 111})
        assert registers() == expected
        arm.set_motor_tuning(motor, position=(500, 0, 1), goal_current_ma=4400)
        assert lib.fake_current_at_pid_write() == 111  # Raise the cap last.
        expected.update({(motor, 80): 1, (motor, 82): 0, (motor, 84): 500, (motor, 102): 1635})
        assert registers() == expected
        arm.set_motor_tuning(motor, position=(16383, 0, 0))
        arm.set_motor_tuning(motor, goal_current_ma=3)
        expected.update({(motor, 80): 0, (motor, 84): 16383, (motor, 102): 1})
        assert registers() == expected
        assert lib.fake_enables() == len(arm.ids) and lib.fake_arm_writes() == 1
        assert arm.snapshot().torque_enabled and not arm.snapshot().fault
        arm.torque_off_all()
        arm.torque_on_all()
        assert lib.fake_read(motor, 84) == 1200
        assert lib.fake_current_at_enable(motor) == 1635
    finally:
        arm.close()


def test_live_tuning_rejects_invalid_values_before_touching_hardware(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        for motor in (0, 5, True, 2**32 + 1):
            with pytest.raises(ValueError):
                arm.set_motor_tuning(motor, goal_current_ma=300)
        with pytest.raises(ValueError):
            arm.set_motor_tuning(1)
        for ma in (-1, 1, 2, 4401, 2**32 + 3, 300., True):
            with pytest.raises(ValueError):
                arm.set_motor_tuning(1, position=(300, 0, 1), goal_current_ma=ma)
        for pid in ((500, 0), (500, -1, 0), (16384, 0, 0), (500, 0, False), (500., 0, 0)):
            with pytest.raises(ValueError):
                arm.set_motor_tuning(1, position=pid, goal_current_ma=300)
        assert lib.fake_current_at_pid_write() == -1
        assert lib.fake_read(1, 102) == 1635 and lib.fake_read(1, 84) == 1200
        assert arm.snapshot().torque_enabled and not arm.snapshot().fault
    finally:
        arm.close()


@pytest.mark.parametrize("failure", [1, 2])
def test_live_tuning_transport_failure_enters_communication_hold(controller_library, failure):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        arm.manual_q((-.07, .2, -.1, .15))
        lib.fake_gain_failure(failure)
        with pytest.raises(RuntimeError):
            arm.set_motor_tuning(4, position=(300, 0, 1))
        lib.fake_gain_failure(0)
        wait_until(lambda: all(lib.fake_read(i, 116) == 2048 for i in range(1, 5)))
        assert arm.snapshot().communication_hold and arm.snapshot().torque_enabled
        with pytest.raises(RuntimeError):
            arm.set_motor_tuning(1, goal_current_ma=300)
        assert lib.fake_enables() == len(arm.ids)
    finally:
        arm.close()


def test_tuning_requires_actual_torque_and_cannot_rearm_a_lost_axis(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        lib.fake_set_torque(4, 0)
        with pytest.raises(RuntimeError):
            arm.set_motor_tuning(4, goal_current_ma=300)
        assert arm.snapshot().communication_hold
        assert lib.fake_read(4, 102) == 1635
        assert lib.fake_read(4, 64) == 0
        assert lib.fake_enables() == len(arm.ids)
    finally:
        arm.close()


@pytest.mark.parametrize("fault", ["pid", "current", "overcurrent", "mode"])
def test_live_tuning_latches_unsafe_feedback(controller_library, fault):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        if fault == "pid":
            lib.fake_gain_failure(3)
        elif fault == "current":
            lib.fake_ignore_write(102)
        elif fault == "mode":
            lib.fake_register(4, 11, 3)
        else:
            lib.fake_set_load_raw(4, 1636)
        with pytest.raises(RuntimeError):
            arm.set_motor_tuning(4, position=(300, 0, 1), goal_current_ma=300)
        state = arm.snapshot()
        assert state.fault and not state.torque_enabled and not state.communication_hold
        assert all(lib.fake_read(i, 64) == 0 for i in arm.ids)
        if fault != "pid":
            assert lib.fake_current_at_pid_write() == -1
    finally:
        arm.close()


@pytest.mark.parametrize("fault_id,raw", [(2, 1700), (1, 1000), (3, 1000), (4, 1000)])
def test_roll_current_override_preserves_per_motor_torque_cut(controller_library, capfd, fault_id, raw):
    hardware = HardwareConfig(current_limit_ma=2500, roll_current_limit_ma=4400)
    arm, lib = make_arm(controller_library, hardware=hardware)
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
    assert "limit_ma=1:2500,2:4400,3:2500,4:2500 " in capfd.readouterr().err


@pytest.mark.parametrize("axis", [1, 2, 3, 4])
@pytest.mark.parametrize("sign", [-1, 1])
def test_default_limits_and_cutoff_sample(controller_library, capfd, axis, sign):
    config = load_config(ROOT / "payload/config/robot/default.yaml")
    arm, lib = make_arm(controller_library, hardware=config.arm)
    try:
        arm.torque_on_all()
        lib.fake_set_load_raw(5, 990)
        # The adjacent raw values straddle 4400 mA at 2.69 mA/unit.
        lib.fake_set_load_raw(axis, (sign * 1635) & 0xffff)
        wait_until(lambda: arm.snapshot().currents_ma.get(axis) == sign * 4398)
        assert arm.snapshot().torque_enabled and not arm.snapshot().fault
        lib.fake_set_load_raw(axis, (sign * 1636) & 0xffff)
        wait_until(lambda: bool(arm.snapshot().fault))
        state = arm.snapshot()
        assert f"ID {axis} measured {sign * 4401} mA (limit 4400 mA)" in state.fault
        assert not state.valid and not state.torque_enabled
        assert all(lib.fake_read(motor, 64) == 0 for motor in arm.ids)
    finally:
        arm.close()
    report = capfd.readouterr().err
    assert "limit_ma=1:4400,2:4400,3:4400,4:4400 " in report
    assert f"{axis}:4401" in report and f",{sign * 4398}," in report
    # No access to the remaining motors after a trip. Their readings are missing.
    assert f",{sign * 4401}" + ",-" * (4 - axis) + ",2048,1" in report
    assert report.count("current trace samples=") == 1


def test_current_log_records_idle_and_motion_without_a_pilot(controller_library, capfd):
    arm, lib = make_arm(controller_library, safety=SafetyConfig(monitor_period_s=.01))
    try:
        lib.fake_set_load_raw(5, 990)
        lib.fake_set_load_raw(2, 100)
        wait_until(lambda: arm.snapshot().currents_ma.get(2) == 269)
        arm.torque_on_all()
        lib.fake_set_load_raw(2, (-800) & 0xffff)
        wait_until(lambda: arm.snapshot().currents_ma.get(2) == -2152)
        lib.fake_set_load_raw(2, 200)
        wait_until(lambda: arm.snapshot().currents_ma.get(2) == 538)
        reports = []

        def periodic_output():
            reports.append(capfd.readouterr().err)
            return ",0,538,0,0,2048,1" in reports[-1]

        wait_until(periodic_output)
        report = "".join(reports)
        assert arm.snapshot().torque_enabled and "current trace" not in report
        assert "[robot-arm] current samples=" in report
        assert "max_abs_ma=1:0,2:2152,3:0,4:0 " in report
        assert "omitted=0 recent(ms,ma1,ma2,ma3,ma4,roll_tick,torque)=" in report
        assert ",0,269,0,0,2048,0" in report and ",0,-2152,0,0,2048,1" in report
        arm.torque_off_all()
        arm.torque_off_all()
        report = capfd.readouterr().err
        assert report.count("current trace samples=") == 1
        assert "max_abs_ma=1:0,2:2152,3:0,4:0 " in report
        arm.torque_on_all()
        lib.fake_set_load_raw(2, 1636)
        wait_until(lambda: bool(arm.snapshot().fault))
    finally:
        arm.close()
    tail = capfd.readouterr().err
    assert tail.count("current trace samples=") == 1
    assert ",0,4401,-,-,2048,1" in tail and "-2152" not in tail


def test_diagnostic_log_keeps_same_reply_and_missing_values(controller_library, capfd):
    arm, lib = make_arm(controller_library, hardware=HardwareConfig(claw_enabled=True),
                        safety=SafetyConfig(monitor_period_s=.01))
    try:
        lib.fake_set_load_raw(2, (-100) & 0xffff)
        lib.fake_set_load_raw(5, 230)
        wait_until(lambda: all(v is False for v in arm.snapshot().torque_by_id.values()))
        arm.torque_on_all()
        lib.fake_miss(2)
        wait_until(lambda: arm.snapshot().communication_hold)
        wait_until(lambda: arm.snapshot().torque_by_id[5] is True)
        lib.fake_register(4, 70, 4)
        wait_until(lambda: not arm.snapshot().communication_hold)
        assert not arm.snapshot().torque_enabled
    finally:
        arm.close()
    lines = capfd.readouterr().err.splitlines()
    rows = [row.split(",") for line in lines if line.startswith("[robot-arm] diagnostics ")
            for row in line.split(")=")[1].split("|")]
    assert rows and all(len(row) == 11 and int(row[0]) > 0 for row in rows)
    assert {row[1] for row in rows} == set("12345")
    assert any(row[1:] == ["2", "0", "0", "0", "-269", "-", "121", "32001", "38", "0"]
               for row in rows)
    assert any(row[1:] == ["5", "0", "0", "1", "-", "230", "121", "32001", "38", "0"]
               for row in rows)
    assert any(row[1:] == ["2", "-3001", "0"] + ["-"] * 7 for row in rows)
    assert any(row[1] == "4" and row[-1] == "4" for row in rows)


def test_late_current_reader_preserves_overwritten_peak(controller_library):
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
        assert writing.wait(3)
        lib.fake_set_load_raw(1, 1636)
        wait_until(lambda: bool(arm.snapshot().fault))
        assert not arm.snapshot().torque_enabled
        arm.close()
        assert arm._log_thread.is_alive() and arm._handle is None
    finally:
        release.set()
        arm.close()
        arm._log_thread.join(1)
    assert not arm._log_thread.is_alive()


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
            round(200 * 4095 / 360), 4095, 0, 0]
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


@pytest.mark.parametrize("address,value", [(10, 8), (48, 2000), (52, 2100)])
def test_reboot_preload_cannot_energize_motor_or_bypass_position_limits(
        controller_library, address, value):
    arm, lib = make_arm(controller_library, safety=SafetyConfig(monitor_period_s=0.01))
    try:
        lib.fake_register(4, address, value)
        lib.fake_set_hardware_error(4, 1)
        wait_until(lambda: "Hardware error occurred" in arm.snapshot().fault)
        with pytest.raises(RuntimeError, match="Drive Mode|position outside"):
            arm.reboot_faulted_motor()
        assert lib.fake_enables() == 0 and lib.fake_reboot_count(4) == 0
        assert lib.fake_read(4, 116) == 0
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


@pytest.mark.parametrize("event", ["overcurrent", "alert", "off"])
def test_missing_axis_freezes_fresh_goals_without_auto_resume(controller_library, capfd, event):
    arm, lib = make_arm(controller_library, hardware=HardwareConfig(claw_enabled=True))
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
                lib.fake_set_load_raw(4, 1636)
            wait_until(lambda: not arm.snapshot().torque_enabled)
            assert not arm.snapshot().communication_hold
            assert "ID 4" in arm.snapshot().fault
        assert all(lib.fake_read(i, 64) == 0 for i in range(1, 6))
    finally:
        arm.close()
    if event == "overcurrent":
        assert ",-,-,-,4401,-,1" in capfd.readouterr().err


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


def test_live_arm_profiles_preserve_goals_and_torque(controller_library):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        arm.manual_q((-.07, .2, -.1, .15))

        def unchanged():
            return [lib.fake_read(i, address) for i in arm.ids
                    for address in (11, 64, 76, 78, 108, 112, 116)]

        def tuning():
            return [tuple(lib.fake_read(i, address) for address in (84, 82, 80, 102))
                    for i in arm.ids]

        fixed, normal = unchanged(), tuning()
        for _ in range(2):
            arm.set_arm_profile("compliant")
            assert tuning() == [(110, 0, 8, 1486), (950, 0, 55, 1486),
                                (400, 0, 360, 1486), (100, 0, 90, 1486)] + normal[4:]
            assert unchanged() == fixed
            arm.set_arm_profile("normal")
            assert tuning() == normal
            assert unchanged() == fixed
        assert lib.fake_enables() == len(arm.ids) and lib.fake_arm_writes() == 1
    finally:
        arm.close()


def test_profile_preflights_all_caps(controller_library):
    arm, lib = make_arm(controller_library, hardware=replace(HardwareConfig(), roll_current_limit_ma=3500))
    try:
        arm.torque_on_all()
        with pytest.raises(ValueError, match="limit ID 2"):
            arm.set_arm_profile("compliant")
        assert lib.fake_read(1, 84) == 1200 and lib.fake_read(1, 102) == 1635
        assert arm.snapshot().torque_enabled and not arm.snapshot().fault
    finally:
        arm.close()


@pytest.mark.parametrize("failure", [1, 3])
def test_profile_failure_does_not_report_success(controller_library, failure):
    arm, lib = make_arm(controller_library)
    try:
        arm.torque_on_all()
        wait_until(lambda: arm.snapshot().torque_enabled)
        lib.fake_gain_failure(failure)
        with pytest.raises(RuntimeError):
            arm.set_arm_profile("compliant")
        lib.fake_gain_failure(0)
        if failure == 1:
            wait_until(lambda: arm.snapshot().torque_enabled)
        assert all(lib.fake_read(i, 64) == int(failure == 1) for i in arm.ids)
        state = arm.snapshot()
        assert state.fault
        assert state.communication_hold == (failure == 1)
        assert state.torque_enabled == (failure == 1)
        assert lib.fake_enables() == len(arm.ids)
    finally:
        arm.close()


def test_arm_profile_restores_installed_override_and_resets_on_activation(controller_library):
    hw = HardwareConfig()
    gain = replace(hw.motor_gains[2], position_p=1010, position_i=2, position_d=7,
                   goal_current_ma=4100)
    hw = replace(hw, motor_gains=(*hw.motor_gains[:2], gain, hw.motor_gains[3]))
    arm, lib = make_arm(controller_library, hardware=hw)
    try:
        def bend1():
            return tuple(lib.fake_read(3, address) for address in (84, 82, 80, 102))

        arm.torque_on_all()
        expected = (1010, 2, 7, 410000 // 269)
        assert bend1() == expected
        arm.set_arm_profile("compliant")
        assert bend1() == (400, 0, 360, 1486)
        arm.set_arm_profile("normal")
        assert bend1() == expected
        arm.set_arm_profile("compliant")
        arm.torque_off_all()
        arm.torque_on_all()
        assert bend1() == expected
    finally:
        arm.close()


@pytest.mark.parametrize("action", ["revoke", "timeout", "manual", "torque_off", "gap", "fault"])
def test_buffered_arm_cannot_resume_old_path(controller_library, action):
    arm, lib = make_arm(controller_library)
    runtime = RobotRuntime(mapping=SimMappingConfig(), hardware_config=HardwareConfig())
    runtime.hw = arm

    def send(seq, **payload):
        return runtime.apply(make_envelope("motion_command", "pilot-a", target_id="robot-a",
                                           payload=payload, seq=seq, lease_id="lease-a"))

    def append(index):
        return send(index+2, command="target", source="curobo", q=[-.09, .02*index, 0., 0.],
                    arm_stream=dict(id="test", index=index, count=20, period_us=10000))

    try:
        runtime.grant_lease("pilot-a", "lease-a")
        assert send(1, command="torque_on")[0]
        for i in range(6):
            assert append(i)[0]
        if action == "revoke":
            runtime.revoke_lease()
        elif action == "manual":
            arm.manual_q((-.06, -.5, 0., 0.))
        elif action == "torque_off":
            arm.torque_off_all()
        elif action == "fault":
            lib.fake_miss(2)
            wait_until(lambda: arm.snapshot().communication_hold)
            lib.fake_miss(0)
        elif action == "gap":
            assert not append(7)[0]
        else:
            wait_until(lambda: arm.stream_consumed() < 0)
        assert arm.stream_consumed() == -1
        writes = lib.fake_arm_writes()
        time.sleep(.08)
        assert lib.fake_arm_writes() == writes
        assert not append(8)[0]
        assert lib.fake_arm_writes() == writes
    finally:
        runtime.close()


@pytest.mark.parametrize("address,value", [(132, -2049), (132, 6145), (48, 3999), (52, 1)])
def test_wide_roll_preflight(controller_library, address, value):
    mapping = load_config(ROOT / "payload/config/robot/default.yaml").mapping
    arm, lib = make_arm(controller_library, mapping=mapping)
    try:
        lib.fake_register(2, address, value)
        with pytest.raises(RuntimeError, match="position outside|custom EEPROM limits"):
            arm.torque_on_all()
        assert lib.fake_enables() == 0
    finally:
        arm.close()
