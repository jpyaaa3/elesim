"""Protocol 2.0 integration through the real SDK and a Linux pseudo-terminal."""

import math
import os
import pty
import select
import statistics
import struct
import subprocess
import sys
import termios
import threading
import time
from pathlib import Path

import pytest

from elesim_protocol import SimMappingConfig
from elesim_robot.arm.dynamixel import NativeArm
from elesim_robot.config import HardwareConfig, SafetyConfig, load_config

NATIVE = Path(__file__).resolve().parents[4] / "payload/runtime/native/robot/native_arm"
HEADER = b"\xff\xff\xfd\x00"
MARK = HEADER[:3]


def crc_entry(value):
    value <<= 8
    for _ in range(8):
        value = ((value << 1) ^ (0x8005 if value & 0x8000 else 0)) & 65535
    return value


TABLE = tuple(map(crc_entry, range(256)))


def crc(data):
    value = 0
    for byte in data:
        value = ((value << 8) & 65535) ^ TABLE[(value >> 8) ^ byte]
    return struct.pack("<H", value)


def status(axis, data=b""):
    body = (b"\x55\x00" + data).replace(MARK, MARK + b"\xfd")
    frame = HEADER + struct.pack("<BH", axis, len(body) + 2) + body
    return frame + crc(frame)


class Bus(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.master, self.slave = pty.openpty()
        self.stop = threading.Event()
        self.reg = {i: bytearray(256) for i in range(1, 6)}
        self.scans = []
        self.goals = []
        self.goal_profiles = []
        self.profile_writes = []
        self.ignore_profile = None
        self.enabled = []
        self.delay_once = 0.0
        self.late_status = False
        self.drop = None
        self.error = None
        for i, r in self.reg.items():
            for addr, val in [(0, (1130, 1130, 1120, 1130, 1060)[i-1]), (38, 2047),
                              (48, 4095), (132, 3000 if i == 5 else 2048), (144, 121)]:
                struct.pack_into("<H", r, addr, val)
            r[7], r[8], r[11], r[146] = i, 3, 3, 38

    def write(self, axis, addr, data):
        if addr == 112:
            self.profile_writes.append((axis, int.from_bytes(data, "little")))
            if axis == self.ignore_profile:
                return
        r = self.reg[axis]
        r[addr:addr+len(data)] = data
        if addr == 64:
            self.enabled.append((axis, data[0]))
        if addr == 116 and r[64]:
            r[132:136] = data  # immediate encoder echo, no mechanical model

    def profiles(self):
        return tuple(struct.unpack_from("<II", r, 108) for r in self.reg.values())

    def respond(self, frame):
        assert frame[:4] == HEADER and crc(frame[:-2]) == frame[-2:]
        axis, op = frame[4], frame[7]
        args = frame[8:-2].replace(MARK + b"\xfd", MARK)
        if op == 1:
            return status(axis, self.reg[axis][:3])
        addr = struct.unpack_from("<H", args)[0]
        if op == 3:
            self.write(axis, addr, args[2:])
            if self.late_status and addr == 102:
                self.late_status = False
                return status(axis, self.reg[axis][64:147]) + status(axis)
            return status(axis)
        width = struct.unpack_from("<H", args, 2)[0]
        if op == 2:
            return status(axis, self.reg[axis][addr:addr+width])
        assert axis == 254
        if op == 0x83:
            assert (addr, width) == (116, 4)
            self.goal_profiles.append(self.profiles())
            self.goals.append((time.monotonic(), args[4:]))
            for start in range(4, len(args), 5):
                self.write(args[start], addr, args[start+1:start+5])
            return b""
        assert op == 0x82
        ids = args[4:]
        if addr == 64:
            assert width == 83 and ids == bytes(range(1, 6))
            self.scans.append(time.monotonic())
            if self.delay_once:
                time.sleep(self.delay_once)
                self.delay_once = 0.0
        else:
            assert (addr, width) == (132, 4)
        return b"".join(status(i, self.reg[i][addr:addr+width]) for i in ids
                        if addr != 64 or i != self.drop)

    def run(self):
        pending = bytearray()
        try:
            while not self.stop.is_set():
                if not select.select([self.master], [], [], .02)[0]:
                    continue
                pending.extend(os.read(self.master, 4096))
                while len(pending) >= 7:
                    size = 7 + struct.unpack_from("<H", pending, 5)[0]
                    if len(pending) < size:
                        break
                    reply = self.respond(bytes(pending[:size]))
                    del pending[:size]
                    # 8N1, 1 Mbps. PTYs themselves impose no wire delay.
                    time.sleep((size + len(reply)) * 10 / 1_000_000)
                    if reply:
                        assert os.write(self.master, reply) == len(reply)
        except Exception as exc:
            self.error = exc


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    path = tmp_path_factory.mktemp("native-pty") / "controller.so"
    subprocess.run([sys.executable, str(NATIVE / "build.py"), str(path)], check=True)
    return path


@pytest.fixture
def robot(library, request):
    bus = Bus()
    mapping = (load_config(NATIVE.parents[3] / "config/robot/default.yaml").mapping
               if getattr(request, "param", None) == "wide" else SimMappingConfig())
    arm = NativeArm(os.ttyname(bus.slave), hardware=HardwareConfig(claw_enabled=True),
                    mapping=mapping, safety=SafetyConfig(), library_path=library)
    bus.start()
    try:
        arm.open()
        assert termios.tcgetattr(bus.slave)[4:6] == [termios.B1000000] * 2
        arm.torque_on_all()
        assert [r[11] for r in bus.reg.values()] == [5, 5, 5, 5, 3]
        yield arm, bus
    finally:
        arm.close()
        bus.stop.set()
        bus.join(1)
        os.close(bus.master)
        os.close(bus.slave)
        if bus.error:
            raise bus.error


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(.005)


def check_period(name, stamps):
    periods = [(b-a)*1000 for a, b in zip(stamps, stamps[1:])]
    avg = statistics.mean(periods)
    p95 = statistics.quantiles(periods, n=100)[94]
    print(f"{name} n={len(periods)} mean={avg:.3f} p95={p95:.3f} max={max(periods):.3f} ms")
    assert 9 <= avg <= 11.5 and p95 <= 14


@pytest.mark.parametrize("profile", ["normal", "compliant"])
def test_manual(robot, profile):
    arm, bus = robot
    before = list(bus.enabled)
    normal = [(1200, 0, d, 1635) for d in (0, 0, 4, 2)]

    def tuning():
        return [tuple(struct.unpack_from("<H", bus.reg[i], a)[0] for a in (84, 82, 80, 102))
                for i in range(1, 5)]

    assert tuning() == normal
    if profile == "compliant":
        arm.set_arm_profile(profile)
        assert tuning() == [(110, 0, 8, 1486), (950, 0, 55, 1486),
                            (400, 0, 360, 1486), (100, 0, 90, 1486)]
    count = len(bus.goals)
    arm.manual_q((-.07, .2, -.1, .15))
    start = len(bus.scans)
    wait_for(lambda: len(bus.scans) >= start + 51)
    check_period(profile, bus.scans[start:])
    assert len(bus.goals) == count + 1
    assert bus.goals[-1][1][::5] == bytes(range(1, 5))
    assert arm.snapshot().valid
    if profile == "compliant":
        arm.set_arm_profile("normal")
        assert tuning() == normal
    assert bus.enabled == before and bus.reg[5][11] == 3


def test_automatic_normal_and_loss(robot):
    arm, bus = robot
    initial = len(bus.goals)
    arm.manual_q((-.07, -1.4, 0., 0.))
    wait_for(lambda: len(bus.goals) == initial + 1)
    # The synchronous measured hold at handoff precedes periodic slew.
    start = initial + 2
    arm.command_q((-.07, 1.4, 0., 0.))
    # Feed changing targets independently of the native clock while Roll slews.
    origin = time.monotonic()
    for step in range(1, 71):
        time.sleep(max(0., origin + step * .010 - time.monotonic()))
        arm.command_q((-.07 + step * .0002, 1.4, 0., 0.))
    wait_for(lambda: len(bus.goals) >= start + 81)
    goals = bus.goals[start:start+81]
    assert all(all(v == 0 for _, v in row[:4]) for row in bus.goal_profiles[start:start+81])
    check_period("auto goals", [t for t, _ in goals])
    roll = [struct.unpack_from("<I", data, 6)[0] for _, data in goals]
    assert all(a < b for a, b in zip(roll, roll[1:]))
    assert goals[0][1][1:5] != goals[-1][1][1:5]
    bus.drop = 2
    wait_for(lambda: arm.snapshot().communication_hold)
    bus.drop = None
    wait_for(lambda: all(v is True for v in arm.snapshot().torque_by_id.values()))
    count = len(bus.goals)
    time.sleep(.12)
    assert arm.snapshot().communication_hold and len(bus.goals) == count


@pytest.mark.parametrize("fault", ["overcurrent", "hardware"])
def test_physical_fault_precedes_missing_feedback(robot, fault):
    arm, bus = robot
    if fault == "overcurrent":
        struct.pack_into("<h", bus.reg[4], 126, -1636)
    else:
        bus.reg[4][70] = 4
    bus.drop = 2
    wait_for(lambda: bool(arm.snapshot().fault))
    state = arm.snapshot()
    assert not state.communication_hold and not state.torque_enabled
    assert all(r[64] == 0 for r in bus.reg.values())


def test_late_reply_skips_slots_without_catch_up(robot, capfd):
    arm, bus = robot
    arm.command_q((-.07, 1.4, 0., 0.))
    wait_for(lambda: len(bus.goals) >= 5)
    bus.delay_once = .016
    wait_for(lambda: len(bus.goals) >= 18)
    stamps, packets = zip(*bus.goals)
    intervals = [b-a for a, b in zip(stamps, stamps[1:])]
    late = max(range(len(intervals)), key=intervals.__getitem__)
    assert intervals[late] >= .020
    assert min(intervals[late+1:]) >= .004
    roll = [struct.unpack_from("<I", packet, 6)[0] for packet in packets]
    assert max(b-a for a, b in zip(roll, roll[1:])) <= math.ceil(299.532 * .010 * 4095 / 360)
    wait_for(lambda: "skipped_slots=" in capfd.readouterr().err)


def test_delayed_scan_cannot_acknowledge_live_write(robot):
    arm, bus = robot
    bus.late_status = True
    with pytest.raises(RuntimeError):
        arm.set_arm_profile("compliant")
    assert arm.snapshot().communication_hold


@pytest.mark.parametrize("exit_mode", ["manual", "finish", "hold", "timeout", "compliant", "custom"])
def test_stream_profile_handoff(robot, exit_mode):
    arm, bus = robot
    before = bus.profiles()
    assert before[:4] == ((10, 218), (10, 218), (6, 122), (6, 218))
    step = tuple((a, 0) for a, _ in before[:4]) + before[4:]
    enabled = list(bus.enabled)
    bus.profile_writes.clear()
    arm.manual_q((-.09, 0., 0., 0.))
    wait_for(lambda: len(bus.goals) == 1)
    assert bus.goal_profiles[-1] == before
    for i in range(3):
        arm.enqueue_q((-.09, .005*(i+1), 0., 0.), index=i,
                      count=3 if exit_mode == "finish" else 10, period_us=10000)
    wait_for(lambda: arm.stream_consumed() == 3)
    # Sync Write returns before the PTY reader necessarily decodes the packet.
    wait_for(lambda: len(bus.goal_profiles) == 5)
    assert bus.goal_profiles[1] == before  # measured handoff
    assert bus.goal_profiles[2:] == [step]*3
    if exit_mode == "hold":
        arm.safe_hold_arm()
    elif exit_mode == "timeout":
        wait_for(lambda: arm.stream_consumed() == -1)
    elif exit_mode == "compliant":
        arm.set_arm_profile("compliant")
    elif exit_mode == "custom":
        arm.set_motor_tuning(2, goal_current_ma=3800)
    if exit_mode != "manual":
        assert bus.profiles() == before
    arm.manual_q((-.07, -.3, 0., 0.))
    wait_for(lambda: bus.goal_profiles[-1] == before)
    assert arm.stream_consumed() == -1
    assert bus.profile_writes == ([(i, 0) for i in range(1, 5)] +
                                  [(i, before[i-1][1]) for i in range(1, 5)])
    if exit_mode in ("compliant", "custom"):
        arm.command_q((-.07, .3, 0., 0.))
        assert bus.profiles() == before
    assert bus.enabled == enabled


@pytest.mark.parametrize("restore", [False, True])
def test_profile_mismatch_blocks_goal(robot, restore):
    arm, bus = robot
    if restore:
        arm.enqueue_q((-.09, 0., 0., 0.), index=0, count=10, period_us=10000)
    bus.ignore_profile = 3
    with pytest.raises(RuntimeError, match="profile readback mismatch ID 3"):
        (arm.manual_q if restore else arm.command_q)((-.07, -.9, 0., 0.))
    assert arm.snapshot().communication_hold
    assert arm.stream_consumed() == -1
    time.sleep(.05)
    assert not bus.goals


@pytest.mark.parametrize("robot", ["wide"], indirect=True)
def test_signed_roll(robot):
    from types import SimpleNamespace
    from elesim_robot.runtime import RobotRuntime

    arm, bus = robot
    mapping = load_config(NATIVE.parents[3] / "config/robot/default.yaml").mapping
    runtime = SimpleNamespace(hw=arm, mapping=mapping)
    for roll, expected in [(-math.pi, -2048), (-math.pi/2, 0), (0., 2048),
                           (math.pi/2, 4096), (math.pi, 6144)]:
        arm.manual_q((-.07, roll, 0., 0.))
        wait_for(lambda: arm.snapshot().ticks[2] == expected)
        assert struct.unpack_from("<i", bus.reg[2], 116)[0] == expected
        feedback = RobotRuntime._arm_snapshot_from_native(runtime, arm.snapshot())
        assert feedback.q.roll_rad == pytest.approx(roll)
        arm.safe_hold_arm()
        assert struct.unpack_from("<i", bus.reg[2], 116)[0] == expected
        arm.set_arm_profile("compliant")
        arm.set_arm_profile("normal")
        arm.torque_off_all()
        arm.torque_on_all()
        assert struct.unpack_from("<i", bus.reg[2], 116)[0] == expected
    with pytest.raises(RuntimeError):
        arm.manual_q((-.07, math.pi + .01, 0., 0.))


@pytest.mark.parametrize("robot", ["wide"], indirect=True)
def test_inverted_bend_roundtrip(robot):
    from types import SimpleNamespace
    from elesim_protocol import ControlU, control_u_to_sim_q, sim_q_to_control_u
    from elesim_robot.runtime import RobotRuntime

    arm, bus = robot
    cfg = load_config(NATIVE.parents[3] / "config/robot/default.yaml")
    assert cfg.arm.motor_direction == (1, 1, -1, 1)
    runtime = SimpleNamespace(hw=arm, mapping=cfg.mapping)
    for profile, s1, s2 in [("normal", 10, 10), ("compliant", 45, 270), ("normal", 46, 269)]:
        arm.set_arm_profile(profile)
        q = control_u_to_sim_q(ControlU(240, 180, s1, s2), cfg.mapping)
        target = (q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad)
        if s1 == 46:
            arm.enqueue_q(target, index=0, count=1, period_us=10000)
            wait_for(lambda: arm.stream_consumed() == 1)
        else:
            arm.manual_q(target)
        expected = [round((360-v)*4095/360) for v in (s1, s2)]
        wait_for(lambda: [arm.snapshot().ticks[i] for i in (3, 4)] == expected)
        assert [struct.unpack_from("<i", bus.reg[i], 116)[0] for i in (3, 4)] == expected
        measured = RobotRuntime._arm_snapshot_from_native(runtime, arm.snapshot())
        u = sim_q_to_control_u(measured.q, cfg.mapping)
        assert (u.u_s1, u.u_s2) == pytest.approx((s1, s2), abs=.045)
        assert u.u_roll == pytest.approx(180)
