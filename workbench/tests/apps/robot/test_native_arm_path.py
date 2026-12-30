"""Full-path staging and execution through the NativeArm ABI and PTY."""

import struct
import time

import pytest

from .test_native_pty import check_period, library, robot, wait_for


def path(n):
    return [(-.09, .004 * (i + 1), 0., 0.) for i in range(n)]


def load(arm, n=80):
    arm.load_path(path(n), offset=0, count=n, period_us=10000)


def test_full_path_is_inert_until_complete_and_started(robot):
    arm, bus = robot
    before, torque = bus.profiles(), list(bus.enabled)
    points = path(136)
    arm.load_path(points[:128], offset=0, count=136, period_us=10000)
    with pytest.raises(RuntimeError, match="complete"):
        arm.start_path()
    with pytest.raises(RuntimeError, match="sequence"):
        arm.load_path(points[-1:], offset=135, count=136, period_us=10000)
    arm.load_path(points[128:], offset=128, count=136, period_us=10000)
    time.sleep(.18)  # No running deadman until the explicit start.
    assert arm.stream_consumed() == 0
    assert not bus.goals and bus.profiles() == before
    arm.start_path()
    with pytest.raises(RuntimeError, match="complete"):
        arm.start_path()
    deadline = time.monotonic() + 3
    while arm.stream_consumed() != len(points):
        assert time.monotonic() < deadline
        arm.keepalive_path()
        time.sleep(.025)
    arm.keepalive_path()  # Completion crossed the last keepalive.
    assert bus.profiles() == before and bus.enabled == torque
    roll = [struct.unpack_from("<I", row, 6)[0] for _, row in bus.goals]
    assert len(roll) == len(points) and all(a < b for a, b in zip(roll, roll[1:]))
    check_period("prepared", [t for t, _ in bus.goals])
    assert all(all(v == 0 for _, v in row[:4]) for row in bus.goal_profiles)
    with pytest.raises(RuntimeError, match="complete"):
        arm.start_path()


def test_reject_bad_final_chunk_without_motion(robot):
    arm, bus = robot
    before = bus.profiles()
    arm.load_path(path(2), offset=0, count=4, period_us=10000)
    with pytest.raises(RuntimeError, match="bounds"):
        arm.load_path([path(3)[-1], (0., 0., 0., float("nan"))],
                      offset=2, count=4, period_us=10000)
    assert arm.stream_consumed() == -1
    with pytest.raises(RuntimeError, match="complete"):
        arm.start_path()
    assert not bus.goals and bus.profiles() == before
    with pytest.raises(ValueError):
        arm.load_path(path(129), offset=0, count=129, period_us=10000)
    with pytest.raises(ValueError):
        arm.load_path(path(1), offset=0, count=2**32+1, period_us=10000)
    arm.set_arm_profile("compliant")
    with pytest.raises(RuntimeError, match="normal torque"):
        load(arm)


@pytest.mark.parametrize("action", ["discard", "manual", "hold", "off"])
@pytest.mark.parametrize("started", [False, True])
def test_path_cannot_resume_after_handoff(robot, action, started):
    arm, bus = robot
    before = bus.profiles()
    load(arm)
    if started:
        arm.start_path()
        wait_for(lambda: 2 <= arm.stream_consumed() < 80)
    if action == "discard":
        arm.discard_path()
        if not started:
            assert not bus.goals
    elif action == "manual":
        arm.manual_q((-.08, -.25, 0., 0.))
        wait_for(lambda: bus.goal_profiles and bus.goal_profiles[-1] == before)
        assert struct.unpack_from("<I", bus.goals[-1][1], 6)[0] < 2048
    elif action == "hold":
        arm.safe_hold_arm()
    else:
        arm.torque_off_all()
        arm.torque_on_all()
    assert arm.stream_consumed() == -1
    assert bus.profiles() == before
    time.sleep(.02)
    writes = list(bus.goals)
    arm.discard_path()  # A late discard must not supersede manual.
    with pytest.raises(RuntimeError):
        arm.keepalive_path()
    with pytest.raises(RuntimeError):
        arm.start_path()
    time.sleep(.05)
    assert bus.goals == writes


def test_started_path_watchdog(robot):
    arm, bus = robot
    before = bus.profiles()
    load(arm)
    arm.start_path()
    wait_for(lambda: arm.stream_consumed() < 0)
    assert 1 < len(bus.goals) < 30
    assert bus.profiles() == before
    with pytest.raises(RuntimeError):
        arm.keepalive_path()
    assert not arm.snapshot().fault


def test_tracking_pause_and_hold_use_latest_measured_joints(robot):
    arm, bus = robot
    before = bus.profiles()
    # A candidate 0.11 rad ahead pauses at the 90% threshold. No motion
    # should be issued until the measured angle gets closer.
    arm.load_path([(-.09, 0., 0., 0.)] + [(-.09, .11, 0., 0.)] * 60,
                  offset=0, count=61, period_us=10000)
    arm.start_path()
    wait_for(lambda: arm.stream_consumed() == 1)
    time.sleep(.035)
    assert arm.stream_consumed() == 1
    arm.keepalive_path()
    struct.pack_into("<I", bus.reg[2], 132, 2090)
    # Wait for the next unchanged sample. The preceding Sync Write can still
    # be buffered in the PTY when native consumption first reaches two.
    wait_for(lambda: arm.stream_consumed() >= 3)
    arm.keepalive_path()
    # External displacement past the hard limit cancels the remaining path.
    struct.pack_into("<I", bus.reg[2], 132, 1600)
    wait_for(lambda: arm.stream_consumed() < 0)
    assert bus.profiles() == before
    assert struct.unpack_from("<I", bus.reg[2], 116)[0] == 1600
    assert not arm.snapshot().fault
