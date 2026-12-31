"""Small, CPU-only checks of the fixed-body trial's inputs and command path."""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation
from workbench.research.experiments.slam import scan_policy as scan
from workbench.tests.system import measure_slam_scan as trial


class _Wrist:
    digest = "trial"

    def __call__(self, q):
        pose = np.eye(4)
        pose[0, 3] = q[1]
        return pose


def _guard(reason=None):
    return Mock(wrist=_Wrist(), reject=Mock(return_value=reason))


def _frame():
    x, y = np.mgrid[-4:5, -4:5].reshape(2, -1) * .08
    laser = np.column_stack([x, y, np.full_like(x, 1.5)])
    left = np.zeros((*scan.SHAPE, 3), np.uint8)
    right = left.copy()
    right[:, ::2] = 255
    measured = scan.HOME + [0., -.012, 0., 0.]
    return Observation(0, 1., measured, left, scan.K, np.ones(scan.SHAPE, np.float32),
                       right, laser, right_K=scan.K)


def test_reference_stops_are_distinct_and_reserve_time_for_return(monkeypatch):
    guard = _guard()
    path, stops = trial._reference(guard)
    assert len(stops) == len(set(map(tuple, path[stops]))) == 3
    assert len(path) == trial._COUNT and (len(path)-1)/scan.HZ == 7.5
    np.testing.assert_array_equal(path[0], scan.HOME)
    np.testing.assert_array_equal(path[-1], scan.HOME)
    assert np.all(abs(np.diff(path, axis=0))*scan.HZ <= scan.RATES + 1e-9)
    scripted = [scan._script(name, trial._COUNT, guard, scale=trial._SCALE)
                for name in ("fixed", "manual_proxy", "sweep")]
    training = np.vstack([*scripted, np.stack(list(scan._views(trial._SCALE)))])
    for i in stops:
        np.testing.assert_array_equal(path[i-1], path[i])  # settled pose only
        assert not np.any(np.all(np.isclose(training, path[i], rtol=0., atol=1e-9), axis=1))
    monkeypatch.setattr(trial, "_COUNT", stops[-1]+1)
    with pytest.raises(ValueError, match="reference exceeds trial"):
        trial._reference(guard)


def test_interval_at_servo_rate_rejects_speed_and_uncertified_segments():
    start = scan.HOME.copy()
    goal = start + .9 * scan.RATES / scan.HZ
    guard = _guard()
    commands = trial._interval(guard, start, goal)
    assert len(commands) * .01 == 1 / scan.HZ
    np.testing.assert_array_equal(commands[-1], goal)
    speed = np.diff(np.vstack((start, commands)), axis=0) / .01
    np.testing.assert_allclose(speed, np.broadcast_to(.9 * scan.RATES, speed.shape))
    with pytest.raises(ValueError, match="command speed"):
        trial._interval(guard, start, start + 1.01 * scan.RATES / scan.HZ)
    blocked = _guard("outside_clear_workspace")
    with pytest.raises(ValueError, match="command: outside_clear_workspace"):
        trial._interval(blocked, start, goal)
    with pytest.raises(ValueError, match="uncertified reference: outside_clear_workspace"):
        trial._reference(blocked)


def test_active_registers_measured_pose_but_returns_from_commanded_pose(monkeypatch):
    frame = trial.select(_frame(), "lidar")
    goal = scan.HOME + [0., .024, 0., 0.]
    monkeypatch.setattr(scan, "_views", lambda scale: [goal])
    outbound = scan._leg(scan.HOME, goal)
    plan = outbound + scan._leg(goal, scan.HOME)
    # The sagging measurement would exhaust the return budget if used as the
    # command start. It must nevertheless supply the camera extrinsics.
    assert len(scan._leg(frame.q, goal)) > len(outbound)
    guard = _guard()
    active = scan.Active(guard, "lidar", lidar_mount=np.eye(4), icp_points=3072)
    first = active.next(frame, len(plan), command=scan.HOME)
    np.testing.assert_array_equal(active.map.tracker.last.mount, guard.wrist(frame.q))
    np.testing.assert_array_equal(first, plan[0])
    assert active.log[0]["action"] == "view"
    # Isolate the command queue from ICP after the real initial observation.
    monkeypatch.setattr(active.map, "observe", Mock())
    commands = [scan.HOME, first]
    for i in range(1, len(plan)+1):
        measured = commands[-1] + (frame.q - scan.HOME)
        sample = replace(frame, seq=i, stamp=1+i/scan.HZ, q=measured)
        commands.append(active.next(sample, max(1, len(plan)-i), command=commands[-1]))
    np.testing.assert_array_equal(commands[1:], [*plan, scan.HOME])
    assert active.done and not active.pending
    assert np.all(abs(np.diff(commands, axis=0))*scan.HZ <= scan.RATES + 1e-9)


def test_lidar_active_sees_left_detail_and_real_mount_without_depth_or_right():
    raw = _frame()
    laser_mount = np.eye(4)
    laser_mount[0, 3] = .05
    for left, detailed in ((raw.bgr, False), (raw.right_bgr, True)):
        frame = trial.select(replace(raw, bgr=left), "lidar")
        assert frame.bgr is left and frame.lidar is raw.lidar
        assert frame.depth_m is frame.right_bgr is frame.right_K is None
        active = scan.Active(_guard(), "lidar", lidar_mount=laser_mount, icp_points=3072)
        active.map.observe(frame)
        tracker = active.map.tracker
        np.testing.assert_array_equal(tracker.G, laser_mount)
        assert tracker.last.icp_points == 3072 and tracker.last.depth is None
        assert active.map.points
        assert active.map.colored == (set(active.map.points) if detailed else set())
    assert raw.right_bgr is not None and raw.depth_m is not None
