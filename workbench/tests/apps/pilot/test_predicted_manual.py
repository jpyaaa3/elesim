"""Robot operator clearance kernel, without a ROS, GPU or physical arm dependency."""
from pathlib import Path
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_protocol import SimMappingConfig
from elesim_pilot.robot.arm.manual_collision import ArmClearanceViolation, ManualArmCollision
from elesim_pilot.robot.arm.predicted_manual import ManualBudgetExceeded, PredictedManualCollision, ServoProfile

MODEL = Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini'
BODY = np.eye(4)
BODY[:3, 3] = [.315, 0, .087]
WORLD = BODY.copy()
WORLD[2, 3] += .30
HOME = np.array([-.12, 0., -np.deg2rad(34), np.deg2rad(34)])
EXTEND = np.array([-.01, 0., 0., 0.])


@pytest.fixture(scope='module')
def guards(manual_library):
    old = ManualArmCollision(MODEL)
    return old, PredictedManualCollision(old, ServoProfile(SimMappingConfig()), manual_library)


def test_profile_acceleration_cruise_and_independent_stops():
    profile = ServoProfile(SimMappingConfig())
    assert profile.speed == pytest.approx([.149766, *np.radians([149.766, 33.5256, 59.9064])])
    start = np.array([-.12, -1.5, -.5, 0.])
    end = np.array([-.119, 1.5, .5, 0.])
    t, q = profile.checkpoints(start, end)
    assert len(t) <= 25
    assert np.allclose(q[0], start) and np.allclose(q[-1], end)
    assert np.all(np.diff(q, axis=0) >= -1e-12)
    assert np.all(q[:, 3] == 0)
    assert np.any((q[:, 0] == end[0]) & (q[:, 1] < end[1]))
    assert q[1, 1] == pytest.approx(start[1] + .5*profile.accel[1]*t[1]**2)
    assert np.max(np.diff(q[:, 2])/np.diff(t)) == pytest.approx(profile.speed[2])


@pytest.mark.parametrize('start,end', [(HOME, EXTEND), (EXTEND, HOME)])
def test_prediction_avoids_unrelated_axis_combinations(guards, start, end):
    old, new = guards
    with pytest.raises(ArmClearanceViolation, match='Go2 body'):
        old.require_path(start, end, WORLD, BODY)
    assert new.require_path(start, end, WORLD, BODY) > 0
    for q in new.profile.checkpoints(start, end)[1]:
        old.require_path(q, q, WORLD, BODY)


def test_timing_changes_can_change_home_clearance(guards, manual_library):
    # Sensitivity check only. A delayed Bend1 can enter a body margin even
    # though the same endpoints are clear with the installed nominal profile.
    old, _ = guards
    slow = ServoProfile(SimMappingConfig(), velocity=(218, 218, 1, 218))
    checker = PredictedManualCollision(old, slow, manual_library)
    with pytest.raises(ArmClearanceViolation, match='Go2 body'):
        checker.require_path(EXTEND, HOME, WORLD, BODY)


@pytest.mark.parametrize('linear,b1,b2,reason', [
    (-.001, .18, .056, 'floor'), (-.019815, .381637, -.474031, 'Go2 body'),
])
def test_safe_endpoints_do_not_hide_intermediate_collision(guards, linear, b1, b2, reason):
    _, new = guards
    a, b = [linear, -1.49, b1, b2], [linear, 1.49, b1, b2]
    for q in (a, b):
        new.require_path(q, q, WORLD, BODY)
    with pytest.raises(ArmClearanceViolation, match=reason):
        new.require_path(a, b, WORLD, BODY)


def test_budget_and_invalid_geometry_fail_closed(guards):
    _, new = guards
    with pytest.raises(ManualBudgetExceeded):
        new.require_path(HOME, EXTEND, WORLD, BODY, deadline=time.monotonic()-1)
    with pytest.raises(ValueError, match='frame'):
        new.require_path(HOME, EXTEND, WORLD*np.nan, BODY)
    with pytest.raises(ValueError, match='joint'):
        new.require_path(HOME, [0., np.nan, 0., 0.], WORLD, BODY)
    with pytest.raises(ArmClearanceViolation, match='self-collision'):
        q = [-.12, 0., -.59, -.59]
        new.require_path(q, q, WORLD)


def test_native_point_results_match_original_in_tilted_frames(guards):
    old, new = guards
    rng = np.random.default_rng(310)
    bounds = old.bounds
    outcomes = set()
    for _ in range(128):
        q = rng.uniform(bounds[:, 0], bounds[:, 1])
        world = np.eye(4)
        world[:3, :3] = Rotation.from_rotvec(rng.uniform(-.25, .25, 3)).as_matrix()
        world[2, 3] = .3
        world = world @ BODY
        def passes(checker):
            try:
                checker.require_path(q, q, world, BODY)
                return True
            except ArmClearanceViolation:
                return False
        result = passes(old)
        outcomes.add(result)
        assert result == passes(new)
    assert outcomes == {False, True}


@pytest.mark.parametrize('linear,b1,b2,reason', [
    (-.001, .18, .056, 'floor'), (-.019815, .381637, -.474031, 'Go2 body'),
])
@pytest.mark.parametrize('sign', [-1, 1])
def test_slider_clips_at_first_obstacle_and_allows_return(guards, linear, b1, b2, reason, sign):
    _, guard = guards
    start = np.array([linear, -sign*1.49, b1, b2])
    goal = start.copy()
    goal[1] *= -1
    mask = [False, True, False, False]
    # Both endpoints are clear. The full path policy for buttons must reject.
    with pytest.raises(ArmClearanceViolation, match=reason):
        guard.require_path(start, goal, WORLD, BODY)
    limited = guard.slider_target(start, goal, WORLD, BODY, mask, deadline=time.monotonic()+.1)
    assert -1.49 < sign*limited[1] < 0.
    assert np.array_equal(limited[[0, 2, 3]], start[[0, 2, 3]])
    guard.require_path(start, limited, WORLD, BODY)
    farther = limited.copy()
    farther[1] += sign*.01
    with pytest.raises(ArmClearanceViolation):
        guard.require_path(start, farther, WORLD, BODY)
    assert guard.slider_target(limited, start, WORLD, BODY, mask) == pytest.approx(start)


def test_slider_keeps_untouched_targets_and_respects_shared_timeout(guards):
    _, guard = guards
    start = np.array([-.001, -1.49, .18, .056])
    goal = np.array([-.002, 1.49, .18, .056])
    mask = [False, True, False, False]
    with pytest.raises(ManualBudgetExceeded):
        guard.slider_target(start, goal, WORLD, BODY, mask, deadline=time.monotonic()-1)
    limited = guard.slider_target(start, goal, WORLD, BODY, mask, deadline=time.monotonic()+.1)
    assert limited[0] == goal[0]
    assert start[1] < limited[1] < goal[1]
    guard.require_path(start, limited, WORLD, BODY)
    with pytest.raises(ArmClearanceViolation):
        guard.slider_target(start, goal, WORLD, BODY, [False]*4)


def test_moving_reversal_checks_braking_before_return(guards):
    _, guard = guards
    start = np.array([-.001, -.60, .18, .056])
    goal = np.array([-.001, -1.49, .18, .056])
    v = np.array([0., .65, 0., 0.])
    times, points = guard.profile.checkpoints(start, goal, v)
    assert np.all(np.diff(times) > 0)
    assert points[:, 1].max() == pytest.approx(start[1]+v[1]**2/(2*guard.profile.accel[1]))
    assert points[-1] == pytest.approx(goal)
    guard.require_path(start, goal, WORLD, BODY)
    with pytest.raises(ArmClearanceViolation, match='floor'):
        guard.require_path(start, goal, WORLD, BODY, velocity=v)
    with pytest.raises(ArmClearanceViolation):
        guard.slider_target(start, goal, WORLD, BODY, [0, 1, 0, 0], velocity=v,
                            deadline=time.monotonic()+.1)


def test_moving_joint_can_pass_close_goal_then_return(guards):
    _, guard = guards
    goal = EXTEND.copy()
    goal[1] = .01
    v = np.array([0., .5, 0., 0.])
    t, q = guard.profile.checkpoints(EXTEND, goal, v)
    assert q[1, 1] == pytest.approx(.5*t[1]-.5*guard.profile.accel[1]*t[1]**2)
    assert q[:, 1].max() > goal[1]
    assert q[-1] == pytest.approx(goal)
    with pytest.raises(ValueError, match='braking'):
        guard.require_path(EXTEND, goal, WORLD, BODY, velocity=[.1, 0., 0., 0.])
