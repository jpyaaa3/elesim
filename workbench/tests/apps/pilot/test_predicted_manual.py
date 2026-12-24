"""Robot operator clearance kernel, without a ROS, GPU or physical arm dependency."""
import json
from pathlib import Path
import time

import numpy as np
import pytest
import yaml

from elesim_pilot.config import load_app_config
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


@pytest.mark.parametrize("mode", ["pc", "jetson"])
def test_shipped_manual_prediction_matches_robot_and_planner(mode):
    config = MODEL.parents[3] / "config"
    bundle = load_app_config(config / "pilot/config.yaml", mode=mode)
    hw = bundle.hardware_config
    robot = yaml.safe_load((config / "robot/default.yaml").read_text())["arm"]
    for axis in ("linear", "roll", "seg1", "seg2", "claw"):
        for key in ("profile_vel_", "profile_acc_"):
            field = key + axis
            assert getattr(hw, field) == robot.get(field, 5 if field == "profile_acc_claw" else None)
    profile = ServoProfile(bundle.mapping_config, hw.arm_velocity, hw.arm_acceleration)
    model = json.loads((MODEL / "metadata.json").read_text())
    assert profile.speed == pytest.approx(model["max_velocity"])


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
    start = [-.03745464, .566185, .07024727, .23791968]
    guards[1].require_path(start, HOME, WORLD, BODY)
    with pytest.raises(ArmClearanceViolation, match='elesim_go2'):
        checker.require_path(start, HOME, WORLD, BODY)


@pytest.mark.parametrize('linear,b1,b2,reason', [
    (-.001, .24, .1, 'floor'), (-.039, .405, -.545, 'elesim_go2'),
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
    with pytest.raises(ArmClearanceViolation, match='housing'):
        q = [-.12, 0., -.59, -.59]
        new.require_path(q, q, WORLD, BODY)


def test_native_point_results_match_mounted_geometry_in_tilted_frames(mounted):
    import json
    import yaml
    from scipy.spatial.distance import cdist
    from elesim_pilot.robot.arm.go2_world import (
        BODY_NAMES, FLOOR, apply_mounted_geometry, body_world, floor_world, plate_floor_gap,
    )

    kin = yaml.safe_load((MODEL/'robot.yml').read_text())['robot_cfg']['kinematics']
    apply_mounted_geometry(kin, json.loads((MODEL/'metadata.json').read_text())['mounted_collision'])
    compared = set()

    def check_report(q, world, body):
        report = mounted.diagnostic
        link, obstacle = report['pair'].split(' / ')
        if link == 'plate' or obstacle not in (*BODY_NAMES, 'floor'):
            return
        # Read the planner inputs independently of the native packed geometry.
        floor = obstacle == 'floor'
        box = (floor_world({}, world)['cuboid'][FLOOR] if floor
               else body_world(body)['cuboid'][obstacle])
        pose = np.array(box['pose'])
        axes = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        rows = kin['collision_spheres'][link]
        centers = np.array([s['center'] for s in rows], float)
        radii = np.array([s['radius'] for s in rows])
        if link.startswith('gripper_claw'):
            # Match the manual guard's eight swept slices in sphere-major order.
            centers = np.repeat(centers, 8, axis=0)
            midpoint = -.01 if link.endswith('left') else .01
            centers[:, 2] += midpoint + np.tile(np.linspace(-.00875, .00875, 8), len(rows))
            radii = np.repeat(radii+.00125, 8)
        fk = mounted.arm.link_poses(q)[link]
        local = (centers @ fk[:3, :3].T + fk[:3, 3] - pose[:3]) @ axes
        half = np.array(box['dims'])/2
        distance = (local[:, 2]-half[2] if floor else
                    np.linalg.norm(np.maximum(abs(local)-half, 0), axis=1))
        gaps = distance-radii
        assert report['margin_mm'] == 15
        assert report['gap_mm'] == pytest.approx(1000*gaps[gaps <= .015][0], abs=1e-6)
        compared.add('floor' if floor else 'body')

    def separated(q, world, body):
        poses = mounted.arm.link_poses(q)
        boxes = mounted.boxes.reshape(-1, 2, 3)
        if plate_floor_gap(boxes[3:], world) <= .015:
            return False
        centers, radii = {}, {}
        for i, name in enumerate(mounted.arm.names[1:], 1):
            first, count = mounted.links[i, 19:21].astype(int)
            rows = mounted.spheres[first:first+count]
            p, r = rows[:, :3], rows[:, 3]
            if name.startswith('gripper_claw'):
                p = np.vstack([p + [0, 0, dz] for dz in np.linspace(-.00875, .00875, 8)])
                r = np.tile(r-.00875, 8)
            xyz = p @ poses[name][:3, :3].T + poses[name][:3, 3]
            centers[name], radii[name] = xyz, r
            if np.min(xyz @ world[2, :3]+world[2, 3]-r) <= .015:
                return False
            for h, (lo, hi) in enumerate(boxes):
                if name == 'housing' and h >= 3:
                    continue
                x = xyz @ body[:3, :3].T + body[:3, 3] if h < 3 else xyz
                if np.min(np.linalg.norm(x-np.clip(x, lo, hi), axis=1)-r) <= (.015 if h < 3 else .002):
                    return False
        for a, b in mounted.arm.pairs:
            if a != 'plate' and np.min(cdist(centers[a], centers[b])-radii[a][:, None]-radii[b]) <= .002:
                return False
        return True

    rng = np.random.default_rng(310)
    outcomes = set()
    for _ in range(128):
        q = rng.uniform(*mounted.arm.bounds.T)
        world = np.eye(4)
        world[:3, :3] = Rotation.from_rotvec(rng.uniform(-.25, .25, 3)).as_matrix()
        world[2, 3] = rng.uniform(.22, .39)
        body = BODY.copy()
        body[:3, :3] = Rotation.from_rotvec(rng.uniform(-.18, .18, 3)).as_matrix()
        body[:3, 3] += rng.uniform(-.025, .025, 3)
        world = world @ body
        expected = separated(q, world, body)
        outcomes.add(expected)
        try:
            mounted.require_path(q, q, world, body)
        except ArmClearanceViolation:
            assert not expected
            check_report(q, world, body)
        else:
            assert expected
    assert outcomes == {False, True}
    assert compared == {'body', 'floor'}


@pytest.mark.parametrize('linear,b1,b2,reason', [
    (-.001, .24, .1, 'floor'), (-.039, .405, -.545, 'elesim_go2'),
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
    start = np.array([-.001, -1.49, .24, .1])
    goal = np.array([-.002, 1.49, .24, .1])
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
    start = np.array([-.001, -.60, .24, .1])
    goal = np.array([-.001, -1.49, .24, .1])
    v = np.array([0., 1.5, 0., 0.])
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


@pytest.fixture(scope='module')
def mounted(guards):
    return guards[1]


def test_mounted_geometry_and_exclusions(mounted):
    import json

    assert mounted.spheres.shape == (866, 4)
    profile = json.loads((MODEL/'metadata.json').read_text())['mounted_collision']
    np.testing.assert_allclose(mounted.boxes[3:], np.reshape(profile['plate_boxes_m'], (2, 6)))
    assert mounted.links[0, 20] == 0
    for name, count in [('housing', 414), ('node0', 24), ('gripper_claw_left', 98), ('gripper_claw_right', 98)]:
        first, length = mounted.links[mounted.arm.names.index(name), 19:21].astype(int)
        assert length == count
        rows = np.array(profile['spheres_m'][name])
        if name.startswith('gripper_claw'):
            rows[:, 2] += -.01 if name.endswith('left') else .01
            rows[:, 3] += .01
        np.testing.assert_allclose(mounted.spheres[first:first+length], rows)
    assert np.array_equal(mounted.pairs[:, :2], [(mounted.arm.names.index(a), mounted.arm.names.index(b))
                              for a, b in mounted.arm.pairs if a != "plate"])
    np.testing.assert_allclose(mounted.arm.uncertainty, [.001, .015, .015, .015])
    for start, end in [(HOME, EXTEND), (EXTEND, HOME)]:
        mounted.require_path(start, end, WORLD, BODY)
    with pytest.raises(ValueError, match='Go2'):
        mounted.require_path(HOME, HOME, WORLD)
    with pytest.raises(ManualBudgetExceeded):
        mounted.require_path(HOME, HOME, WORLD, BODY, deadline=time.monotonic()-1)


@pytest.mark.parametrize('q', [
    [-.01, 0., .18, .056], [-.039, 0., .37, -.545], [-.10, .1, -.396, -.396],
])
def test_no_tracking_allowance_in_manual_model(mounted, guards, q):
    assert np.all(mounted.pairs[:, 2] == .002)
    assert mounted.margin == .015
    mounted.require_path(q, q, WORLD, BODY)
    assert mounted.diagnostic['state'] == 'CLEAR'
    # The shared Sim and planning model retains its original uncertainty.
    assert np.any(guards[0].geometry._tracking_margin > 0)
    assert np.any(guards[0].geometry.arm.required_gap > .002)


def test_mounted_basic_margin_blocks_even_when_exiting(mounted):
    goal = [-.039, 0., .34, -.545]
    for angle in (.38, .405):
        unsafe = [-.039, 0., angle, -.545]
        with pytest.raises(ArmClearanceViolation, match='MARGIN'):
            mounted.slider_target(unsafe, goal, WORLD, BODY, [0, 0, 1, 0])
        report = mounted.diagnostic
        assert 0 < report['gap_mm'] <= report['margin_mm'] == 15
        assert report['reserve_mm'] == pytest.approx(report['gap_mm']-15)


def test_d100_point_179_home_rejected_in_transit(mounted):
    # Final D100 servo command, stationary Go2, 0.32 m base height.
    start = np.array([0., .0037602, -.26108487, -.59783026])
    world = WORLD.copy()
    world[2, 3] = .407
    for q in (start, HOME):
        mounted.require_path(q, q, world, BODY)
    with pytest.raises(ArmClearanceViolation, match='housing / gripper_claw_right') as blocked:
        mounted.require_path(start, HOME, world, BODY)
    assert HOME[0] < blocked.value.q[0] < start[0]
    assert mounted.diagnostic['gap_mm'] <= mounted.diagnostic['margin_mm'] == 2


def test_mounted_intermediate_floor_and_reversal(mounted):
    a, b = [-.01, -1.49, .24, .1], [-.01, 1.49, .24, .1]
    with pytest.raises(ArmClearanceViolation, match='floor'):
        mounted.require_path(a, b, WORLD, BODY)
    limited = mounted.slider_target(a, b, WORLD, BODY, [0, 1, 0, 0], deadline=time.monotonic()+.25)
    assert mounted.diagnostic['clipped'] and 'floor' in mounted.diagnostic['limit']['pair']
    assert a[1] < limited[1] < 0
    mounted.require_path(a, limited, WORLD, BODY, deadline=time.monotonic()+.25)
    start = [-.01, -.6, .24, .1]
    mounted.require_path(start, a, WORLD, BODY)
    with pytest.raises(ArmClearanceViolation, match='floor'):
        mounted.require_path(start, a, WORLD, BODY, velocity=[0, 1.5, 0, 0])


def test_mounted_floor_tilt_and_height(mounted):
    from elesim_pilot.robot.arm.go2_world import FLOOR, floor_world

    q = [-.01, 0., .18, .056]
    for pitch, height, blocked in [(0., .387, False), (0., .345, True), (.12, .387, True)]:
        world = WORLD.copy()
        world[:3, :3] = Rotation.from_euler('y', pitch).as_matrix()
        world[2, 3] = height
        floor = floor_world({}, world)['cuboid'][FLOOR]
        center = world[:3, :3] @ floor['pose'][:3]+world[:3, 3]
        assert center[2]+floor['dims'][2]/2 == pytest.approx(0)
        if blocked:
            with pytest.raises(ArmClearanceViolation, match='floor'):
                mounted.require_path(q, q, world, BODY)
        else:
            mounted.require_path(q, q, world, BODY)
            assert mounted.diagnostic['state'] == 'CLEAR'
