"""Body-frame self-observation bounds using the installed nominal ZED arm."""
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.robot.arm.iklib.kinematics import _forward_link_tf
from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.robot_geometry import GEOMETRY_VERSION, RobotGeometry


_DATA = Path(__file__).resolve().parents[4] / "payload/data"
_Q = np.array([-.08, 0., 0., 0.])


def _wrist(plate=None):
    if plate is None:
        plate = np.eye(4)
        plate[:3, 3] = [.315, 0., .087]
    return Wrist(_DATA/"models/arm/default.json", _DATA/"calibration/cameras/zed_mini.hand_eye.json", plate)


def _inside(volumes, points):
    boxes, caps = volumes
    points = np.atleast_2d(points)
    in_box = ((points[:, None] >= boxes[:, 0]-1e-9) & (points[:, None] <= boxes[:, 1]+1e-9))
    hit = np.any(np.all(in_box, axis=2), axis=1)
    for c in caps:
        rel, axis = points-c[:3], c[3:6]-c[:3]
        fraction = np.clip((rel @ axis) / (axis @ axis), 0., 1.)
        hit |= np.linalg.norm(rel - fraction[:, None]*axis, axis=1) <= c[6]+1e-9
    return hit


def _tool_points(wrist, q):
    # Independent node9 CAD extrema. Both 5 mm-wide fingertips are sampled
    # at each end of the 20 mm closing stroke, in addition to the fixed base.
    local = np.array([
        [.05, -.044, -.035], [.05, .044, .035],
        [.05, -.062, -.025], [.0835, .038, .0355],
        *[[.139, y, z] for y in (-.04687, -.04187, -.02687, -.02187, -.00213, .00287, .01787, .02287)
          for z in (-.01454, .03546)],
    ])
    parent = wrist(q) @ np.linalg.inv(wrist.arm.mount)
    return local @ parent[:3, :3].T + parent[:3, 3]


@pytest.mark.parametrize("q", [_Q, [-.13, .55, -.19, .13], [0., -1.3, .15, -.23],
                               [-.11, np.pi/2, .24, -.17], [-.1, -.78, -.32, .31]])
def test_arm_and_tool_follow_both_bend_segments_roll_and_slide(q):
    wrist = _wrist()
    geometry = RobotGeometry(wrist)
    boxes, capsules = geometry.volumes(q)
    assert boxes.shape[1:] == (2, 3) and capsules.shape[1:] == (7,)
    assert np.all(np.isfinite(boxes)) and np.all(boxes[:, 0] < boxes[:, 1])
    assert np.all(np.isfinite(capsules)) and np.all(capsules[:, 6] > 0)
    assert boxes.dtype == capsules.dtype == np.float64
    xyz = _tool_points(wrist, q)
    assert _inside((boxes, capsules), xyz).all()
    assert _inside(geometry.camera_volumes(q), xyz).all()
    # Interior of the serial chain, derived from the repeated bend angles.
    slide, roll, bend1, bend2 = q
    angle = np.cumsum([bend1]*5 + [bend2]*5)
    delta = np.column_stack((np.cos(angle), np.sin(roll)*np.sin(angle), -np.cos(roll)*np.sin(angle)))
    starts = np.array([.356 + slide, 0., .19]) + .05 * (delta.cumsum(axis=0) - delta)
    assert _inside((boxes, capsules), starts + .025*delta).all()


def test_camera_housing_does_not_hide_the_view_from_either_lens():
    wrist = _wrist()
    geometry = RobotGeometry(wrist)
    camera = wrist(_Q)
    eyes = camera[:3, 3] + np.array([[0.], [.063]]) * camera[:3, 0]
    np.testing.assert_allclose(eyes[0], [.81127, .04332, .23206], atol=1e-7)
    # Use the same swept finger boxes as the camera filter. The coarse
    # LiDAR capsules extend past the upper edge of the right finger.
    boxes, caps, fingers = geometry.camera_parts(_Q)
    visual = (np.concatenate([boxes, np.stack([fingers.min(1), fingers.max(1)], axis=1)]), caps)
    assert _inside(geometry.volumes(_Q), eyes).all()
    assert not _inside(visual, eyes).any()
    # The right lens now looks over the claw at 6.60 / 53.73 mm.
    for index, eye in enumerate(eyes):
        for slope in (0., .12, .13):
            ray = camera[:3, :3] @ [0., slope, 1.]
            samples = eye + np.linspace(.001, .15, 600)[:, None]*ray
            assert bool(_inside(visual, samples).any()) == (index == 1 and slope == .13)


@pytest.mark.parametrize("q", [_Q, [-.024, -1.25, -.17, .31], [-.13, np.pi/2, .19, -.16]])
def test_camera_parts_supply_two_oriented_claw_boxes_without_duplicate_capsules(q):
    wrist = _wrist()
    geometry = RobotGeometry(wrist)
    boxes, caps, fingers = geometry.camera_parts(q)
    all_boxes, all_caps = geometry.camera_volumes(q)
    np.testing.assert_allclose(boxes, all_boxes)
    assert len(caps) == len(all_caps)-4 and fingers.shape == (2, 8, 3)
    np.testing.assert_allclose(caps, all_caps[:-4])
    links = _forward_link_tf(wrist.arm.context, q)
    for vertices, side, z0, z1 in zip(fingers, ("left", "right"), (-.020, -.013), (.013, .020)):
        p, rotation = links["gripper_claw_" + side]
        local = (vertices - p) @ rotation
        expected = {(x, y, z) for x in (-.025, .025) for y in (-.070, 0.) for z in (z0, z1)}
        assert set(map(tuple, np.round(local, 8))) == expected


def test_compiled_bends_agree_with_independent_full_joint_chain():
    wrist = _wrist()
    geometry = RobotGeometry(wrist)
    rng = np.random.default_rng(848)
    for q in rng.uniform(wrist.arm.lower, wrist.arm.upper, (32, 4)):
        _, capsules = geometry.volumes(q)
        links = _forward_link_tf(wrist.arm.context, q)
        expected = [links["wedge"][0], *(links[f"node{i}"][0] for i in range(10))]
        np.testing.assert_allclose(capsules[:10, :3], expected[:-1], rtol=0., atol=1e-12)
        np.testing.assert_allclose(capsules[:10, 3:6], expected[1:], rtol=0., atol=1e-12)


def test_arm_moves_out_of_its_former_volume_and_honours_plate_rotation():
    wrist = _wrist()
    geometry = RobotGeometry(wrist)
    tip = wrist(_Q)[:3, 3]
    assert _inside(geometry.volumes(_Q), tip)[0]
    assert not _inside(geometry.volumes([-.08, .3, -.15, .11]), tip)[0]
    plate = np.array([[0., -1., 0., .11], [1., 0., 0., .32], [0., 0., 1., .16], [0., 0., 0., 1.]])
    mounted = _wrist(plate)
    volumes = RobotGeometry(mounted).volumes(_Q)
    assert _inside(volumes, _tool_points(mounted, _Q)).all()
    assert _inside(volumes, [[0., 0., 0.], [.11, .30, .15], [.11, .115, .29]]).all()
    assert not _inside(volumes, tip)[0]


@pytest.mark.parametrize("q", [_Q, None])
def test_approximate_legs_body_and_plate_keep_nominal_ground_clear(q):
    volumes = RobotGeometry(_wrist()).volumes(q)
    assert _inside(volumes, [[-.19, 0., -.02], [.29, 0., -.085], [-.22, .085, .05],
                             [-.19, 0., .175], [.10, 0., .18]]).all()
    for side in (1., -1.):
        for hip in (.1934, -.1934):
            assert _inside(volumes, [[hip, side*.142, 0.], [hip-.167, side*.155, -.132],
                                     [hip, side*.168, -.254]]).all()
        assert _inside(volumes, [[.17782, side*.1726, -.30022], [-.27052, side*.17167, -.29097]]).all()
        assert not _inside(volumes, [[.17782, side*.1726, -.31], [0., side*.14, -.29]]).any()
    x, y = np.meshgrid(np.linspace(-1., 1., 21), np.linspace(-1., 1., 21))
    floor = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.32)))
    assert not _inside(volumes, floor).any()
    assert not _inside(volumes, [[1., 0., .19], [-.5, 0., 0.], [.4, .75, .2]]).any()


def test_missing_arm_samples_use_a_reproducible_bounded_sweep_without_a_camera_pose():
    assert GEOMETRY_VERSION == "go2-zed-mini-v1"
    wrist = _wrist()
    geometry = RobotGeometry(wrist)
    unknown = geometry.volumes(None)
    assert unknown[1].shape == (0, 7)
    rng = np.random.default_rng(128)
    poses = np.vstack([wrist.arm.lower, wrist.arm.upper, rng.uniform(wrist.arm.lower, wrist.arm.upper, (64, 4))])
    for q in poses:
        points = _tool_points(wrist, q)
        assert _inside(unknown, points[points[:, 2] >= -.27]).all()
    # Avoid the unreachable corners of a box around the entire reach sphere.
    assert not _inside(unknown, [[.4, .5, .69], [-.12, .5, .19], [.94, .42, .19]]).any()
    with pytest.raises(ValueError):
        geometry.camera_volumes(None)
    unknown[0][:] = np.nan
    assert np.isfinite(geometry.volumes(None)[0]).all()


@pytest.mark.parametrize("q", [[0., 0., 0.], [[0., 0., 0., 0.]], [np.nan, 0., 0., 0.],
                               [-.15, 0., 0., 0.], [0., 0., 1., 0.], [0., 2., 0., 0.]])
def test_invalid_arm_pose_cannot_silently_substitute_a_neutral_robot(q):
    with pytest.raises(ValueError):
        RobotGeometry(_wrist()).volumes(q)
