"""Independent URDF ray labels, motion clocks and self-filter scoring."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from workbench.research.experiments.slam import robot_returns as study


DATA = Path(__file__).resolve().parents[4]/"payload/data"


@pytest.fixture(scope="module")
def rig():
    return study.Rig(DATA)


def test_first_hits_match_the_complete_sim_tree_before_robot_suppression(rig):
    t = .65
    self_distance = np.full(len(rig.rays), np.inf)
    rig.robot.self_ranges(study._positions(t, rig.names), rig.body_rays, self_distance)
    _, world_distance, _ = rig.room.rays(rig.world_sensor(t, rig.robot.mount), rig.rays)
    first = np.minimum(world_distance, self_distance)
    ids = np.flatnonzero((first >= .10) & (first <= 12.))
    scan = rig.scan(t, rolling=False)
    visible = scan["visible"]
    np.testing.assert_array_equal(visible.beam_ids, ids)
    np.testing.assert_allclose(visible.xyz, rig.rays[ids]*first[ids, None], atol=5e-7)
    np.testing.assert_array_equal(np.isin(visible.labels, study._SELF), self_distance[ids] <= world_distance[ids])
    assert visible.offsets is None
    assert set(visible.labels) == set(study._SELF + study._SCENE)
    # The lower housing itself encloses the emitter. The remaining near
    # collisions must block, never reveal, the surfaces behind them.
    assert np.any((self_distance < .10) & (world_distance > .10))
    hidden = scan["occluded_arm"]
    assert len(hidden.xyz) and set(hidden.labels) <= {"arm", "camera", "gripper"}
    ranges = np.linalg.norm(hidden.xyz, axis=1)
    assert np.all(ranges > self_distance[hidden.beam_ids])
    assert np.all(ranges < world_distance[hidden.beam_ids])


def test_close_wall_floor_and_duct_are_distinct_world_surfaces(rig):
    t = 3.4
    scan = rig.scan(t, rolling=False)
    visible = scan["visible"]
    laser = rig.world_sensor(t, rig.robot.mount)
    world = visible.xyz @ laser[:3, :3].T + laser[:3, 3]
    wall = world[visible.labels == "side_wall"]
    floor = world[visible.labels == "floor"]
    duct = world[visible.labels == "duct"]
    assert min(len(wall), len(floor), len(duct)) > 0
    np.testing.assert_allclose(wall[:, 1], .26, atol=2e-7)
    np.testing.assert_allclose(floor[:, 2], -.32, atol=2e-7)
    assert np.all(duct[:, 0] >= .82-1e-6)
    assert np.all(abs(duct[:, 1]) <= .21+1e-6)
    # In the straight inspection posture the head hides the end effector.
    assert "gripper" not in visible.labels
    assert "gripper" in scan["occluded_arm"].labels


def test_rolling_groups_have_independent_joint_and_body_poses(rig):
    stamp = .57
    rolling = rig.scan(stamp, rolling=True)["visible"]
    times = np.unique(rolling.offsets)
    assert len(times) == 8 and times[0] < 0. < times[-1]
    for offset in (times[0], times[-1]):
        other = rig.scan(stamp+offset, rolling=False)["visible"]
        selected = rolling.offsets == offset
        ids = np.searchsorted(other.beam_ids, rolling.beam_ids[selected])
        np.testing.assert_array_equal(other.beam_ids[ids], rolling.beam_ids[selected])
        np.testing.assert_array_equal(other.xyz[ids], rolling.xyz[selected])
        np.testing.assert_array_equal(other.labels[ids], rolling.labels[selected])
    start, end = stamp+times[[0, -1]]
    assert not np.array_equal(rig.world_sensor(start, rig.robot.mount), rig.world_sensor(end, rig.robot.mount))
    delta = np.subtract(study._positions(end, rig.names), study._positions(start, rig.names))
    assert np.all(delta != 0.)
    samples = study._samples(stamp)
    assert not samples["missing"] and samples["stale"][-1][0] < start
    stamps, values = zip(*samples["matched"])
    assert stamps[0] < start and stamps[-1] > end
    np.testing.assert_allclose(np.diff(stamps), .02)
    np.testing.assert_array_equal(values, [study.arm(t) for t in stamps])


def test_synthetic_joint_sweep_stays_within_urdf_limits(rig):
    tree = ET.parse(DATA/"models/assemblies/zed-mini/robot.physics.urdf")
    limits = [tree.find(f"joint[@name='{j}']/limit") for j in rig.names]
    lower, upper = ([float(limit.get(side)) for limit in limits] for side in ("lower", "upper"))
    positions = np.array([study._positions(t, rig.names) for t in np.linspace(0., 5., 251)])
    assert np.all(positions >= lower) and np.all(positions <= upper)


def test_score_counts_lost_world_points_and_surviving_robot_returns_separately(rig):
    # A fixed prediction with one mistake of each kind. No Pilot filter,
    # labels, or forward kinematics are passed into the prediction.
    stamp = .65
    cloud = study.Returns(np.ones((4, 3)), np.array(["arm", "body", "duct", "side_wall"]),
                          np.arange(4)*.005, np.arange(4))

    class Prediction:
        def lidar_mask(self, points, mount, time, *, offsets, samples):
            assert points is cloud.xyz and mount is rig.robot.mount and time == stamp
            assert offsets is cloud.offsets and not samples
            return np.array([False, True, True, False])

    score = study._summary([study._measure(Prediction(), rig, cloud, stamp, [])])
    assert score["self_returns"] == score["world_returns"] == dict(total=2, kept=1, removed=1)
    assert score["by_label"]["side_wall"]["removed"] == 1
    assert score["by_label"]["body"]["kept"] == 1


def test_stereo_labels_come_from_two_optical_origins_and_moving_claw_meshes(rig):
    t = .65
    left, right = rig.eye_pose(t), rig.eye_pose(t, right=True)
    np.testing.assert_allclose(right[:3, 3]-left[:3, 3], .063*left[:3, 0], atol=1e-12)
    np.testing.assert_allclose(right[:3, :3], left[:3, :3])
    masks = []
    for side in (False, True):
        labels = rig.eye_labels(t, right=side)
        assert labels.shape == (90, 160)
        assert set(study._OPTICAL[:2]) <= set(labels.ravel())
        assert np.any(np.isin(labels, study._SCENE))
        claw = np.isin(labels, study._OPTICAL[:2])
        moved = np.isin(rig.eye_labels(1.2, right=side), study._OPTICAL[:2])
        assert not np.array_equal(claw, moved)
        masks.append(claw)
    assert not np.array_equal(*masks)
