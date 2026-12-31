"""Rolling LiDAR reference times, visibility and independent sampling."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.deskew import map_rays
from elesim_pilot.slam.recording import Observation
from elesim_pilot.slam.tracker import Tracker
from elesim_pilot.slam.visibility import classify, Sight


def test_moving_beam_free_space_depends_on_its_own_origin():
    eyes = np.array([[.2, 0., 0.], [-.2, 0., 0.]])
    hits = np.array([[-.2, 0., 2.], [2., 0., 0.]])
    xyz = np.array([[0., 0., 1.], [-.2, 0., 1.], [-.2, 0., 2.]])
    assert classify(xyz, eyes, hits).tolist() == [Sight.FREE, Sight.UNKNOWN, Sight.COVERED]
    assert classify(xyz[:2], eyes[::-1], hits).tolist() == [Sight.UNKNOWN, Sight.FREE]
    with pytest.raises(ValueError, match="beam comparison"):
        classify(xyz, eyes[:1], hits)


def test_moving_shadow_requires_surrounding_measured_returns():
    xyz = np.array([[0., 0., 2.]])
    angular = np.array([[0., -.03, 0.], [0., .03, 0.], [.03, 0., 0.], [-.03, 0., 0.]])
    eyes = np.zeros((4, 3))
    eyes[:, 0] = [.08, -.08, .1, -.1]
    hits = (xyz + eyes) / 2 + angular
    assert classify(xyz, eyes, hits)[0] == Sight.HIDDEN
    assert classify(xyz, eyes[:3], hits[:3])[0] == Sight.UNKNOWN
    assert classify(xyz, np.zeros_like(eyes), hits)[0] == classify(xyz, np.zeros(3), hits)[0]


def test_two_pose_reintegration_includes_clock_offset_and_actual_beam_start():
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[1, 0, 3] = .05
    mount = np.eye(4)
    mount[0, 3] = .25
    stamps = [1., 1.1]
    for i in [0, 1]:
        offsets = np.array([-.04, .01, .045], np.float32)
        x = .25 + i*.05 + .5*(offsets.astype(float) + .005)
        raw = np.zeros((3, 3))
        raw[:, 0] = 2. - x
        frame = Observation(i, stamps[i], lidar=raw, lidar_stamp=stamps[i]+.005, point_time_s=offsets)
        hits, eyes = map_rays(frame, mount, poses, stamps, i)
        np.testing.assert_allclose(hits[:, 0], 2., atol=1e-12)
        np.testing.assert_allclose(eyes[:, 0], x, atol=1e-12)
        with pytest.raises(ValueError, match="two verified poses"):
            map_rays(frame, mount, poses[:1], stamps[:1], 0)
        with pytest.raises(ValueError, match="already compensated"):
            map_rays(replace(frame, deskewed=True), mount, poses, stamps, i)


def test_invalid_time_metadata_does_not_enter_tracking_history():
    tracker = Tracker(SimpleNamespace(digest='x'), dict(calibration='x', T_BL=np.eye(4),
                                                       baseline_m=None), 'lidar')
    frame = Observation(0, 1., lidar=np.ones((64, 3)), point_time_s=np.zeros(64))
    for invalid in (replace(frame, deskewed=True), replace(frame, lidar_stamp=1.05),
                    replace(frame, point_time_s=np.zeros(63)),
                    replace(frame, point_time_s=np.full(64, .21))):
        assert tracker.push(invalid) is None
        assert tracker.state == 'lost' and not tracker.poses
    np.testing.assert_equal(tracker.push(frame), np.eye(4))
    assert tracker.timed_scans == 1


def test_reintegrate_accelerating_turn_through_unequal_time_intervals():
    from scipy.spatial.transform import Rotation

    def yaw(t):
        return .15 - 4*t**2

    times = np.array([-.09, 0., .13])
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, :3, :3] = Rotation.from_euler("z", yaw(times)).as_matrix()
    mount = np.eye(4)
    mount[:3, 3] = [.29, -.14, .05]
    offsets = np.linspace(-.049, .049, 101)
    rotations = Rotation.from_euler("z", yaw(offsets))
    eyes = rotations.apply(mount[:3, 3])
    end = np.tile([1.3, -2., .5], (len(eyes), 1))
    raw = rotations.inv().apply(end-eyes)
    sample = Observation(1, 1., lidar=raw, point_time_s=offsets)
    hits, origins = map_rays(sample, mount, poses, 1.+times, 1)
    np.testing.assert_allclose(hits, end, atol=1e-11)
    np.testing.assert_allclose(origins, eyes, atol=1e-11)


def test_no_three_pose_interpolation_across_long_gap():
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [-.05, 0., -.31]
    raw = np.array([[1., 2., 3.]])
    frame = Observation(1, 1., lidar=raw, point_time_s=np.array([.04]))
    hits, origins = map_rays(frame, np.eye(4), poses, [.90, 1., 1.7], 1)
    np.testing.assert_allclose(origins, [[.02, 0., 0.]])
    np.testing.assert_allclose(hits, raw+origins)


def test_registration_cap_keeps_every_valid_ray_and_survives_deskew_copy():
    meta = dict(calibration='x', T_BL=np.eye(4), baseline_m=None)
    tracker = Tracker(SimpleNamespace(digest='x'), meta, 'lidar', icp_points=1536)
    raw = np.random.default_rng(31).normal(size=(5760, 3))
    sample = tracker.sample(Observation(0, 1., lidar=raw))
    chosen = np.random.default_rng(0).choice(len(raw), 1536, replace=False)
    np.testing.assert_array_equal(sample.icp.xyz, raw[chosen])
    corrected = replace(sample, cloud=raw+.1)
    np.testing.assert_array_equal(corrected.icp.xyz, (raw+.1)[chosen])
    np.testing.assert_array_equal(tracker.rays(sample, np.eye(4))[0], raw)
    raw[np.setdiff1d(np.arange(len(raw)), chosen)[0], 0] = np.nan
    with pytest.raises(ValueError, match="invalid LiDAR cloud"):
        _ = replace(sample).icp


@pytest.mark.parametrize("limit", [59, 6001, False, 1536.0])
def test_icp_budget_rejects_invalid_limits(limit):
    with pytest.raises(ValueError, match="ICP point limit"):
        Tracker(SimpleNamespace(digest='x'), dict(calibration='x', T_BL=np.eye(4),
                                                 baseline_m=None), 'lidar', icp_points=limit)

