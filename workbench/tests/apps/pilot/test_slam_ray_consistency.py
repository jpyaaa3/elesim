from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.ray_consistency import RayVotes
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.slam.replay import _check_rays, replay


def test_angular_votes_are_distinct_and_one_sided():
    # Repeated rays through the false foreground also hit a real background.
    points = np.array([[.075, 0., 0.], [.34, 0., 0.], [.075, .001, 0.]])
    votes = RayVotes(points, .04)
    scan = np.repeat(points[1:2], 400, axis=0)
    for _ in range(2):
        votes.observe(scan, np.zeros(3))
    assert votes.keep().all()
    votes.observe(scan, np.zeros(3))
    assert votes.keep().tolist() == [False, True, True]
    assert votes.support.tolist() == [0, 3, 0]
    # An earlier hit on this beam occludes the background.
    votes.observe(points[:2], np.zeros(3))
    votes.observe(points[:2], np.zeros(3))
    assert votes.keep().all()
    assert votes.through.tolist() == [3, 0, 0]
    assert votes.support.tolist() == [2, 3, 0]


def test_thin_obstacle_parallel_to_missing_rays_and_moving_origin():
    thin = np.array([[2., 0., 0.], [2., .01, 0.]])
    votes = RayVotes(thin, .04)
    for _ in range(8):
        # The mean origin lies on the obstacle axis. The actual beam misses.
        eyes = np.array([[0., .08, 0.], [0., -.08, 0.]])
        votes.observe(eyes + [[4., 0., 0.], [-4., 0., 0.]], eyes)
        votes.observe(np.empty((0, 3)), np.zeros(3))
    assert not votes.through.any()
    assert votes.keep().all()


def test_reprojection_uses_associated_poses_and_checks_digest(tmp_path):
    # The scanner moves along Y. It sees through the origin in each frame.
    frames = [Observation(i, i+1., lidar=np.array([[1., -i, 0.]])) for i in range(4)]
    info = write_recording(tmp_path, frames, source="test", boot="one", calibration="test",
                           baseline_m=None, T_BL=np.eye(4))
    tracker = SimpleNamespace(seq=[0, 1, 3], mode="lidar", sample=lambda x: x,
                              rays=lambda f, pose: (pose[:3, 3] + 2*f.lidar, pose[:3, 3]))
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 1, 3] = tracker.seq
    pts = np.array([[1., 0., 0.], [1., .2, 0.]])
    assert _check_rays(tracker, tmp_path, poses, info["sha256"], pts, .04).tolist() == [False, True]
    with pytest.raises(ValueError, match="changed"):
        _check_rays(tracker, tmp_path, poses, "wrong", pts, .04)
    with pytest.raises(ValueError, match="LiDAR"):
        replay(tmp_path, tmp_path/"out", None, "rgbd", check_rays=True)


def test_thin_panel_keeps_repeated_hits_across_background_returns():
    # A 4 mm tab at 1 m. Rays immediately beside it see the wall at 2 m.
    tab = np.array([[1., -.002, 0.], [1., .002, 0.]])
    wall = np.array([[2., -.01, 0.], [2., .01, 0.]])
    votes = RayVotes(tab, .04)
    for i in range(9):
        eye = np.array([0., .02*i, 0.])
        votes.observe(np.vstack((wall, tab)), eye)
    assert votes.keep().all()
    assert votes.support.tolist() == [9, 9]
    assert not votes.through.any()
