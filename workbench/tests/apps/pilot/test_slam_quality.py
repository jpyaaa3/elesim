"""Support counts, projection checks and visibility for inspection maps."""
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.inspection import _DepthVotes, _Samples, _range
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.slam.replay import _cell_indices, fused_samples
from elesim_pilot.slam.visibility import Sight, classify


def test_support_is_stable_at_positive_and_negative_grid_boundaries():
    grid = np.array([[1., -1., 0.]])
    for offset in [-1e-8, 0., 1e-8]:
        np.testing.assert_array_equal(_cell_indices(grid + offset, .04), [[25, -25, 0]])
    np.testing.assert_array_equal(_cell_indices(grid - 2e-6, .04), [[24, -26, -1]])


def test_raw_scan_duplicates_are_not_temporal_support(tmp_path):
    a = [1., 0., 0.]
    b = [2., 0., 0.]
    clouds = [[a, a, a, b], [a, b], [b]]
    frames = [Observation(i, .1*i+1, np.zeros(4), np.zeros((12, 12, 3), np.uint8),
                          np.eye(3), lidar=np.asarray(cloud)) for i, cloud in enumerate(clouds)]
    info = write_recording(tmp_path, frames, source="test", boot="one", calibration="test",
                           baseline_m=None, T_BL=np.eye(4))
    tracker = SimpleNamespace(seq=[0, 1, 2], mode="lidar", sample=lambda x: x,
                              rays=lambda f, pose: (f.lidar, pose[:3, 3]))
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 1, 3] = [.4, .6, .8]
    args = tracker, tmp_path, poses, info["sha256"], .04
    raw, _ = fused_samples(*args)
    assert len(raw) == 2
    xyz, eye = fused_samples(*args, min_scans=3)
    np.testing.assert_array_equal(xyz, [b])
    np.testing.assert_array_equal(eye, [[0., .4, 0.]])
    for count in [True, 0, 1.5, 4, 129]:
        with pytest.raises(ValueError):
            fused_samples(*args, min_scans=count)


def test_missing_depth_abstains_and_inconsistent_depth_cannot_win_tie():
    votes = _DepthVotes(np.array([[0., 0., 1.], [1., 0., 1.], [0., 0., -1.]]), .012)
    eye = np.eye(4)
    for _ in range(3):
        votes.observe(eye, np.eye(3), np.array([[1., 1.]]))
        votes.observe(eye, np.eye(3), np.array([[0., .9]]))
    votes.observe(eye, np.eye(3), None)
    assert votes.confirmed().tolist() == [True, False, False]
    assert votes.valid.tolist() == [3, 6, 0]
    # Camera shifted by one focal length. Point 1 now lands at pixel zero.
    eye[0, 3] = 1.
    votes.observe(eye, np.eye(3), np.array([[1., 0.]]))
    assert votes.confirmed().tolist() == [True, True, False]


def test_wrist_sample_must_have_parallax_and_photos_never_use_depth():
    sample = _Samples(.012)
    frame = SimpleNamespace(bgr=np.zeros((1, 1, 3), np.uint8), K=np.eye(3))
    assert _range(frame, 'photos', None) is None
    first = np.eye(4)
    first[0, 3] = -.001
    depth = np.ones((1, 1))
    for _ in range(4):
        sample.add(frame, depth, first, 1.6)
    assert sample.arrays()[-1].tolist() == [1]


def test_lidar_gap_or_silhouette_is_unknown_and_conflicts_override_hidden():
    points = np.array([[0., 0., 2.]])
    rays = np.array([[.03, 0., 1.], [0., .03, 1.], [-.03, 0., 1.], [0., -.03, 1.]])
    def status(hits):
        return classify(points, np.zeros(3), hits)[0]
    assert status(rays[:3]) == Sight.UNKNOWN
    assert status(rays) == Sight.HIDDEN
    assert status(np.vstack((rays, [0., 0., 2.]))) == Sight.COVERED
    assert status(np.vstack((rays, [0., 0., 3.]))) == Sight.FREE
    assert status(np.empty((0, 3))) == Sight.UNKNOWN


@pytest.mark.parametrize("per_return", [False, True])
def test_central_ray_is_real_and_duplicate_density_does_not_dominate(tmp_path, per_return):
    # Both layers lie in one voxel, and the first scan has many repeated hits.
    # The average would fall into the gap. Only the middle real ray is valid.
    heights = [.035, .004, .006]
    samples = []
    for i, z in enumerate(heights):
        cloud = np.array([[1., 0., z]] * (200 if i == 0 else 1))
        samples.append(Observation(i, i+1., lidar=cloud))
    meta = write_recording(tmp_path, samples, source="test", boot="one", calibration="test",
                           baseline_m=None, T_BL=np.eye(4))

    def rays(f, pose):
        eye = pose[:3, 3]
        return f.lidar, np.broadcast_to(eye, f.lidar.shape) if per_return else eye

    tracker = SimpleNamespace(seq=[0, 1, 2], mode="lidar", sample=lambda x: x, rays=rays)
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [.11, .22, .33]
    args = tracker, tmp_path, poses, meta["sha256"], .04
    xyz, eyes = fused_samples(*args, min_scans=3, central_ray=True)
    np.testing.assert_allclose(xyz, [[1., 0., .006]])
    np.testing.assert_array_equal(eyes, [[.33, 0., 0.]])
    with pytest.raises(ValueError, match="no surface"):
        fused_samples(*args, min_scans=4, central_ray=True)
    tracker.seq = [0, 1]
    xyz, eyes = fused_samples(*args, central_ray=True)
    np.testing.assert_allclose(xyz, [[1., 0., .035]])
    np.testing.assert_array_equal(eyes, [[.11, 0., 0.]])
    tracker.mode = "rgbd"
    with pytest.raises(ValueError, match="LiDAR"):
        fused_samples(*args, central_ray=True)
