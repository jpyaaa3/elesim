"""Tilt corrections use the trajectory's own map frame and preserve its gauge."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.graph import Edge, _gravity_constraints, _tilt_weight, optimize_poses


def _poses(n):
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    t = np.linspace(0., 1., n)
    poses[:, :3, :3] = Rotation.from_euler(
        "xyz", np.column_stack((8*t, -4*t, 130*t)), degrees=True).as_matrix()
    poses[:, :3, 3] = np.column_stack((t, -t, .2*t))
    return poses


def _edges(poses):
    return [Edge(k, k+1, np.linalg.inv(a) @ b)
            for k, (a, b) in enumerate(zip(poses, poses[1:]))]


def _rotation(xyz):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", xyz, degrees=True).as_matrix()
    return transform


def test_gravity_anchor_error_cannot_bend_an_accurate_trajectory():
    truth = _poses(13)
    gauge = _rotation([.5, -.3, 0.])
    poses = gauge @ truth
    up = dict(enumerate(truth[:, 2, :3].copy()))
    up[0] = poses[0, 2, :3]
    before = poses.copy()
    result = optimize_poses(poses, _edges(poses), gravity=up)
    np.testing.assert_array_equal(poses, before)
    np.testing.assert_array_equal(result[0], poses[0])
    # The anchor still contributes one vote. It cannot force the other
    # twelve registrations to follow a full half degree of spurious tilt.
    errors = Rotation.from_matrix(result[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1))
    assert np.rad2deg(errors.magnitude()).max() < .07


def test_noisy_stationary_gravity_does_not_create_high_frequency_motion():
    poses = _poses(33)
    rng = np.random.default_rng(123)
    measured = poses[:, 2, :3] + rng.normal(0., .003, (len(poses), 3))
    measured /= np.linalg.norm(measured, axis=1)[:, None]
    result = optimize_poses(poses, _edges(poses), gravity=dict(enumerate(measured)))
    np.testing.assert_allclose(result, poses, atol=1e-9)


def test_relative_precision_removes_shared_motion_and_skips_gaps():
    # Three zero-mean orthogonal patterns. Common tilt motion drops out,
    # registration increment variance is 1 and individual gravity variance 2.
    common = np.tile([1., 1., -1., -1.], 2) * 10.
    x = np.tile([1., -1., 1., -1.], 2)
    y = np.tile([2., -2., -2., 2.], 2)

    def series(noise):
        return np.r_[0., np.cumsum(common+noise)][:, None]

    pairs = np.ones(len(x), dtype=bool)
    assert _tilt_weight(series(0.), series(y), pairs) == 0.
    assert _tilt_weight(series(x), series(0.), pairs) == 1.
    assert _tilt_weight(series(x), series(y), pairs) == pytest.approx(np.sqrt(.5))
    mask = np.r_[pairs, False]
    assert _tilt_weight(np.vstack((series(x), [1e3])), np.vstack((series(y), [-1e3])),
                        mask) == pytest.approx(np.sqrt(.5))


def test_registration_jitter_is_corrected_even_inside_gravity_noise_band():
    # A noisy sequence with zero net rotation. The inertial measurements
    # have noise independent of the registration increments.
    n = 37
    rng = np.random.default_rng(100)
    angles = np.cumsum(rng.normal(0., .0017, (n, 2)), axis=0)
    angles -= angles[0]
    angles -= np.linspace(0., 1., n)[:, None]*angles[-1]
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    poses[:, :3, :3] = Rotation.from_euler("xy", angles).as_matrix()
    up = [0., 0., 1.] + rng.normal(0., .003, (n, 3))
    up /= np.linalg.norm(up, axis=1)[:, None]
    gravity = dict(enumerate(up))
    _, _, _, band, weight = _gravity_constraints(poses, gravity)
    assert 0 < weight < 1
    result = optimize_poses(poses, _edges(poses), gravity=gravity)
    before = Rotation.from_matrix(poses[:, :3, :3]).magnitude()
    after = Rotation.from_matrix(result[:, :3, :3]).magnitude()
    assert after.max() < before.max() < band
    assert np.linalg.norm(after) < np.linalg.norm(before)


def test_multiple_map_rotations_and_yaw_about_up_preserve_consensus():
    poses = _poses(8)
    up = dict(enumerate(poses[:, 2, :3].copy()))
    for k in range(len(poses)):
        poses[k] = _rotation([0., 0., -42*k]) @ poses[k]
    rotated = _rotation([18., -25., 42.]) @ poses
    np.testing.assert_allclose(optimize_poses(rotated, _edges(rotated), gravity=up), rotated)
    np.testing.assert_allclose(_gravity_constraints(rotated, up)[2],
                               _rotation([18., -25., 42.])[:3, 2], atol=1e-12)


def test_single_corrupt_direction_cannot_pull_consensus_or_become_a_factor():
    poses = _poses(7)
    up = dict(enumerate(poses[:, 2, :3].copy()))
    up[2] = [1., 0., 0.]
    indices, _, reference, band, _ = _gravity_constraints(poses, up)
    assert 2 not in indices and band == 0.
    np.testing.assert_allclose(reference, [0., 0., 1.], atol=1e-12)
    np.testing.assert_allclose(optimize_poses(poses, _edges(poses), gravity=up), poses)


@pytest.mark.parametrize("up", [
    {}, {0: [0., 0., 1.]}, {1: [1., 0., 0.]},
    {0: [1., 0., 0.], 1: [-1., 0., 0.]},
    {0: [1., 0., 0.], 1: [0., 0., 1.]},
])
def test_degenerate_consensus_leaves_other_pose_constraints_intact(up):
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    delta = _rotation([2., 1., 30.])
    assert _gravity_constraints(poses, up) is None
    corrected = optimize_poses(poses, [Edge(0, 1, delta)], gravity=up)
    np.testing.assert_allclose(corrected[1], delta, atol=1e-7)


def test_anchor_direction_must_be_valid_even_for_a_single_pose():
    with pytest.raises(ValueError, match="unit up"):
        optimize_poses([np.eye(4)], [], gravity={0: [0., 0., 0.]})


def test_slow_tilt_drift_is_still_corrected_and_rotation_equivariant():
    poses = np.stack([_rotation([angle, 0., 0.]) for angle in np.linspace(0., 4., 10)])
    up = {i: [0., 0., 1.] for i in range(len(poses))}
    edges = _edges(poses)
    result = optimize_poses(poses, edges, gravity=up)
    assert np.rad2deg(Rotation.from_matrix(result[-1, :3, :3]).magnitude()) < 3.5
    another = _rotation([-45., 32., 70.])
    transformed = optimize_poses(another @ poses, edges, gravity=up)
    np.testing.assert_allclose(transformed, another @ result, atol=1e-6)
