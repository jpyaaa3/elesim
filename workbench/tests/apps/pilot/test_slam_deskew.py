"""Analytic moving laser rays, independent of registration and rendering."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.deskew import compensate


def _pose(rotation=(0., 0., 0.), translation=(0., 0., 0.)):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
    result[:3, 3] = translation
    return result


def test_signed_translation_in_sensor_axes_and_float32_boundary():
    points = np.array([[1., 0., 1.], [2., 0., 0.], [0., 4., 1.]], dtype=np.float32)
    before = points.copy()
    offsets = np.array([.1, -.1, 0.], dtype=np.float32)
    # +90 degree sensor yaw maps body +X motion onto sensor -Y.
    kwargs = dict(body_from_lidar=_pose([0., 0., np.pi/2], [.29, .08, -.05]),
                  previous_from_current=_pose(translation=[.18, .03, 0.]), interval_s=.1)
    corrected, origins = compensate(points, offsets, **kwargs, return_origins=True)
    expected = np.array([[.03, -.18, 0.], [-.03, .18, 0.], [0., 0., 0.]])
    np.testing.assert_allclose(origins, expected, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(corrected, points+expected, atol=1e-14, rtol=0.)
    np.testing.assert_array_equal(corrected, compensate(points, offsets, **kwargs))
    np.testing.assert_array_equal(points, before)
    assert not np.shares_memory(points, corrected)


def test_pure_body_yaw_translates_off_axis_laser_and_changes_ray_origin():
    points = np.tile([1., 0., 0.], (3, 1))
    corrected, origins = compensate(points, [-.1, .1, 0.], interval_s=.1,
                                    body_from_lidar=_pose(translation=[1., 0., 0.]),
                                    previous_from_current=_pose([0., 0., np.pi/2]),
                                    return_origins=True)
    np.testing.assert_allclose(origins, [[-1, -1, 0], [-1, 1, 0], [0, 0, 0]], atol=1e-14)
    np.testing.assert_allclose(corrected, [[-1, -2, 0], [-1, 2, 0], [1, 0, 0]], atol=1e-14)


def test_screw_about_displaced_axis_recovers_stationary_scene_and_preserves_ray_lengths():
    axis = np.array([1., -2., 3.])/np.sqrt(14)
    pivot = np.array([.8, -.5, .2])
    mount = _pose([.3, .7, -.8], [.29, .04, -.06])

    def screw(u):
        step = _pose(axis*u*1.2)
        step[:3, 3] = pivot - step[:3, :3] @ pivot + .17*u*axis
        return step

    rng = np.random.default_rng(42)
    times = rng.uniform(-.125, .125, 121)
    targets = rng.uniform(-3., 3., (len(times), 3))
    sensor_poses = np.stack([np.linalg.inv(mount) @ screw(t/.125) @ mount for t in times])
    origins = sensor_poses[:, :3, 3]
    raw = np.einsum("ni,nij->nj", targets-origins, sensor_poses[:, :3, :3])
    corrected, starts = compensate(raw, times, body_from_lidar=mount, previous_from_current=screw(1.),
                                   interval_s=.125, return_origins=True)
    np.testing.assert_allclose(corrected, targets, atol=2e-13, rtol=0.)
    np.testing.assert_allclose(starts, origins, atol=2e-13, rtol=0.)
    np.testing.assert_allclose(np.linalg.norm(corrected-starts, axis=1),
                               np.linalg.norm(raw, axis=1), atol=2e-13, rtol=0.)


@pytest.mark.parametrize("angle", [0., 1e-12, 1e-6, .00999, .01, .02, np.pi-1e-7])
def test_agrees_with_matrix_exponential_for_tiny_and_large_turns(angle):
    twist = np.array([[0., -angle, 0., .2], [angle, 0., 0., -.08],
                      [0., 0., 0., .01], [0., 0., 0., 0.]])
    points = np.array([[1., -2., .3], [0., .1, .8], [1., 3., -.9], [1., .2, 1.]])
    times = np.array([.2, 1e-11, -.13, -.2])
    mount = _pose([-.3, .81, .27], [.3, -.1, .1])
    reference = [np.linalg.inv(mount) @ expm(t/.2*twist) @ mount for t in times]
    expected = [T[:3, :3] @ p + T[:3, 3] for T, p in zip(reference, points)]
    result = compensate(points, times, body_from_lidar=mount,
                        previous_from_current=expm(twist), interval_s=.2)
    np.testing.assert_allclose(result, expected, rtol=0., atol=2e-12)


def test_chunking_preserves_point_order_and_rejects_late_timing_outlier():
    points = np.ones((16401, 3))
    times = np.linspace(-.2, .2, len(points))
    kwargs = dict(body_from_lidar=np.eye(4), previous_from_current=_pose(translation=[0., .25, 0.]),
                  interval_s=.25)
    result = compensate(points, times, **kwargs)
    np.testing.assert_allclose(result[:, 1], 1+times, rtol=0., atol=1e-14)
    times[-1] = -.2000001
    with pytest.raises(ValueError, match="motion support"):
        compensate(points, times, **kwargs)
    with pytest.raises(ValueError, match="bounded"):
        compensate(np.broadcast_to(points[0], (500001, 3)), np.zeros(500001), **kwargs)


@pytest.mark.parametrize("changes", [
    dict(points=np.empty((0, 3)), offsets_s=[]), dict(points=[[1., 2.]]),
    dict(points=[[1., 2., np.nan]]), dict(points=[[True, False, True]]),
    dict(offsets_s=[[.1]]), dict(offsets_s=[]), dict(offsets_s=[np.inf]),
    dict(offsets_s=[.1000001]), dict(offsets_s=[-.1000001]), dict(offsets_s=[False]),
    dict(interval_s=-.1), dict(interval_s=0), dict(interval_s=True), dict(interval_s=np.nan),
    dict(interval_s=np.inf), dict(return_origins=1), dict(previous_from_current=np.eye(3)),
    dict(previous_from_current=np.diag([-1., 1., 1., 1.])),
    dict(body_from_lidar=np.diag([1., 1., 1., 0.])),
    dict(body_from_lidar=np.diag([1., 1., 1.01, 1.])),
    dict(previous_from_current=np.full((4, 4), np.nan)),
])
def test_invalid_scan_pose_or_clock_fails_as_a_unit(changes):
    params = dict(points=[[.4, 0., 2.]], offsets_s=[0.], interval_s=.1,
                  body_from_lidar=np.eye(4), previous_from_current=np.eye(4))
    with pytest.raises(ValueError):
        compensate(**dict(params, **changes))
