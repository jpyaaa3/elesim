"""Independent camera projection and LiDAR geometry for the SLAM frontends."""
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.odometry import icp_motion, rgbd_motion, stereo_depth


K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])


def _texture(seed=5):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), .7), cv2.COLOR_GRAY2BGR)


def _motion():
    motion = np.eye(4)
    motion[:3, :3] = Rotation.from_euler("xyz", [1., -3., 2.], degrees=True).as_matrix()
    motion[:3, 3] = [.06, -.04, .03]
    return motion


def test_rgbd_tracks_a_moving_wrist_with_outliers_without_copying_its_prior():
    old, truth = _texture(), _motion()
    depth = np.full(old.shape[:2], 2., dtype=np.float32)
    # Image of a planar wall z=2 seen by a camera moving by T_CiCj.
    inverse = np.linalg.inv(truth)
    warp = inverse[:3, :3] + np.outer(inverse[:3, 3], [0, 0, 1 / 2])
    new = cv2.warpPerspective(old, K @ warp @ np.linalg.inv(K), (320, 240))
    new[:80, :140] = _texture(6)[:80, :140]
    depth[:80, -80:] = 0.
    depth[80:120] *= 2.
    prior = truth.copy()
    prior[:3, 3] += [.03, .02, -.04]
    before = prior.copy()
    result = rgbd_motion(old, depth, new, K, guess=prior)
    np.testing.assert_allclose(result, truth, atol=.006)
    np.testing.assert_array_equal(prior, before)


def test_image_only_motion_cannot_invent_depth_or_repeat_prior():
    old = _texture()
    depth = np.ones(old.shape[:2], np.float32)
    np.testing.assert_allclose(rgbd_motion(old, depth, old, K), np.eye(4), atol=1e-6)
    with pytest.raises(ValueError):
        rgbd_motion(old, depth * 0., old, K, guess=np.eye(4))
    with pytest.raises(ValueError):
        rgbd_motion(old, depth, _texture(7), K, guess=np.eye(4))
    with pytest.raises(ValueError):
        rgbd_motion(old, depth, old, K, guess=np.zeros((4, 4)))
    with pytest.raises(ValueError):
        rgbd_motion(old, depth, old, np.zeros((3, 3)))


def test_stereo_recovers_left_optical_depth_and_marks_unsupported_pixels():
    left = _texture()
    right = np.zeros_like(left)
    right[:, :-8] = left[:, 8:]
    left[60:100, 120:170] = 80
    depth = stereo_depth(left, right, (260, 260, 159.5, 119.5), .063)
    assert depth.dtype == np.float32
    assert np.count_nonzero(depth) > .40 * depth.size
    assert np.median(depth[depth > 0]) == pytest.approx(260 * .063 / 8, abs=.01)
    assert not depth[:, :8].any()
    assert not depth[65:95, 125:165].any()
    with pytest.raises(ValueError):
        stereo_depth(left, right, K, -.063)
    with pytest.raises(ValueError):
        stereo_depth(left, left, K, .063)


def _room(seed):
    rng = np.random.default_rng(seed)
    points = rng.uniform([-2., -2.5, -.7], [2., 2.5, 2.], size=(3000, 3))
    for axis, bounds in enumerate(((-2, 2), (-2.5, 2.5), (-.7, 2))):
        points[axis::3, axis] = rng.choice(bounds, 1000)
    return points + rng.normal(0, .004, points.shape)


def test_icp_aligns_independent_scans_with_outliers():
    truth = _motion()
    old = _room(8)
    new = (_room(9) - truth[:3, 3]) @ truth[:3, :3]
    new[::10] = np.random.default_rng(10).uniform(-3, 3, new[::10].shape)
    np.testing.assert_allclose(icp_motion(old, new), truth, atol=.006)
    prior = truth.copy()
    prior[1, 3] += .08
    np.testing.assert_allclose(icp_motion(old, new, guess=prior), truth, atol=.006)
    assert prior[1, 3] == pytest.approx(.04)


def test_icp_rejects_unobserved_directions_and_nonoverlapping_scans():
    points = _room(2)
    with pytest.raises(ValueError, match="overlap"):
        icp_motion(points, points + 10.)
    points[:, 2] = 1.
    with pytest.raises(ValueError, match="degenerate"):
        icp_motion(points, points, guess=np.eye(4))
    with pytest.raises(ValueError):
        icp_motion(points, points[:10])
    points[4, 0] = np.nan
    with pytest.raises(ValueError):
        icp_motion(points, points)


def test_icp_snapshot_is_bounded_deterministic_and_independent_of_input_storage():
    from elesim_pilot.slam.odometry import IcpCloud

    points = np.vstack([_room(i) for i in range(3)]).astype(np.float32)[:, ::-1]
    selection = np.random.default_rng(0).choice(len(points), 6000, replace=False)
    expected = points[selection].astype(float)
    cloud = IcpCloud(points)
    assert cloud.xyz.dtype == np.float64 and cloud.xyz.flags.c_contiguous
    np.testing.assert_array_equal(cloud.xyz, expected)
    with pytest.raises(ValueError):
        cloud.xyz.setflags(write=True)
    with pytest.raises(AttributeError):
        cloud.xyz = expected
    # A nonfinite return must be rejected even if downsampling would skip it.
    outside = np.setdiff1d(np.arange(len(points)), selection)[0]
    points[outside, 0] = np.nan
    with pytest.raises(ValueError):
        IcpCloud(points)
    points[:] = 0.
    np.testing.assert_array_equal(cloud.xyz, expected)


def test_icp_lazy_reference_is_per_snapshot_and_shared_across_threads(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from elesim_pilot.slam import odometry

    prepare = odometry._reference
    calls = []

    def counted(xyz):
        calls.append(xyz)
        return prepare(xyz)

    monkeypatch.setattr(odometry, "_reference", counted)
    points = _room(7)
    first = odometry.IcpCloud(points)
    second = odometry.IcpCloud(points)
    assert not calls
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: first.reference, range(6)))
    assert all(value is results[0] for value in results)
    tree, normals, planar = results[0]
    assert len(calls) == 1 and calls[0] is first.xyz
    np.testing.assert_array_equal(tree.data, first.xyz)
    assert normals.shape == first.xyz.shape and normals.flags.owndata
    assert normals.flags.c_contiguous and not normals.flags.writeable and not planar.flags.writeable
    icp_motion(first, second)
    assert len(calls) == 1
    assert second.reference is not first.reference and len(calls) == 2


def test_icp_cached_mixed_inputs_preserve_full_search_correspondences(monkeypatch):
    from elesim_pilot.slam import odometry

    truth = _motion()
    old = _room(3)
    new = (old - truth[:3, 3]) @ truth[:3, :3]
    new[::10] += 100.
    target, source = odometry.IcpCloud(old), odometry.IcpCloud(new)
    cached = icp_motion(target, source)
    np.testing.assert_allclose(cached, truth, atol=.006)
    np.testing.assert_array_equal(icp_motion(old, source), cached)
    np.testing.assert_array_equal(icp_motion(target, new), cached)
    tree, normals, planar = target.reference
    limits = []

    class FullSearch:
        def query(self, points, *, distance_upper_bound):
            limits.append(distance_upper_bound)
            return tree.query(points)

    # Recover the original unbounded query and compare the fitted pose exactly.
    monkeypatch.setattr(odometry, "_reference", lambda _: (FullSearch(), normals, planar))
    np.testing.assert_array_equal(icp_motion(old, new), cached)
    assert limits[:4] == [.50]*4 and limits[4:] == [.30]*(len(limits)-4)


def test_cached_icp_rejects_misses_and_duplicate_correspondences():
    from elesim_pilot.slam.odometry import IcpCloud

    target = IcpCloud(_room(5))
    with pytest.raises(ValueError, match="overlap"):
        icp_motion(target, target.xyz+100.)
    planar = target.reference[2]
    repeated = np.repeat(target.xyz[planar][:31], 8, axis=0)
    with pytest.raises(ValueError, match="overlap"):
        icp_motion(target, IcpCloud(repeated))


def _baseline_icp(target, source):
    """Original allocating fit for byte-level comparisons on the same CPU."""
    tree, normals, planar = target.reference
    pose = np.eye(4)
    for iteration in range(24):
        moved = source.xyz @ pose[:3, :3].T + pose[:3, 3]
        limit = .50 if iteration < 4 else .30
        distances, ids = tree.query(moved, distance_upper_bound=limit)
        nearby = np.flatnonzero(distances < limit)
        keep = nearby[planar[ids[nearby]]]
        indices = ids[keep]
        if len(indices) < max(40, .25 * len(source.xyz)) or np.count_nonzero(np.bincount(indices)) < 32:
            raise ValueError("insufficient LiDAR overlap")
        p, n = moved[keep], normals[indices]
        residual = np.sum((p - target.xyz[indices]) * n, axis=1)
        center = p.mean(axis=0)
        centered = p - center
        radius = max(np.linalg.norm(centered.std(axis=0)), .01)
        a = np.column_stack((np.cross(centered, n) / radius, n))
        width = max(.015, 2 * np.median(np.abs(residual)))
        weights = 1 / np.sqrt(1 + (residual / width) ** 2)
        step, _, _, singular = np.linalg.lstsq(a * weights[:, None], -residual * weights, rcond=None)
        if singular[-1] < .06 * singular[0]:
            raise ValueError("degenerate LiDAR geometry")
        rotation = Rotation.from_rotvec(step[:3] / radius).as_matrix()
        pose[:3, :3] = rotation @ pose[:3, :3]
        pose[:3, 3] = rotation @ (pose[:3, 3] - center) + center + step[3:]
        if iteration >= 4 and np.linalg.norm(step) < .0005:
            if np.median(np.abs(residual)) > .03 or np.mean(np.abs(residual) < .06) < .70:
                raise ValueError("excessive LiDAR residual")
            return pose, iteration + 1
    raise ValueError("LiDAR registration did not converge")


@pytest.mark.parametrize("dtype,rooms", [(np.float64, 1), (np.float32, 3)])
def test_icp_workspace_matches_original_pose_and_iteration_count(monkeypatch, dtype, rooms):
    from elesim_pilot.slam import odometry

    points = np.vstack([_room(seed) for seed in range(3, 3 + rooms)])
    motion = _motion()
    shifted = (points - motion[:3, 3]) @ motion[:3, :3]
    shifted[::10] += 100.  # Mix misses with supported points at both search radii.
    target = odometry.IcpCloud(points.astype(dtype))
    source = odometry.IcpCloud(shifted.astype(dtype))
    expected, iterations = _baseline_icp(target, source)
    tree, normals, planar = target.reference
    original = tuple(a.tobytes() for a in (target.xyz, source.xyz, normals, planar))
    limits = []

    class CountedTree:
        def query(self, points, *, distance_upper_bound):
            limits.append(distance_upper_bound)
            return tree.query(points, distance_upper_bound=distance_upper_bound)

    monkeypatch.setattr(target, "_reference", (CountedTree(), normals, planar))
    actual = icp_motion(target, source)
    assert actual.tobytes() == expected.tobytes()
    assert limits == [.50] * 4 + [.30] * (iterations - 4)
    assert tuple(a.tobytes() for a in (target.xyz, source.xyz, normals, planar)) == original


@pytest.mark.parametrize("case,error", [("disjoint", "overlap"), ("plane", "degenerate")])
def test_icp_workspace_preserves_original_rejections(case, error):
    from elesim_pilot.slam.odometry import IcpCloud

    points = _room(2)
    if case == "plane":
        points[:, 2] = 1.
    target = IcpCloud(points)
    source = IcpCloud(points + 10.) if case == "disjoint" else target
    with pytest.raises(ValueError, match=error) as baseline:
        _baseline_icp(target, source)
    with pytest.raises(ValueError, match=error) as actual:
        icp_motion(target, source)
    assert str(actual.value) == str(baseline.value)
