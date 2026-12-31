"""Check the correspondence shortcut against the original bounded k=1 search."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from elesim_pilot.slam import odometry


def _walls():
    u, v = np.indices((14, 14)).reshape(2, -1) * .1
    face = np.column_stack((u, v, np.full_like(u, 2.)))
    return np.concatenate([np.roll(face, i, axis=1) for i in range(3)])


def _expected(tree, points, limit):
    distance, ids = tree.query(points, distance_upper_bound=limit)
    return np.where(distance < limit, ids, tree.n)


def test_recheck_ties_duplicates_misses_and_tighter_limit(monkeypatch):
    xyz = np.vstack((_walls(), [[10., 0., 0.], [10.25, 0., 0.], [15., 0., 0.],
                                [15., 0., 0.], [20., 0., 0.]]))
    tree, _, _ = odometry.IcpCloud(xyz).reference
    assert not tree.reuse_radius2.flags.writeable
    assert tree.reuse_radius2[-4:-2].tolist() == [0., 0.]
    assert tree.reuse_radius2[-1] == 0.
    prior = np.array([[10., 0., 0.], [10.25, 0., 0.], [15., 0., 0.],
                      [40., 0., 0.], [20., .31, 0.], [20., .3, 0.], [20., .2, 0.]])
    moved = prior.copy()
    moved[:4, 0] = [10.125, np.nextafter(10.125, 11.), 15., 10.]
    full = cKDTree(xyz)
    ids = odometry._nearest(tree, xyz, prior, .50, None)
    np.testing.assert_array_equal(ids, _expected(full, prior, .50))
    queries = []
    original = odometry._full_search

    def counted(tree, xyz, points, limit):
        queries.extend(points)
        return original(tree, xyz, points, limit)

    monkeypatch.setattr(odometry, "_full_search", counted)
    actual = odometry._nearest(tree, xyz, moved, .30, ids)
    np.testing.assert_array_equal(actual, _expected(full, moved, .30))
    np.testing.assert_array_equal(queries, moved[:-1])


@pytest.mark.parametrize("scale", [1e-7, .1, 1.])
def test_query_matches_full_tree_through_mixed_motion(scale):
    rng = np.random.default_rng(512)
    # Keep enough ordinary planes to fit normals even for tiny separations.
    xyz = np.vstack((_walls(), _walls() * scale + 10.))
    tree, _, _ = odometry.IcpCloud(xyz).reference
    full = cKDTree(xyz)
    ids = None
    for iteration in range(10):
        moved = xyz + rng.normal(0., .04 * scale, xyz.shape)
        moved[iteration::7] += .55
        limit = .50 if iteration < 4 else .30
        ids = odometry._nearest(tree, xyz, moved, limit, ids)
        np.testing.assert_array_equal(ids, _expected(full, moved, limit))


def test_stationary_fit_skips_all_repeat_queries(monkeypatch):
    target = odometry.IcpCloud(_walls())
    original = odometry._full_search
    sizes = []

    def counted(tree, xyz, points, limit):
        sizes.append(len(points))
        return original(tree, xyz, points, limit)

    monkeypatch.setattr(odometry, "_full_search", counted)
    np.testing.assert_array_equal(odometry.icp_motion(target, target), np.eye(4))
    assert sizes == [len(target.xyz)]


def test_shared_target_has_independent_correspondences_and_bitwise_same_fit(monkeypatch):
    target = odometry.IcpCloud(_walls())
    sources = []
    for angle in [-.016, .021]:
        source = target.xyz @ Rotation.from_rotvec([angle, -.009, .013]).as_matrix()
        source += [.01, -.025, .02]
        source[::11] += 10.
        sources.append(source)
    with monkeypatch.context() as baseline:
        baseline.setattr(odometry, "_nearest", odometry._full_search)
        expected = [odometry.icp_motion(target, s).tobytes() for s in sources]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda s: odometry.icp_motion(target, s), sources))
    assert [r.tobytes() for r in results] == expected
