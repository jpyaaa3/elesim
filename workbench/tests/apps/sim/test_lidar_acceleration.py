"""Compare robot masking and small triangle batches with full traversal."""
from dataclasses import replace

import numpy as np
import pytest

from elesim_sim.simulation import lidar_geometry as lidar
from workbench.tests.apps.sim.test_lidar_geometry import _pose, _spec, _wall


def _full_traversal(patch):
    patch.setattr(lidar, "_candidate_rays", lambda *args: None)
    patch.setattr(lidar, "_LEAF_BATCH", 0)


def test_sphere_keeps_tangent_rays_and_does_not_cull_enclosed_emitters():
    rays = np.array([[1., 0., 0.], [3., 4., 0.], [6., -8., 0.], [-1., 0., 0.], [0., 1., 0.]])
    lengths = np.linalg.norm(rays, axis=1)
    ids = lidar._candidate_rays(rays, lengths, np.array([5., 0., 0.]), 4.)
    np.testing.assert_array_equal(ids, [0, 1, 2])
    for offset in (np.zeros(3), np.array([4., 0., 0.])):
        assert lidar._candidate_rays(rays, lengths, offset, 4.) is None


def test_direct_leaf_boxes_match_tree_at_edges_and_parallel_faces(monkeypatch):
    vertices = np.array([[1., -1., -1.], [1., 1., -1.], [1., 1., 1.], [1., -1., 1.]])
    mesh = lidar._Mesh(np.vstack((vertices, vertices * 1.5)),
                       [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [0, 1, 2]])
    rng = np.random.default_rng(7)
    rays = np.vstack((vertices, [[1., 0., 0.], [0., 1., 0.], [1., 1.+1e-11, 0.],
                                [1., 1.+1e-8, 0.]], rng.normal(size=(193, 3))))
    assert len(rays) * len(mesh.triangles) <= lidar._LEAF_BATCH
    for point in (np.zeros(3), vertices[0], np.array([1., 0., 0.])):
        actual = mesh(point, rays)
        with monkeypatch.context() as baseline:
            _full_traversal(baseline)
            expected = mesh(point, rays)
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("model", ["robot.urdf", "robot.physics.urdf", "robot.physics-open.urdf"])
def test_installed_robot_ranges_are_identical_for_changing_measured_joints(model, monkeypatch):
    spec = _spec(model, floor=True)
    geometry = lidar.LidarGeometry(spec)
    directions = lidar._directions() @ geometry.body_from_lidar[:3, :3].T
    for i, bend in enumerate((0., .10, -.08)):
        q = np.array(_pose(spec, bend).robot_joint_positions)
        q[spec.robot_joint_names.index("j_housing_wedge")] = i*.25
        q[spec.robot_joint_names.index("j_plate_housing")] += i*.05
        rays = directions[i::3]
        actual = np.full(len(rays), np.inf)
        expected = actual.copy()
        geometry.robot.self_ranges(q, rays, actual)
        with monkeypatch.context() as baseline:
            _full_traversal(baseline)
            geometry.robot.self_ranges(q, rays, expected)
        assert np.isfinite(expected).any()
        assert actual.tobytes() == expected.tobytes()


def test_full_visible_cloud_order_and_occlusion_unchanged(monkeypatch, tmp_path):
    spec = _wall(tmp_path)
    renderer = lidar.LidarGeometry(spec)
    pose = replace(_pose(spec, .10), mock_asset_id="demo_box",
                   mock_position=(.78, 0., .275), mock_euler_deg=(20., 8., -5.))
    actual = renderer.scan(pose)
    _full_traversal(monkeypatch)
    expected = renderer.scan(pose)
    assert len(expected) and actual.tobytes() == expected.tobytes()
