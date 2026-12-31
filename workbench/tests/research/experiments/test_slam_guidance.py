"""Controls isolate information gained from the image or camera motion."""
import numpy as np

from elesim_pilot.slam.guidance import propose
from workbench.research.experiments.slam.association import _observe, _scene
from workbench.research.experiments.slam.guidance import edge_controls
from workbench.research.experiments.slam.pipe import _K, _SHAPE, pose


def test_slot_and_paint_are_indistinguishable_and_flat_colour_can_fill_a_hole():
    (_, image, sparse, hole), (_, other, seeds, paint), (_, uniform, samples, truth) = edge_controls()
    np.testing.assert_array_equal(image, other)
    np.testing.assert_array_equal(sparse, seeds)
    np.testing.assert_array_equal(sparse, samples)
    np.testing.assert_array_equal(hole, truth)
    slot = hole != paint
    assert not np.any(sparse[slot] > 0)
    assert not np.any(propose(image, sparse).inferred_m[slot] > 0)
    assert np.any(propose(uniform, samples).inferred_m[slot] == 1)


def test_equal_lidar_inputs_and_ambiguous_flush_panels():
    lidar = pose((.28945, 0., -.046825), (0., 2.8782, 0.))
    camera = pose((.76127, -.04332, .14794))
    camera[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    gap, flush, one = [_scene(case) for case in ("gap", "flush", "one")]
    np.testing.assert_array_equal(one.lidar(lidar), gap.lidar(lidar))
    np.testing.assert_array_equal(one.lidar(lidar), flush.lidar(lidar))
    single, depth = one.camera(camera, _K, _SHAPE)
    np.testing.assert_array_equal(single, flush.camera(camera, _K, _SHAPE)[0])
    assert np.any(single != gap.camera(camera, _K, _SHAPE)[0])
    assert depth.shape == _SHAPE


def test_occlusion_and_zero_depth_do_not_vote():
    image = np.full((*_SHAPE, 3), [29, 63, 214], np.uint8)
    depth = np.ones(_SHAPE, np.float32)
    points = np.array([[0., 0., 1.], [0., 0., 2.], [0., 0., -1.], [2., 0., 1.]])
    ids, n, _ = _observe(points, np.eye(4), image, depth)
    assert n == 1 and ids.tolist() == [1, 0, 0, 0]
    assert not _observe(points, np.eye(4), image, depth*0)[0].any()
