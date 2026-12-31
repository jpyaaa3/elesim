"""Image support is a hypothesis, and cannot replace a measured ray."""
import numpy as np
import pytest

from elesim_pilot.slam.guidance import project_ranges, propose


def test_project_transformed_optical_z_occlusion_and_near_shadow():
    extrinsic = np.eye(4)
    extrinsic[0, 3] = -1
    K = np.array([[2., 0., 3.], [0., 2., 2.], [0., 0., 1.]])
    points = [[2, 0, 2], [1.5, 0, 1], [1, 0, 2], [1, 0, .05],
              [1, 1, -1], [1, 2, 5], [1, 0, 0]]
    want = np.zeros((5, 7))
    want[2, 4] = 1
    for cloud in (points, points[::-1]):
        np.testing.assert_array_equal(project_ranges(cloud, extrinsic, K, want.shape), want)


def test_projection_pixel_centres_and_no_clamping():
    points = [[-.5, 0, 1], [-.5001, 1, 1], [3.49, 2.49, 1], [3.5, 1, 1],
              [1, -.51, 1], [1, 2.5, 1], [1.5, 1, 1]]
    z = project_ranges(points, np.eye(4), np.eye(3), (3, 4))
    assert np.argwhere(z).tolist() == [[0, 0], [1, 2], [2, 3]]


@pytest.mark.parametrize('cloud,T,K', [
    ([[0, 0, np.nan]], np.eye(4), np.eye(3)),
    ([[0, 1]], np.eye(4), np.eye(3)),
    ([[0, 0, 1]], np.diag([1, -1, 1, 1]), np.eye(3)),
    ([[0, 0, 1]], np.eye(4), np.diag([1, 0, 1])),
    ([[0, 0, 1]], np.eye(4), np.diag([1, 1, .1])),
])
def test_bad_projection_rejected(cloud, T, K):
    with pytest.raises(ValueError):
        project_ranges(cloud, T, K, (3, 4))


def _empty(n=48):
    return np.full((n, n, 3), 180, np.uint8), np.zeros((n, n), np.float32)


def test_perspective_interpolation_inside_triangle_only():
    image, z = _empty()
    y, x = np.indices(z.shape)
    truth = 1 / (1. + .005*x - .001*y)
    vertices = (np.array([5, 5, 25]), np.array([5, 25, 5]))
    z[vertices] = truth[vertices]
    original = z.copy()
    result = propose(image, z)
    inside = (x >= 5) & (y >= 5) & (x+y <= 30)
    np.testing.assert_array_equal(result.inferred_m > 0, inside & (z == 0))
    np.testing.assert_array_equal(result.patches, inside)
    np.testing.assert_allclose((result.inferred_m+z)[inside], truth[inside], atol=1e-6)
    np.testing.assert_array_equal(z, original)
    assert not propose(image, z, span_px=16).inferred_m.any()


def test_slot_between_samples_and_ambiguous_flat_paint():
    image, z = _empty()
    z[4::13, 4::13] = 1.
    image[:, 21:26] = 20
    plain = propose(image, z, guided=False)
    guided = propose(image, z)
    assert plain.inferred_m[23, 23] == 1
    assert not guided.inferred_m[:, 21:26].any()
    assert guided.patches[12, 12] and guided.patches[12, 37]
    assert guided.patches[12, 12] != guided.patches[12, 37]
    assert not np.any(guided.inferred_m[guided.boundaries | (z > 0)])
    assert not plain.boundaries.any()


def test_depth_disagreement_without_image_boundary():
    image, z = _empty()
    z[4::13, 4::13] = 1.
    z[:, 26:] *= 1.4
    result = propose(image, z)
    assert not result.inferred_m[:, 18:30].any()
    assert result.patches.max() == 2


def test_no_support_from_single_ray_or_collinear_samples():
    image, z = _empty()
    for i in range(8):
        result = propose(image, z)
        assert not result.inferred_m.any() and not result.patches.any()
        z[4, i] = 1.


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1., 101.])
def test_unsafe_ranges_rejected(bad):
    image, z = _empty()
    z[1, 1] = bad
    with pytest.raises(ValueError):
        propose(image, z)


def test_input_limits():
    image, z = _empty(160)
    for inputs in ((image[1:], z), (image, z.astype(int)), (image.astype(float), z),
                   (image, z + 1.), _empty(2)):
        with pytest.raises(ValueError):
            propose(*inputs)
