"""Local surface fitting must not bridge holes, flip faces or hide steps."""
import numpy as np
import pytest

from elesim_pilot.slam import ground


def _grid():
    x, y = np.mgrid[-6:7, -6:7].reshape(2, -1)*.025
    return np.column_stack((x, y, .05*x-.03*y))


def _mesh():
    vertices = np.array([[-.08, -.08, .01], [.08, -.08, .02],
                         [-.08, .08, -.02], [.08, .08, .01]])
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    return vertices, faces


def _smooth(vertices, faces, points):
    origins = np.zeros_like(points)
    origins[:, 2] = .4
    return ground.smooth_ground(vertices, faces, points, origins, .065, np.eye(3))


def test_no_new_faces_or_xy_motion_on_a_slope():
    vertices, faces = _mesh()
    points = _grid()
    (result, indices), report = _smooth(vertices, faces, points)
    assert report["adjusted"] == 4
    np.testing.assert_array_equal(indices, faces)
    np.testing.assert_array_equal(result[:, :2], vertices[:, :2])
    np.testing.assert_allclose(result[:, 2], .05*result[:, 0]-.03*result[:, 1], atol=1e-9)
    np.testing.assert_array_equal(vertices, _mesh()[0])


@pytest.mark.parametrize("width", [0., .05, .15])
def test_thin_ridge_or_step_retained(width):
    points = _grid()
    points[:, 2] = np.where((points[:, 0] >= 0) & (points[:, 0] <= width), .015, 0.)
    assert ground._fit(points) == 0.
    assert ground._fit(points - [0., 0., .015]) == 0.


def test_no_extrapolation_or_vertical_sheet_edit():
    p = _grid()
    assert ground._fit(p[p[:, 1] >= 0]) == 0.
    assert ground._fit(p[:10]) == 0.
    vertices, faces = _mesh()
    v = np.vstack((vertices, vertices[0]+[0., 0., .2]))
    (res, _), _ = _smooth(v, np.vstack((faces, [0, 1, 4])), p)
    np.testing.assert_array_equal(res[[0, 1, 4]], v[[0, 1, 4]])


def test_recheck_visibility_after_rolling_back_a_shared_vertex(monkeypatch):
    vertices, faces = _mesh()
    passes = []

    def veto(v, f, *args):
        passes.append(len(f))
        return np.arange(len(f)) != 0

    monkeypatch.setattr(ground, "unobstructed_faces", veto)
    (result, _), report = _smooth(vertices, faces, _grid())
    assert passes == [2, 1]
    assert report["adjusted"] == 0
    np.testing.assert_array_equal(result, vertices)


@pytest.mark.parametrize("step", [False, True])
def test_preserve_repeated_noisy_height_jump(step):
    x, y = np.mgrid[-10:11, -10:11].reshape(2, -1)*.03
    z = np.random.default_rng(1701).normal(0., .003, len(x))
    z += .015 * ((x >= 0) if step else (x == 0))
    points = np.column_stack((x, y, z))
    a = np.arange(len(x)).reshape(21, 21)[:-1, :-1].ravel()
    faces = np.vstack([np.column_stack((a, a+21, a+22)), np.column_stack((a, a+22, a+1))])
    (result, _), _ = _smooth(points, faces, points)
    assert np.median(result[x == 0, 2] - result[x == -.03, 2]) > .012
