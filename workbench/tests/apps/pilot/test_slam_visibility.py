"""An actual range segment can contradict a locally plausible surface bridge."""
import numpy as np
import pytest

from elesim_pilot.slam.surface import build_surface
from elesim_pilot.slam.visibility import unobstructed_faces


SQUARE = np.array([[-.02, -.02, 1.], [.02, -.02, 1.], [.02, .02, 1.], [-.02, .02, 1.]])
FACES = np.array([[0, 1, 2], [2, 3, 0]])


def test_one_beam_in_a_void_prevents_closing_both_incident_triangles():
    # A voxel-wide opening with four nearby corners. This ray travels
    # exactly through the shared edge and must not leave a diagonal crack.
    hits = np.vstack((SQUARE, [0., 0., 2.]))
    keep = unobstructed_faces(SQUARE, FACES, [0., 0., 0.], hits, .04)
    assert not keep.any()
    assert unobstructed_faces(SQUARE, FACES, [0., 0., 0.], SQUARE, .04).all()


def test_repeated_single_return_and_endpoint_do_not_vote_as_a_patch():
    # The endpoint is only just beyond the depth tolerance. It cannot
    # count towards the four distinct samples supporting the nearer sheet.
    hits = np.vstack((SQUARE[:3], SQUARE[:1].repeat(4, axis=0), [-.019, -.019, 1.042]))
    keep = unobstructed_faces(SQUARE, FACES[:1], [0., 0., 0.], hits, .04)
    assert not keep[0]


def test_sheet_supported_by_direct_hits_survives_contradictory_far_measurement():
    grid = np.mgrid[-3:4, -3:4].reshape(2, -1).T * .04
    hits = np.vstack((np.column_stack((grid, np.ones(len(grid)))), [0., 0., 2.]))
    assert unobstructed_faces(SQUARE, FACES, [0., 0., 0.], hits, .04).all()


def test_segment_uses_individual_origin_and_stops_at_first_return():
    origins = np.array([[.2, 0., 0.], [.8, 0., 0.]])
    hits = np.array([[-.2, 0., 2.], [.1, 0., 2.]])
    assert not unobstructed_faces(SQUARE, FACES, origins, hits, .04).any()
    assert unobstructed_faces(SQUARE, FACES, origins[::-1], hits, .04).all()
    for z in (0., .5, 1., 1.01):
        assert unobstructed_faces(SQUARE, FACES, np.zeros(3), [[0., 0., z]], .04).all()


@pytest.mark.parametrize("voxel", [.07, .10])
def test_moving_sensor_leaves_an_aperture_open_after_voxel_averaging(voxel):
    x, y = np.mgrid[-10:11, -10:11].reshape(2, -1) * .04
    wall = np.column_stack((x, y, np.ones(len(y))))[(abs(x) > .055) | (abs(y) > .055)]
    hits = np.vstack((wall, [0., 0., 2.]))
    eyes = np.zeros_like(hits)
    eyes[:-1, 0] = np.linspace(-.2, .2, len(wall))

    def covers_center(vertices, faces):
        tri = vertices[faces]
        edges = np.roll(tri, -1, axis=1) - tri
        side = np.cross(edges, -tri)[..., 2]
        return ((side >= -1e-9).all(axis=1) | (side <= 1e-9).all(axis=1)).any()

    # The support and edge-length tests alone permit interpolation here.
    assert covers_center(*build_surface(hits, voxel_m=voxel))
    vertices, faces = build_surface(hits, sensor_origins=eyes, voxel_m=voxel)
    assert len(faces) > 80
    assert not covers_center(vertices, faces)


def test_many_independent_rays_match_analytic_plane_intersections():
    # Disconnected triangles at different heights exercise an odd number
    # of leaves, back faces, moving origins and a final partial ray batch.
    rng = np.random.default_rng(57)
    centers = rng.uniform([-2., -2., .3], [2., 2., 1.9], (137, 3))
    vertices = centers[:, None] + [[0., 0., 0.], [.07, 0., 0.], [0., .07, 0.]]
    faces = np.arange(len(centers)*3).reshape(-1, 3)
    faces[::2] = faces[::2, ::-1]
    origins = rng.uniform([-1., -1., 0.], [1., 1., .1], (16500, 3))
    hits = rng.uniform([-2., -2., 2.], [2., 2., 2.1], origins.shape)
    expected = []
    for center in centers:
        t = (center[2] - origins[:, 2]) / (hits[:, 2] - origins[:, 2])
        x, y = (origins[:, :2] + (hits[:, :2]-origins[:, :2])*t[:, None] - center[:2]).T
        expected.append(not ((x >= 0) & (y >= 0) & (x+y <= .07)).any())
    assert 0 < sum(expected) < len(centers)
    got = unobstructed_faces(vertices.reshape(-1, 3), faces, origins, hits, .01)
    np.testing.assert_array_equal(got, expected)
