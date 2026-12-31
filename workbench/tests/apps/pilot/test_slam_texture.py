"""Map geometry and calibrated RGB projection, including LiDAR-only ranges."""
import cv2
import numpy as np
import pytest

from elesim_pilot.slam.surface import build_surface
from elesim_pilot.slam.texture import bake_texture, render_texture, write_textured_obj


K = np.array([[70., 0., 41.], [0., 75., 37.], [0., 0., 1.]])
PLANE = np.array([[-.35, -.35, 1.], [-.35, .35, 1.], [.35, .35, 1.], [.35, -.35, 1.]])
FACES = np.array([[0, 1, 2], [0, 2, 3]])


def image():
    y, x = np.indices((80, 90))
    return np.stack((2*x, 3*y, 210 - x - y), axis=2).astype(np.uint8)


def test_preserves_shelves_walls_and_unknown_spans():
    x, y = np.mgrid[-10:11, -8:9].reshape(2, -1) * .04
    flat = np.column_stack((x, y, x * 0))
    flat = flat[np.abs(x) > .1]
    wall = np.column_stack((np.ones(len(y)), y, x))
    points = np.vstack((flat, flat + [0., 0., .45], wall))
    origins = np.broadcast_to([0., 0., 1.3], points.shape)
    v, f = build_surface(points, sensor_origins=origins)
    t = v[f]
    # Two surfaces at the same XY must not collapse into a height map.
    for z in (0., .45):
        on_plane = np.isclose(t[:, :, 2], z).all(axis=1)
        assert on_plane.sum() >= 400
        assert np.all(np.abs(t[on_plane, :, 0].mean(1)) > .1)
    assert np.isclose(t[:, :, 0], 1).all(axis=1).sum() >= 500
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert np.all(np.sum(normals * (origins[0] - t.mean(1)), axis=1) > 0)
    assert np.max(np.linalg.norm(t[:, [1, 2, 0]] - t, axis=2)) < .13


def test_surface_rejects_degenerate_input():
    with pytest.raises(ValueError, match="finite"):
        build_surface([[0, 0, 0], [1, 0, 0], [0, 1, np.nan]])
    with pytest.raises(ValueError, match="supported"):
        build_surface(np.column_stack([np.arange(10) * .04, np.zeros((10, 2))]))


def test_heldout_pose_uv_and_bgr_roundtrip(tmp_path):
    # A held-out lateral camera shift changes x by seven pixels.
    data = bake_texture(PLANE, FACES, [(image(), K, np.eye(4), None)])
    atlas, uv, observed = data
    assert observed.tolist() == [True, True]
    assert uv.min() > 0 and uv.max() < 1
    pose = np.eye(4)
    pose[0, 3] = .1
    render, mask = render_texture(PLANE, FACES, *data, K, pose, (80, 90))
    assert mask[20:53, 13:55].all()
    np.testing.assert_allclose(render[mask], np.roll(image(), -7, axis=1)[mask], atol=1)
    obj = write_textured_obj(tmp_path, PLANE, FACES, atlas, uv)
    assert obj.read_text().splitlines()[-2:] == ["f 1/1 2/2 3/3", "f 1/4 3/5 4/6"]
    assert "map_Kd atlas_000.png" in (tmp_path / "environment.mtl").read_text()
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "atlas_000.png")), atlas)
    with pytest.raises(FileExistsError):
        write_textured_obj(tmp_path, PLANE, FACES, atlas, uv)


def test_occluders_mask_and_unseen_geometry_are_not_painted():
    # The second layer has exactly the same projection but twice the z.
    v = np.vstack((PLANE, PLANE * 2))
    f = np.vstack((FACES, FACES + 4))
    source = image()
    source[25:38, 23:35] = [255, 0, 255]
    valid = np.ones(source.shape[:2], dtype=bool)
    valid[25:38, 23:35] = False
    first = (source, K, np.eye(4), valid)
    tex, _, seen = bake_texture(v, f, [first])
    assert not seen[0] and not seen[2:].any()
    assert not np.any(tex[:, :, 0] > 180)
    # Another frame can supply the missing colours but not the hidden wall.
    tex, _, seen = bake_texture(v, f, [first, (image(), K, np.eye(4), None)])
    assert seen.tolist() == [True, True, False, False]
    assert np.all(tex[tex.shape[0] // 2:] == 127)
    assert not np.any(tex[:, :, 0] > 180)


def test_separate_occluder_blocks_only_hidden_texels_until_another_view():
    # Both meshes are in map coordinates, one metre to the right of the origin.
    pose = np.eye(4)
    pose[0, 3] = 1.
    target = PLANE + pose[:3, 3]
    wall = PLANE * .5
    wall[:, 0] = np.minimum(wall[:, 0], 0)
    blocker = (wall + pose[:3, 3], FACES[:, ::-1])
    source = np.full_like(image(), 35)
    source[:, :42] = 255  # Projected foreground, including the boundary at x=41.
    view = (source, K, pose, None)
    atlas, uv, seen = bake_texture(target, FACES, [view], occluder=blocker)
    assert uv.shape == (2, 3, 2)
    assert seen.tolist() == [False, False]
    assert np.unique(atlas).tolist() == [35, 127]

    # A wider view from the right now sees the entire target past the wall.
    other = pose.copy()
    other[0, 3] += .4
    wide = K.copy()
    wide[0, 0] = 42.
    second = (np.full_like(source, 80), wide, other, None)
    atlas, _, seen = bake_texture(target, FACES, [view, second], occluder=blocker)
    assert seen.all()
    assert np.unique(atlas).tolist() == [35, 80]


def test_separate_occluder_respects_depth_and_mesh_limits():
    views = [(image(), K, np.eye(4), None)]
    atlas, _, seen = bake_texture(PLANE, FACES, views, occluder=(PLANE * .5, FACES))
    assert not seen.any() and np.all(atlas == 127)
    behind = bake_texture(PLANE, FACES, views, occluder=(PLANE * 2, FACES))
    for actual, expected in zip(behind, bake_texture(PLANE, FACES, views)):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="invalid texture mesh"):
        bake_texture(PLANE, FACES, [], occluder=(PLANE, FACES + 1))


def test_sloping_plane_and_back_face_rejection():
    plane = PLANE.copy()
    plane[:, 2] += plane[:, 0] * .6
    view = (image(), K, np.eye(4), None)
    data = bake_texture(plane, FACES, [view])
    render, mask = render_texture(plane, FACES, *data, K, np.eye(4), (80, 90))
    assert mask.sum() > 2000
    np.testing.assert_allclose(render[mask], image()[mask], atol=1)
    _, _, seen = bake_texture(plane, FACES[:, ::-1], [view])
    assert not seen.any()


def test_unpainted_near_surface_still_occludes_the_painted_background():
    data = bake_texture(PLANE, FACES, [(image(), K, np.eye(4), None)])
    _, valid, depth = render_texture(PLANE, FACES, data[0], data[1], np.zeros(len(FACES), bool),
                                     K, np.eye(4), (80, 90), return_inverse_depth=True)
    _, far, z = render_texture(PLANE*2, FACES, *data, K, np.eye(4), (80, 90),
                               return_inverse_depth=True)
    assert far.any() and not valid.any()
    assert np.all(depth[far] > z[far])
    assert depth[0, 0] == 0 and z[0, 0] == 0
