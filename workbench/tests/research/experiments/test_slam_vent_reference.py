"""The presentation OBJ reproduces the analytical fixture, without any SLAM input."""
import json

import cv2
import numpy as np
import pytest

from elesim_pilot.slam.texture import render_texture
from elesim_protocol.environment_artifact import MATERIAL, _png, _visual
from workbench.research.experiments.slam.pipe import _duct, trajectory
from workbench.research.experiments.slam.room import pose
from workbench.research.experiments.slam.vent_reference import _industrial, build_reference


def _fixture(root, room, seed):
    directory = root/"evaluation"
    directory.mkdir(parents=True)
    (directory/"parameters.json").write_text(json.dumps(dict(case="pipe", seed=seed)))
    np.savez(directory/"truth.npz", boxes=room.boxes)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    # Non-default seed catches a renderer hard-coding the published example.
    directory = tmp_path_factory.mktemp("vent")
    source = directory/"fixture"
    room = _duct(31)
    _fixture(source, room, 31)
    obj = build_reference(source, directory/"render")
    assert obj.is_absolute()
    assert (obj.parent/"environment.mtl").read_bytes() == MATERIAL
    png = obj.parent/"atlas_000.png"
    _png(png.read_bytes())
    atlas = cv2.imread(str(png))
    vertices, faces = _visual(obj.read_bytes())
    uv = np.array([line.split()[1:] for line in obj.read_text().splitlines()
                   if line.startswith("vt ")], float).reshape(-1, 3, 2)
    return room, source, obj, (vertices, faces, atlas, uv, np.ones(len(faces), bool))


def test_world_placement_and_all_six_faces_of_every_box(reference):
    room, _, _, (vertices, faces, atlas, uv, _) = reference
    np.testing.assert_allclose(vertices.min(0), [-2.9, -2., 0.])
    np.testing.assert_allclose(vertices.max(0), [3.5, 2.6, 2.67])
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()/2
    x, y, z = (room.boxes[:, 1] - room.boxes[:, 0]).T
    assert area == pytest.approx(2*np.sum(x*y + y*z + z*x))
    assert uv.min() > 0 and uv.max() < 1
    # Periodic duplicates and the six faces of each plate share atlas space.
    unique_tiles = len(set(map(id, room.tiles)))
    assert unique_tiles == 46
    assert atlas.shape[0]*atlas.shape[1] < 1.25*unique_tiles*512**2


@pytest.mark.parametrize("camera", [
    # The two end poses of the rolled ZED left camera in the body frame.
    pose((.76127, -.04332, .14794), (np.pi/2, 0., np.pi/2)),
    pose((.89127, -.04332, .14794), (np.pi/2, 0., np.pi/2)),
    # Wall from outside the duct, room floor and furniture, outer shell
    # across a periodic seam, then the back side of the cap.
    pose((.7, -.125, .1), (0., 1.5, 0.)),
    pose((-.45, .26, .2), (0., -1.6, .72)),
    pose((-.45, -.44, .2)),
    pose((2.45, .15, .4), (0., -1.5, 0.)),
])
def test_loaded_obj_matches_analytical_rays_in_depth_and_bgr(reference, camera):
    room, _, _, mesh = reference
    K = np.array([[135., 0., 79.5], [0., 135., 59.5], [0., 0., 1.]])
    expected, depth = room.camera(camera, K, (120, 160))
    world = pose((0., 0., .32)) @ camera
    actual, valid, inverse_depth = render_texture(*mesh, K, world, (120, 160), return_inverse_depth=True)
    assert valid.all()
    np.testing.assert_allclose(1/inverse_depth, depth, atol=1e-5)
    # Absolute atlas coordinates and local wrapped texture coordinates
    # occasionally land on opposite sides of an OpenCV interpolation bin.
    assert np.abs(actual.astype(float) - expected).mean() < .01


def test_rejects_foreign_geometry_and_preserves_existing_assets(reference, tmp_path):
    room, source, obj, _ = reference
    before = obj.read_bytes()
    with pytest.raises(FileExistsError):
        build_reference(source, obj.parent)
    assert obj.read_bytes() == before
    with pytest.raises(ValueError, match="separate"):
        build_reference(source, source/"render")
    assert not (source/"render").exists()
    other = tmp_path/"changed"
    _fixture(other, room, 31)
    np.savez(other/"evaluation/truth.npz", boxes=room.boxes[:-1])
    with pytest.raises(ValueError, match="geometry"):
        build_reference(other, tmp_path/"output")
    assert not (tmp_path/"output").exists()


def test_industrial_preserves_every_texel_on_duct_and_inlet(reference):
    base = reference[0]
    room = _duct(31)
    _industrial(room, 31)
    for index, (before, after) in enumerate(zip(base.tiles, room.tiles, strict=True)):
        if 6 <= index//6 <= 10:
            np.testing.assert_array_equal(before, after)
        else:
            assert not np.array_equal(before, after)


def test_industrial_changes_exterior_only_in_exported_reference(reference, tmp_path):
    _, source, plain, (vertices, faces, atlas, uv, observed) = reference
    obj = build_reference(source, tmp_path/"dressed", industrial=True)
    assert obj.name == plain.name
    assert obj.read_bytes() == plain.read_bytes()
    assert (obj.parent/"environment.mtl").read_bytes() == MATERIAL
    changed = cv2.absdiff(atlas, cv2.imread(str(obj.parent/"atlas_000.png")))
    assert np.any(changed)

    # Project the absolute difference at every straight-arm exposure. The
    # measured slide is parallel to world X and the left lens is inverted.
    K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
    for q in trajectory(straight=True):
        eye = pose((.89127+q[0], -.04332, .46794), (np.pi/2, 0., np.pi/2))
        difference, valid = render_texture(vertices, faces, changed, uv, observed, K, eye, (240, 320))
        assert valid.all()
        assert not difference.any()
    # A wider view from outside the mouth must actually see the new paint.
    wide = pose((-.3, 0., .52), (np.pi/2, 0., np.pi/2))
    difference, valid = render_texture(vertices, faces, changed, uv, observed, K, wide, (240, 320))
    assert np.mean(valid & np.any(difference > 12, axis=2)) > .2
