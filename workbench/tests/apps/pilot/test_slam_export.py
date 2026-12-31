"""Pilot environment publication and visual/physical frame agreement."""
import json

import numpy as np
import pytest

from elesim_pilot.slam.export import export_environment, filter_patches
from elesim_pilot.slam.surface import build_surface
from elesim_protocol.environment_artifact import EnvironmentArtifact
from elesim_protocol.scene_artifact import SceneArtifact, validate_obj


def _scene(target, **changes):
    x, y = np.mgrid[-6:7, -4:5].reshape(2, -1) * .04
    points = np.column_stack((x, y, x * 0))
    points = np.vstack((points[x < -.06], points[x > .06],
                        np.column_stack((np.full(len(x), .7), y, x + .3))))
    vertices, faces = build_surface(points, sensor_origins=[0., 0., 1.])
    uv = np.repeat([[[.1, .1], [.8, .1], [.8, .9]]], len(faces), 0)
    atlas = np.full((16, 16, 3), [23, 45, 67], np.uint8)
    transform = np.array([[0., -1., 0., .1], [1., 0., 0., .2], [0., 0., 1., .3], [0., 0., 0., 1.]])
    body = np.stack((np.eye(4), np.eye(4)))
    body[1, 0, 3] = .05
    camera = body.copy()
    camera[:, 2, 3] = .4
    options = dict(world_from_map=transform, trajectory=body, calibration_id="calibration-1",
                   camera_trajectory=camera, timestamps=[.01, .03], sensor="lidar", map_revision=4)
    options.update(changes)
    return export_environment(target, vertices, faces, atlas, uv, np.ones(len(faces), bool), **options)


def test_static_environment_preserves_gaps_and_applies_world_alignment_once(tmp_path):
    manifest = _scene(tmp_path / "map")
    env = EnvironmentArtifact.load(manifest)
    assert env.map_revision == 4 and env.sensor == "lidar"
    assert len(env.revision) == 64
    path = json.loads(env.trajectory_file.read_text())
    np.testing.assert_allclose(np.array(path["world_from_body"])[1, :3, 3], [.1, .25, .3])
    np.testing.assert_allclose(np.array(path["world_from_camera"])[1, :3, 3], [.1, .25, .7])
    assert path["timestamps"] == [.01, .03]
    visual_count = len(env.observed_file.read_bytes())
    vertex_count, face_count = validate_obj(env.collision_file.read_bytes())
    assert 2*visual_count < face_count < 8*visual_count
    verts = np.array([list(map(float, line.split()[1:]))
                      for line in env.collision_file.read_text().splitlines() if line.startswith("v ")])
    assert len(verts) == vertex_count
    # The measured floor and its backing lie at z .30 and .29. The gap
    # between the two floor panels survives the 90 degree rotation.
    assert np.min(verts[:, 2]) == pytest.approx(.29)
    assert np.all(np.abs(verts[:, 1] - .2) >= .079)
    with pytest.raises(ValueError):
        SceneArtifact.load(manifest)
    with pytest.raises(FileExistsError):
        _scene(tmp_path / "map")


@pytest.mark.parametrize("changes", [
    {"world_from_map": np.diag([-1., 1., 1., 1.])},
    {"timestamps": [.1, .1]},
    {"camera_trajectory": np.eye(4)[None]},
    {"sensor": "unknown"},
])
def test_failed_export_never_publishes_a_partial_revision(tmp_path, changes):
    with pytest.raises(ValueError):
        _scene(tmp_path / "bad", **changes)
    assert not list(tmp_path.iterdir())


def test_area_filter_only_removes_complete_isolated_patches():
    # Two triangles with opposite shared edge traversal form one sheet.
    # The tiny third triangle shares a single point. It must remain separate.
    v = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                  [1.1, 1., 0.], [1., 1.1, 0.]])
    f = np.array([[0, 1, 2], [2, 3, 0], [2, 4, 5]])
    (all_v, all_f), unfiltered = filter_patches(v, f, np.eye(4), 0.)
    assert (all_v is v and all_f is f and unfiltered['kept_patches'] == 2)
    (vertices, faces), report = filter_patches(v, f, np.eye(4), .75)
    np.testing.assert_array_equal(vertices[faces], v[f[:2]])
    assert report['omitted_area_m2'] == pytest.approx(.005)
    assert report['kept_patches'] == report['omitted_faces'] == 1
    for bad in [True, -1., np.nan, 2.]:
        with pytest.raises(ValueError):
            filter_patches(v, f, np.eye(4), bad)
