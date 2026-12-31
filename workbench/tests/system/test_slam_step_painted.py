"""Inspect the textured straight vent in the normal Sim and Pilot readers."""
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from elesim_pilot.slam.texture import render_texture
from elesim_sim.simulation.environment_collision import _split_shells
from elesim_sim.simulation.lidar_geometry import LidarGeometry, _obj
from elesim_sim.simulation.scene_artifact import scene_floor_recipe, verify_scene_revision
from workbench.tests.system.slam_step_painted import _geometry, painted_room
from workbench.tests.system.slam_step_vent import vent_room
from workbench.tests.system.smoke_slam_sim_lidar import _snapshot


DATA = Path(__file__).resolve().parents[3]/"payload/data"


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    root = tmp_path_factory.mktemp("painted")
    original = vent_room(root, DATA)
    spec = painted_room(root, DATA)
    return root, original, spec, verify_scene_revision(spec.scene_manifest, spec.scene_revision)


def test_separate_synthetic_revision_preserves_the_original_vent(room, tmp_path):
    root, original, spec, artifact = room
    assert original.scene_revision == "91e5cff240ca6e083a60c7b216eafef715174667f21fc17afe01800e6057e74d"
    assert replace(spec, scene_manifest=original.scene_manifest, scene_revision=original.scene_revision) == original
    assert Path(spec.scene_manifest) == root/"painted-room/scene.json"
    assert scene_floor_recipe(True, spec.scene_manifest) == (False, spec.scene_revision)
    scene = json.loads(Path(spec.scene_manifest).read_text())
    assert scene["schema_version"] == 2 and artifact.scene_id == "synthetic_painted_vent"
    np.testing.assert_array_equal(scene["world_from_map"], np.eye(4))
    assert not any(artifact.observed_file.read_bytes())
    assert painted_room(tmp_path, DATA).scene_revision == spec.scene_revision
    with pytest.raises(FileExistsError):
        painted_room(root, DATA)


def test_visual_and_collision_share_raised_sill_clearance_and_floor(room):
    _, _, _, artifact = room
    shells = _split_shells(artifact.collision_file.read_bytes())
    assert shells.count(b"o shell_") == 21
    for path in (artifact.visual_file, artifact.collision_file):
        mesh = _obj(path)
        down = np.array([[0., 0., -1.]])
        np.testing.assert_allclose(mesh(np.array([0., 0., .32]), down), [.32])
        for x in (.841, .88627, 1.5, 2.139):
            rays = np.vstack((np.eye(3), -np.eye(3)))
            ranges = mesh(np.array([x, 0., .51]), rays)
            np.testing.assert_allclose(ranges, [2.14-x, .17, .15, x+1.7, .17, .15])
        for z, distance in ((.359, .84), (.361, 2.14), (.659, 2.14), (.661, .84)):
            np.testing.assert_allclose(mesh(np.array([0., 0., z]), np.array([[1., 0., 0.]])), [distance])


def test_sill_occludes_more_of_the_duct_but_keeps_room_returns(room):
    _, original, spec, _ = room

    def scan(recipe):
        sensor = LidarGeometry(recipe, stride=4)
        sample = replace(_snapshot(recipe, 1, 0), mock_asset_id="")
        joints = tuple(-.125 if name == "j_plate_housing" else value
                       for name, value in zip(recipe.robot_joint_names, sample.robot_joint_positions))
        returns = sensor.scan(replace(sample, robot_joint_positions=joints))
        mount = sensor.body_from_lidar
        return returns @ mount[:3, :3].T + mount[:3, 3] + sample.root_pos

    before, after = scan(original), scan(spec)
    assert 0 < np.sum(after[:, 0] > .88) < np.sum(before[:, 0] > .88)
    np.testing.assert_allclose(before[before[:, 0] < .83], after[after[:, 0] < .83], atol=1e-6)
    assert np.isclose(after[:, 2], 0., atol=1e-5).sum() > 100


def test_upright_inlet_camera_sees_distinct_sides_and_distance_bands(room):
    _, _, _, artifact = room
    v, f, uv = _geometry()
    image = cv2.imread(str(artifact.atlas_file))
    assert image.shape == (2048, 2048, 3)
    pose = np.eye(4)
    pose[:3, :3] = ((0., 0., 1.), (-1., 0., 0.), (0., -1., 0.))
    pose[:3, 3] = [.84, 0., .51]
    k = np.array([[230., 0., 240.], [0., 230., 135.], [0., 0., 1.]])
    # A preview of the synthetic artwork. No observations enter the map.
    bgr, valid = render_texture(v, f, image, uv, np.ones(len(f), bool), k, pose, (270, 480))
    assert valid.all()
    blue, green, red = cv2.split(bgr.astype(np.int16))
    assert ((blue-green > -20) & (blue-red > 70))[:, :210].sum() > 500
    assert ((red-blue > 110) & (red-green > 90))[:, 270:].sum() > 500
    assert ((green-blue > 100) & (red-green > 35))[160:, :].sum() > 500
    # A 20 cm station projects at 230 * .17 / .20 pixels either side.
    for sign in (-1., 1.):
        station, clear = (round(240+sign*230*.17/m) for m in (.20, .24))
        assert bgr[135, station].mean() < 65 < bgr[135, clear].mean()
