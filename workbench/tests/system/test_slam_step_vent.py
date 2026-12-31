"""CPU checks of the shared fixed-base duct, without a Genesis solver."""
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.geometry import Wrist
from elesim_sim.simulation.lidar_geometry import LidarGeometry, _obj
from elesim_sim.simulation.scene_artifact import scene_floor_recipe, verify_scene_revision
from workbench.tests.system.slam_step_vent import LOOK_AT, OBSERVER, vent_room
from workbench.tests.system.smoke_slam_sim_lidar import _snapshot


DATA = Path(__file__).resolve().parents[3]/"payload/data"


@pytest.fixture
def scene(tmp_path):
    spec = vent_room(tmp_path, DATA)
    artifact = verify_scene_revision(spec.scene_manifest, spec.scene_revision)
    return spec, {item.object_id: item.mesh_file for item in artifact.objects}


def test_repeatable_recipe_and_closed_duct_solid(scene, tmp_path):
    spec, objects = scene
    assert set(objects) == {"room", "duct"}
    assert scene_floor_recipe(spec.floor, spec.scene_manifest) == (True, spec.scene_revision)
    assert vent_room(tmp_path/"second", DATA).scene_revision == spec.scene_revision
    with pytest.raises(FileExistsError):
        vent_room(tmp_path, DATA)

    # Check the original faces. Sim's BVH internally pads the leaf array.
    faces = (s.split()[1:] for s in objects["duct"].read_text().splitlines() if s.startswith("f "))
    edges = Counter((f[i-1], f[i]) for f in faces for i in range(3))
    assert edges and all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())
    assert _obj(objects["duct"]).triangles[:, :, 0].min() == .84
    x, y, z = _obj(objects["room"]).triangles.transpose(2, 0, 1)
    assert np.all((x == -1.7).all(1) | (y == -1.4).all(1) | (y == 1.5).all(1) | (z == 1.8).all(1))


def test_open_mouth_constant_cross_section_and_closed_end(scene):
    _, objects = scene
    duct = _obj(objects["duct"])
    axial = np.array([[1., 0., 0.]])
    for y in (-.169, 0., .169):
        for z in (.291, .475, .659):
            np.testing.assert_allclose(duct(np.array([0., y, z]), axial), [2.14])
    for y, z in ((-.171, .475), (.171, .475), (0., .289), (0., .661)):
        np.testing.assert_allclose(duct(np.array([0., y, z]), axial), [.84])
    for x in (.841, .88627, 1.5, 2.139):
        hits = duct(np.array([x, 0., .475]), np.vstack((np.eye(3), -np.eye(3))))
        np.testing.assert_allclose(hits, [2.14-x, .17, .185, np.inf, .17, .185])


@pytest.mark.parametrize("slide, lens_x", [(-.125, .76627), (-.005, .88627)])
def test_wrist_sees_four_inner_faces_and_cap_across_insertion(scene, slide, lens_x):
    spec, objects = scene
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    wrist = Wrist(DATA/"models/arm/default.json", DATA/"calibration/cameras/zed_mini.hand_eye.json", plate)
    camera = wrist(np.array([slide, 0., 0., 0.]))
    origin = camera[:3, 3] + spec.robot_pos
    np.testing.assert_allclose(origin, [lens_x, -.04332, .46794], atol=1e-6)
    np.testing.assert_allclose(camera[:3, 2], [1., 0., 0.], atol=1e-6)

    # Sample the remote 16:9 camera frustum against the fixture only.
    v, u = np.mgrid[-1.:1.:45j, -1.:1.:81j]
    extent = np.tan(np.deg2rad(spec.hand_eye_fov_deg/2))
    local = np.column_stack((u.ravel()*extent*16/9, v.ravel()*extent, np.ones(u.size)))
    rays = local @ camera[:3, :3].T
    distance = _obj(objects["duct"])(origin, rays)
    x, y, z = (origin + distance[:, None]*rays).T
    assert np.isfinite(distance).all()
    assert x.min() > .84 and distance[len(distance)//2] == pytest.approx(2.14-lens_x)
    for coord, face in ((y, -.17), (y, .17), (z, .29), (z, .66), (x, 2.14)):
        assert np.isclose(coord, face).mean() > .01


def test_observer_frames_mouth_lens_and_claw_without_wall_occlusion(scene):
    spec, objects = scene
    assert (spec.observer_pos, spec.observer_lookat) == (OBSERVER, LOOK_AT)
    eye = np.asarray(OBSERVER)
    forward = np.asarray(LOOK_AT)-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    mouth = [(.84, y, z) for y in (-.17, .17) for z in (.29, .66)]
    lens = [(x, -.04332, .46794) for x in (.76627, .88627)]
    claw = [(.94, y, z) for y in (-.0509, .0269) for z in (.4955, .5455)]
    rays = np.asarray(mouth + lens + claw + [(.315, 0., .407)]) - eye
    half_height = (rays @ forward) * np.tan(np.deg2rad(spec.observer_fov_deg/2))
    assert np.all(abs(rays @ right) < half_height*16/9)
    assert np.all(abs(rays @ up) < half_height)
    for path in objects.values():
        assert np.all(_obj(path)(eye, rays) >= 1.-1e-8)


def test_sparse_body_lidar_sees_wall_and_partial_interior(scene):
    spec, _ = scene
    sensor = LidarGeometry(spec, stride=4)
    sample = replace(_snapshot(spec, 1, 0), mock_asset_id="")
    joints = tuple(-.125 if name == "j_plate_housing" else value
                   for name, value in zip(spec.robot_joint_names, sample.robot_joint_positions))
    returns = sensor.scan(replace(sample, robot_joint_positions=joints))
    mount = sensor.body_from_lidar
    x, y, z = (returns @ mount[:3, :3].T + mount[:3, 3] + sample.root_pos).T
    wall = np.isclose(x, .84)
    assert wall.sum() > 100 and np.isclose(z, 0., atol=1e-5).sum() > 100
    assert 0 < (x > .88).sum() < wall.sum()
    assert not np.any(wall & (abs(y) < .17) & (z > .29) & (z < .66))
