"""Validate the optional relief scene with Sim's loaders and CPU ray caster."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.geometry import Wrist
from elesim_sim.simulation.lidar_geometry import LidarGeometry, _obj
from elesim_sim.simulation.scene_artifact import scene_floor_recipe, verify_scene_revision
from workbench.tests.system.slam_step_control import _target
from workbench.tests.system.slam_step_room import inspection_room
from workbench.tests.system.smoke_slam_sim_lidar import _scene, _snapshot


DATA = Path(__file__).resolve().parents[3]/"payload/data"


def test_independent_scene_preserves_plain_room_and_robot(tmp_path):
    plain = _scene(tmp_path, DATA)
    spec = inspection_room(tmp_path, DATA)
    assert replace(spec, scene_manifest=plain.scene_manifest, scene_revision=plain.scene_revision) == plain
    assert Path(spec.scene_manifest).parent == tmp_path/"inspection-room"
    assert spec.scene_revision != plain.scene_revision
    assert verify_scene_revision(plain.scene_manifest, plain.scene_revision).scene_id == "room"
    assert verify_scene_revision(spec.scene_manifest, spec.scene_revision).scene_id == "step_inspection_room"
    assert inspection_room(tmp_path/"other", DATA).scene_revision == spec.scene_revision
    with pytest.raises(FileExistsError):
        inspection_room(tmp_path, DATA)


def _mesh(spec):
    artifact = verify_scene_revision(spec.scene_manifest, spec.scene_revision)
    (item,) = artifact.objects
    return _obj(item.mesh_file)


def test_only_plain_floor_in_arm_and_body_corridor(tmp_path):
    spec = inspection_room(tmp_path, DATA)
    assert scene_floor_recipe(spec.floor, spec.scene_manifest) == (True, spec.scene_revision)
    triangles = _mesh(spec).triangles
    np.testing.assert_allclose(triangles.min(axis=(0, 1)), [-1.7, -1.4, 0.])
    np.testing.assert_allclose(triangles.max(axis=(0, 1)), [2., 1.5, 1.8])
    x, y, z = triangles.transpose(2, 0, 1)
    # Entire triangles must be outside the open volume, including chords
    # between vertices on opposite sides. Preserve the rear wall and ceiling.
    assert np.all((x == -1.7).all(1) | (z == 1.8).all(1) | (x >= 1.72).all(1)
                  | (y >= 1.).all(1) | (y <= -1.).all(1))
    assert not np.any((z == 0.).all(1))


def test_thinned_go2_scan_sees_both_asymmetric_sides_and_front(tmp_path):
    spec = inspection_room(tmp_path, DATA)
    sensor = LidarGeometry(spec, stride=4)
    # Use the deployed arm/leg assembly, without the smoke test's foreground box.
    sample = replace(_snapshot(spec, 1, 0), mock_asset_id="")
    returns = sensor.scan(sample)
    mount = sensor.body_from_lidar
    x, y, z = (returns @ mount[:3, :3].T + mount[:3, 3] + sample.root_pos).T
    assert np.sum(abs(z) < 1e-5) > 100
    assert np.sum(abs(y+1.09) < 1e-5) >= 10
    assert np.sum(abs(y-1.16) < 1e-5) >= 10
    assert np.sum((x > 1.72) & (x < 1.99)) >= 20


@pytest.mark.parametrize("arm_time", [0., 2.])
@pytest.mark.parametrize("travel", [0., .3, .65])
def test_wrist_sees_relief_across_image_at_both_arm_extremes(tmp_path, arm_time, travel):
    spec = inspection_room(tmp_path, DATA)
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    wrist = Wrist(DATA/"models/arm/default.json", DATA/"calibration/cameras/zed_mini.hand_eye.json", plate)
    home = np.array([-.12, 0., np.deg2rad(-34.), np.deg2rad(34.)])
    camera = wrist(_target(home, arm_time))
    origin = camera[:3, 3] + spec.robot_pos + [travel, 0., 0.]

    # Remote Sim uses 16:9 and a 60 degree vertical FOV. Sample the static
    # scene alone, without presuming Genesis lighting or hand occlusion.
    v, u = np.mgrid[-1.:1.:90j, -1.:1.:160j]
    extent = np.tan(np.pi/6)
    local = np.column_stack((u.ravel()*extent*16/9, v.ravel()*extent, np.ones(u.size)))
    rays = local @ camera[:3, :3].T
    ranges = _mesh(spec)(origin, rays)
    x, y, _ = (origin + ranges[:, None]*rays).T
    relief = (x > 1.72) & (x < 1.999) & (abs(y) < 1.35)
    assert relief.mean() > .2
    assert len(np.unique(x[relief].round(2))) >= 12
    for section in np.array_split(relief.reshape(u.shape), 3, axis=1):
        assert section.mean() > .08
