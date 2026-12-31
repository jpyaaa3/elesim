"""CPU-only tests of the installed Go2 geometry and local LiDAR output."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.simulation.lidar_geometry import LidarGeometry, _Mesh
from elesim_sim.vision.sim_camera.async_worker import (
    CameraRenderSpec, CameraStateSnapshot, movable_urdf_joint_names,
)
from workbench.tests.protocol.test_environment_artifact import fixture as environment_fixture


MODELS = Path(__file__).resolve().parents[4] / "payload/data/models"
ASSEMBLY = MODELS / "assemblies/zed-mini"
OBJECTS = MODELS / "objects"


def _spec(filename="robot.physics.urdf", **kwargs):
    path = str(ASSEMBLY / filename)
    return CameraRenderSpec(path, (0., 0., .32), (0., 0., 0.), False, False, .01,
                            (0., 0., -9.81), 4, robot_joint_names=movable_urdf_joint_names(path),
                            mock_assets=tuple(str(OBJECTS / f) for f in ("demo_box.obj", "cylinder_100mm.obj")),
                            **kwargs)


def _pose(spec, bend=0.):
    joints = []
    for name in spec.robot_joint_names:
        if "thigh" in name:
            joints.append(.8)
        elif "calf" in name:
            joints.append(-1.6)
        elif name.startswith("j_node") or name == "j_wedge_node0":
            joints.append(bend)
        else:
            joints.append(-.13 if name == "j_plate_housing" else 0.)
    return CameraStateSnapshot(2, 7, .07, root_pos=(0., 0., .32),
                               root_quat_wxyz=(1., 0., 0., 0.), robot_joint_positions=tuple(joints))


def _world(renderer, snapshot):
    points = renderer.scan(snapshot)
    assert points.dtype == np.float32 and points.ndim == 2 and points.shape[1] == 3
    assert 0 < len(points) <= 180 * 32 and np.isfinite(points).all()
    distances = np.linalg.norm(points, axis=1)
    assert np.all((distances >= .10) & (distances <= 12.))
    mount = renderer.body_from_lidar
    body = points @ mount[:3, :3].T + mount[:3, 3]
    return Rotation.from_quat(np.roll(snapshot.root_quat_wxyz, -1)).apply(body) + snapshot.root_pos


def _wall(root):
    mesh = (b"v 1 -2 -2\nv 1 2 -2\nv 1 2 2\nv 1 -2 2\nf 1 2 3\nf 1 3 4\n"
            b"v 1.2 -2 -2\nv 1.2 2 -2\nv 1.2 2 2\nv 1.2 -2 2\nf 7 6 5\nf 8 7 5\n")
    (root / "walls.obj").write_bytes(mesh)
    obj = dict(object_id="walls", label="wall", role="target", mesh_file="walls.obj",
               sha256=hashlib.sha256(mesh).hexdigest(), observed_points=8, predicted_points=0)
    path = root / "scene.json"
    path.write_text(json.dumps(dict(schema_version=1, scene_id="walls", frame_id="world",
                                    units="m", provenance={}, objects=[obj])))
    return _spec(floor=False, scene_manifest=str(path),
                 scene_revision=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("model", ["robot.urdf", "robot.physics.urdf", "robot.physics-open.urdf"])
def test_floor_uses_measured_body_and_only_local_xyz(model):
    spec = _spec(model, floor=True)
    renderer = LidarGeometry(spec)
    mount = renderer.body_from_lidar
    np.testing.assert_allclose(mount[:3, 3], [.28945, 0, -.046825])
    np.testing.assert_allclose(mount[:3, :3], Rotation.from_euler("y", 2.8782).as_matrix())
    np.testing.assert_array_equal(mount[3], [0, 0, 0, 1])
    quat = Rotation.from_euler("xyz", [.1, .08, 1.2]).as_quat()
    pose = replace(_pose(spec), root_pos=(2., 3., .4), root_quat_wxyz=tuple(np.roll(quat, 1)))
    points = _world(renderer, pose)
    assert len(points) > 1000
    np.testing.assert_allclose(points[:, 2], 0., atol=3e-7)
    shifted = replace(pose, root_pos=(0., 0., .4), arm_q=(0., .2, .1, .1),
                      hand_eye_root_pos=(30., 30., 30.), debug_visible=False,
                      observer_pos=(100., 100., 100.), ik_target_position=(1., 0., .2))
    np.testing.assert_array_equal(renderer.scan(shifted), renderer.scan(pose))


def test_no_unseen_geometry_or_wrist_dependency():
    spec = _spec(floor=False)
    geometry = LidarGeometry(spec)
    assert geometry.scan(_pose(spec)).shape == (0, 3)
    assert len(geometry.calibration_id) == 64
    assert geometry.calibration_id == LidarGeometry(replace(spec, floor=True)).calibration_id
    with pytest.raises(ValueError, match="radar_joint"):
        LidarGeometry(_spec("arm.urdf", floor=True))
    with pytest.raises(ValueError, match="joint set"):
        LidarGeometry(replace(spec, robot_joint_names=spec.robot_joint_names[1:]))


def test_rejects_incomplete_measurements():
    spec = _spec(floor=True)
    geometry = LidarGeometry(spec)
    for changes in (dict(root_pos=None), dict(root_quat_wxyz=(2., 0., 0., 0.)),
                    dict(robot_joint_positions=None), dict(robot_joint_positions=(0.,)),
                    dict(root_pos=(0., np.nan, 0.)), dict(mock_asset_id="missing"),
                    dict(mock_asset_id="demo_box", mock_euler_deg=(0., 0., 0.))):
        with pytest.raises(ValueError):
            geometry.scan(replace(_pose(spec), **changes))


def test_walls_and_actual_arm_occlude_farther_hits(tmp_path):
    spec = _wall(tmp_path)
    geometry = LidarGeometry(spec)
    original = _world(geometry, _pose(spec))
    bent = _world(geometry, _pose(spec, bend=.10))
    # Bending the measured arm into the beam loses wall returns. No arm
    # surface or second wall appears in the map in their place.
    assert len(original) > len(bent) + 20
    for points in (original, bent):
        np.testing.assert_allclose(points[:, 0], 1., atol=1e-6)
    with pytest.raises(ValueError, match="revision"):
        LidarGeometry(replace(spec, scene_revision="bad"))
    (tmp_path / "walls.obj").write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        LidarGeometry(spec)


def test_near_surface_blocks_wall_even_below_min_range(tmp_path):
    spec = _wall(tmp_path)
    pose = _pose(spec)
    before = _world(LidarGeometry(spec), pose)
    renderer = LidarGeometry(replace(spec, target_enable=True, target_shape="sphere", target_radius=.03))
    points = _world(renderer, replace(pose, target_position=(.36945, 0., .273175)))
    assert len(points) < len(before)
    np.testing.assert_allclose(points[:, 0], 1., atol=1e-6)


@pytest.mark.parametrize("yaw,front", [(0., .72), (90., .74)])
def test_box_mesh_follows_mock_pose(yaw, front):
    spec = _spec(floor=False)
    pose = replace(_pose(spec), mock_asset_id="demo_box",
                   mock_position=(.78, 0., .275), mock_euler_deg=(0., 0., yaw))
    points = _world(LidarGeometry(spec), pose)
    assert len(points) > 10
    np.testing.assert_allclose(points[:, 0], front, atol=1e-6)


def test_dynamic_target_and_cylinder_match_measured_pose():
    spec = _spec(floor=False, target_enable=True, target_shape="cylinder",
                 target_radius=.05, target_height=1.1, target_gravity=True)
    position = (.78, .0, .32)
    quat = Rotation.from_euler("x", 90., degrees=True).as_quat()
    pose = replace(_pose(spec), target_position=position, target_quat_wxyz=tuple(np.roll(quat, 1)))
    renderer = LidarGeometry(spec)
    points = _world(renderer, pose)
    np.testing.assert_allclose(np.linalg.norm((points - position)[:, [0, 2]], axis=1), .05, atol=1e-6)
    mock = replace(_pose(spec), mock_asset_id="cylinder_100mm", mock_position=position,
                   mock_euler_deg=(90., 0., 0.))
    np.testing.assert_allclose(_world(LidarGeometry(replace(spec, target_enable=False)), mock), points)
    with pytest.raises(ValueError):
        renderer.scan(replace(pose, target_quat_wxyz=None))


def test_environment_uses_only_visual_front_in_world_axes(tmp_path):
    path = environment_fixture(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["world_from_map"][0][3] = 8.
    path.write_text(json.dumps(manifest))
    spec = _spec(floor=True, scene_manifest=str(path),
                 scene_revision=hashlib.sha256(path.read_bytes()).hexdigest())
    pose = replace(_pose(spec), root_pos=(0., .1, 1.3))
    points = _world(LidarGeometry(spec), pose)
    np.testing.assert_allclose(points[:, 2], 1., atol=1e-6)
    assert np.all(points[:, :2] >= -1e-6) and np.max(points[:, :2].sum(1)) < 1.000001
    with pytest.raises(ValueError, match="revision"):
        LidarGeometry(replace(spec, scene_revision=""))


def test_wrist_visual_does_not_occlude_virtual_lidar(tmp_path):
    # A second triangle 10 cm above the base would intercept rays from above.
    spec = _spec(floor=True)
    pose = replace(_pose(spec), root_pos=(0., .1, 1.3))

    def load(name, inspection):
        root = tmp_path / name
        root.mkdir()
        path = environment_fixture(root, inspection=inspection)
        revision = hashlib.sha256(path.read_bytes()).hexdigest()
        return LidarGeometry(replace(spec, scene_manifest=str(path), scene_revision=revision))

    base = load("base", False)
    detailed = load("detail", True)
    assert base.calibration_id == detailed.calibration_id
    np.testing.assert_allclose(_world(base, pose)[:, 2], 1., atol=1e-6)
    np.testing.assert_array_equal(detailed.scan(pose), base.scan(pose))


def test_batched_mesh_first_hits_match_independent_ray_plane_intersections():
    rng = np.random.default_rng(17)
    triangles = rng.uniform(-1., 1., (73, 3, 3)) + [2., 0., 0.]
    mesh = _Mesh(triangles.reshape(-1, 3), np.arange(triangles.size // 3).reshape(-1, 3))
    rays = rng.normal(size=(512, 3))
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    p = np.array([.1, -.1, .2])
    expected = np.full(len(rays), np.inf)
    for a, b, c in triangles:
        normal = np.cross(b - a, c - a)
        distance = ((a - p) @ normal) / (rays @ normal)
        point = p + rays * distance[:, None]
        inside = distance > 0
        for u, v in ((a, b), (b, c), (c, a)):
            inside &= np.cross(v - u, point - u) @ normal >= 0
        expected[inside] = np.minimum(expected[inside], distance[inside])
    assert np.isfinite(expected).sum() > 10
    np.testing.assert_allclose(mesh(p, rays), expected, atol=1e-10)
