"""Parity of the deployment artifact, not a replacement for CUDA smoke tests."""
import hashlib
import itertools
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
import yaml

from elesim_pilot.robot.arm.iklib.kinematics import _forward_grasp_world, _forward_link_tf
from elesim_model_builder.curobo import _min_projection, _velocity_limits, narrow_curobo_model

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "payload/data/models/planning/zed-mini"


@pytest.fixture
def range_update(tmp_path):
    assembly = tmp_path / "assembly"
    shutil.copytree(ROOT / "payload/data/models/assemblies/zed-mini", assembly)
    output = tmp_path / "planning"
    shutil.copytree(MODEL, output)
    previous_assembly = tmp_path / "previous.urdf"
    shutil.copyfile(assembly / "arm.urdf", previous_assembly)
    previous_arm = tmp_path / "previous.json"
    shutil.copyfile(ROOT / "payload/data/models/arm/default.json", previous_arm)
    arm_model = tmp_path / "arm.json"
    raw = json.loads(previous_arm.read_text())
    raw["context"]["linear_min_m"] += 0.01
    arm_model.write_text(json.dumps(raw))
    tree = ET.parse(assembly / "arm.urdf")
    tree.find(f"joint[@name='{raw['context']['linear_joint_name']}']/limit").set("lower", str(raw["context"]["linear_min_m"]))
    tree.write(assembly / "arm.urdf")
    robot_config = tmp_path / "robot.yaml"
    shutil.copyfile(ROOT / "payload/config/robot/default.yaml", robot_config)
    return dict(assembly=assembly, arm_model=arm_model, output=output,
                previous_assembly=previous_assembly, previous_arm_model=previous_arm,
                robot_config=robot_config)


@pytest.mark.parametrize("limit", [.72, 1.046, 1.2])
def test_automatic_bend_rate_respects_lower_robot_cap(range_update, limit):
    path = range_update["robot_config"]
    raw = yaml.safe_load(path.read_text())
    raw["arm"]["max_bend_rad_s"] = limit
    path.write_text(yaml.safe_dump(raw))
    robot, planning = _velocity_limits(path)
    assert robot[2:] == [limit]*2
    unit = np.deg2rad(.229 * 6 / 5)
    assert planning[2:] == pytest.approx([min(n, int(limit / unit)) * unit for n in (122, 218)])
    if limit != 1.046:
        with pytest.raises(ValueError, match="planning velocities changed"):
            narrow_curobo_model(**range_update)


def test_linear_narrowing_reuses_only_verified_geometry(range_update):
    output = range_update["output"]
    before = (output / "robot.yml").read_bytes()
    narrow_curobo_model(**range_update)
    metadata = json.loads((output / "metadata.json").read_text())
    assert (output / "robot.yml").read_bytes() == before
    assert metadata["q_bounds"][0] == pytest.approx([-260 / 2000 + .01, 0])
    assert metadata["bounds_update"]["collision_geometry_reused"] is True
    assert metadata["artifacts"]["arm.urdf"] == hashlib.sha256((output / "arm.urdf").read_bytes()).hexdigest()


@pytest.mark.parametrize("change,reason", [
    ("ik-only", "assembly and IK linear limits differ"),
    ("expansion", "linear limits must narrow"),
    ("geometry", "assembly geometry changed"),
    ("velocity", "planning velocities changed"),
    ("artifact", "planning artifact changed: robot.yml"),
])
def test_linear_narrowing_refuses_unproven_reuse(range_update, change, reason):
    output = range_update["output"]
    if change in ("ik-only", "expansion"):
        raw = json.loads(range_update["arm_model"].read_text())
        raw["context"]["linear_min_m"] = -.25
        range_update["arm_model"].write_text(json.dumps(raw))
        if change == "expansion":
            path = range_update["assembly"] / "arm.urdf"
            tree = ET.parse(path)
            name = raw["context"]["linear_joint_name"]
            tree.find(f"joint[@name='{name}']/limit").set("lower", "-0.25")
            tree.write(path)
    elif change == "geometry":
        tree = ET.parse(range_update["assembly"] / "arm.urdf")
        tree.find("joint/origin").set("xyz", "0 0 1")
        tree.write(range_update["assembly"] / "arm.urdf")
    elif change == "velocity":
        raw = yaml.safe_load(range_update["robot_config"].read_text())
        raw["arm"]["max_linear_m_s"] *= 2
        range_update["robot_config"].write_text(yaml.safe_dump(raw))
    else:
        with (output / "robot.yml").open("a") as handle:
            handle.write("# altered\n")
    before = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match=reason):
        narrow_curobo_model(**range_update)
    assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == before


def urdf_transforms(q):
    metadata = json.loads((MODEL / "metadata.json").read_text())
    joints = ET.parse(MODEL / "arm.urdf").getroot().findall("joint")
    values = dict(zip(metadata["joint_names"], q))
    transforms = {"plate": np.eye(4)}
    for joint in joints:
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        local = np.eye(4)
        local[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        local[:3, 3] = xyz
        name = joint.get("name")
        mimic = joint.find("mimic")
        angle = values.get(name, 0.0) if mimic is None else values[mimic.get("joint")]
        motion = np.eye(4)
        if joint.get("type") != "fixed":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            if joint.get("type") == "prismatic":
                motion[:3, 3] = axis * angle
            else:
                motion[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
        transforms[joint.find("child").get("link")] = transforms[joint.find("parent").get("link")] @ local @ motion
    return transforms


def test_coupled_urdf_matches_pilot_fk():
    context = json.loads((ROOT / "payload/data/models/arm/default.json").read_text())["context"]
    # Isolate the plate-relative model from the runtime's floating base pose.
    context["base_world_T"] = np.eye(4)
    random = np.random.default_rng(196)
    bounds = np.asarray(json.loads((MODEL / "metadata.json").read_text())["q_bounds"])
    for q in [np.zeros(4), bounds[:, 0], bounds[:, 1], *random.uniform(bounds[:, 0], bounds[:, 1], size=(80, 4))]:
        transforms = urdf_transforms(q)
        pilot_links = _forward_link_tf(context, q)
        grasp = transforms["elesim_grasp"]
        assert grasp[:3, 3] == pytest.approx(_forward_grasp_world(context, q), abs=2e-8), q
        expected_rotation = pilot_links[context["terminal_link_name"]][1] @ np.asarray(context["approach_rot_tip"])
        assert grasp[:3, :3] == pytest.approx(expected_rotation, abs=2e-8), q
        # Fixed camera and gripper frames have their own connector anchors.
        for name, transform in transforms.items():
            if name == "elesim_grasp":
                continue
            assert pilot_links[name][0] == pytest.approx(transform[:3, 3], abs=2e-8), name
            assert pilot_links[name][1] == pytest.approx(transform[:3, :3], abs=2e-8), name


def test_artifact_is_portable_and_sources_are_current():
    metadata = json.loads((MODEL / "metadata.json").read_text())
    assembly = ROOT / "payload/data/models/assemblies/zed-mini"
    assert {"arm.urdf", "assets/housing/housing_mesh.obj"} <= metadata["sources"].keys()
    assert {"arm.urdf", "robot.yml"} <= metadata["artifacts"].keys()
    for name, digest in metadata["artifacts"].items():
        assert hashlib.sha256((MODEL / name).read_bytes()).hexdigest() == digest, name
    for name, digest in metadata["sources"].items():
        special = {"arm_model.json": ROOT / "payload/data/models/arm/default.json",
                   "robot_config.yaml": ROOT / "payload/config/robot/default.yaml"}
        source = special.get(name, assembly / name)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, name
    root = ET.parse(MODEL / "arm.urdf").getroot()
    assert not root.findall(".//mesh")
    independent = [joint.get("name") for joint in root.findall("joint")
                   if joint.get("type") != "fixed" and joint.find("mimic") is None]
    assert independent == metadata["joint_names"]
    robot, planning = _velocity_limits(ROOT / "payload/config/robot/default.yaml")
    assert metadata["robot_max_velocity"] == robot
    assert metadata["max_velocity"] == planning
    joint_limits = dict(zip(independent, planning, strict=True))
    for joint in root.findall("joint"):
        if joint.get("type") == "fixed":
            continue
        mimic = joint.find("mimic")
        axis = joint.get("name") if mimic is None else mimic.get("joint")
        assert float(joint.find("limit").get("velocity")) == pytest.approx(joint_limits[axis])
    assert len(root.findall(".//mimic")) == 8
    assert metadata["q_bounds"][0] == pytest.approx([-260/2000, 0.0])
    config = yaml.safe_load((MODEL / "robot.yml").read_text())["robot_cfg"]["kinematics"]
    assert config["urdf_path"] == "arm.urdf"
    assert set(config["collision_link_names"]) == set(config["collision_spheres"])
    assert metadata["sphere_count"] > 0


def test_projection_bound_includes_interior_extrema():
    rng = np.random.default_rng(42)
    for _ in range(30):
        vertices = rng.uniform(-.2, .2, (12, 3))
        lower = float(rng.uniform(-8, 8))
        upper = lower + float(rng.uniform(.01, 14))
        theta = np.linspace(lower, upper, 20000)
        sampled = float((vertices[:, 0, None] * np.cos(theta) + vertices[:, 2, None] * np.sin(theta)).min())
        bound = _min_projection(vertices, lower, upper)
        assert bound <= sampled + 1e-12
        assert sampled - bound < 1e-7


def test_separated_pairs_remain_separated_with_moving_base_and_bends():
    metadata = json.loads((MODEL / "metadata.json").read_text())
    context = json.loads((ROOT / "payload/data/models/arm/default.json").read_text())["context"]
    context["base_world_T"] = np.eye(4)
    assembly = ROOT / "payload/data/models/assemblies/zed-mini"
    vertices = {}
    for link in ET.parse(assembly / "arm.urdf").getroot().findall("link"):
        pieces = []
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            points = np.array([[float(x) for x in line.split()[1:4]]
                               for line in (assembly / mesh.get("filename")).read_text().splitlines()
                               if line.startswith("v ")])
            points *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            origin = collision.find("origin")
            points = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).apply(points)
            points += np.fromstring(origin.get("xyz"), sep=" ")
            pieces.append(points)
        if pieces:
            vertices[link.get("name")] = np.concatenate(pieces)
    bounds = np.array(metadata["q_bounds"])
    samples = list(itertools.product(*bounds)) + list(np.random.default_rng(9).uniform(bounds[:, 0], bounds[:, 1], (80, 4)))
    assert metadata["separated_pairs"]
    for q in samples:
        transforms = _forward_link_tf(context, q)
        for pair in metadata["separated_pairs"]:
            parent, child = pair["parent"], pair["child"]
            parent_p, parent_r = transforms[parent]
            child_p, child_r = transforms[child]
            local = (vertices[child] @ child_r.T + child_p - parent_p) @ parent_r
            gap = float(local[:, 0].min() - vertices[parent][:, 0].max())
            assert gap >= pair["min_gap_m"] - 1e-8, pair


def test_nominal_pose_has_no_false_sphere_collision():
    context = json.loads((ROOT / "payload/data/models/arm/default.json").read_text())["context"]
    context["base_world_T"] = np.eye(4)
    transforms = _forward_link_tf(context, np.zeros(4))
    config = yaml.safe_load((MODEL / "robot.yml").read_text())["robot_cfg"]["kinematics"]
    spheres = {name: np.array([s["center"] + [s["radius"]] for s in values])
               for name, values in config["collision_spheres"].items()}
    ignored = {tuple(sorted((a, b))) for a, values in config["self_collision_ignore"].items() for b in values}
    for left, right in itertools.combinations(spheres, 2):
        if tuple(sorted((left, right))) in ignored:
            continue
        a, b = spheres[left], spheres[right]
        world_a = a[:, :3] @ transforms[left][1].T + transforms[left][0]
        world_b = b[:, :3] @ transforms[right][1].T + transforms[right][0]
        gap = float((cdist(world_a, world_b) - a[:, 3, None] - b[None, :, 3]).min())
        assert gap >= 0, (left, right, gap)


def test_open_claws_fit_20mm_target_without_removing_claw_collision_geometry():
    trimesh = pytest.importorskip("trimesh")
    config = yaml.safe_load((MODEL / "robot.yml").read_text())["robot_cfg"]["kinematics"]
    spheres = config["collision_spheres"]
    metadata = json.loads((MODEL / "metadata.json").read_text())
    assert sum(map(len, spheres.values())) == metadata["sphere_count"] < 1024
    for name in ("gripper_claw_left", "gripper_claw_right"):
        assert metadata["link_voxel_m"][name] <= .015
        values = np.asarray([s["center"] + [s["radius"]] for s in spheres[name]])
        mesh = trimesh.load_mesh(ROOT / f"payload/data/models/assemblies/zed-mini/assets/{name}/{name}_mesh.obj",
                                 process=False)
        # The finer fit must still enclose the authored claw surface.
        points = np.concatenate((mesh.vertices, mesh.triangles_center))
        assert np.max(np.min(cdist(points, values[:, :3])-values[:, 3], axis=1)) <= 1e-6
    # The grasp-frame centre is empty space, not a body collision primitive.
    # Check all links, not merely the two claws, at several rigid gripper poses.
    for q in ([0., 0., 0., 0.], [-.08, .5, .1, -.2], [-.1, -.5, -.1, .2]):
        transforms = urdf_transforms(q)
        centre = transforms["elesim_grasp"][:3, 3]
        for name, link_spheres in spheres.items():
            values = np.asarray([s["center"] + [s["radius"]] for s in link_spheres])
            tf = transforms[name]
            world = values[:, :3] @ tf[:3, :3].T + tf[:3, 3]
            gap = np.min(np.linalg.norm(world-centre, axis=1)-values[:, 3]-.01)
            assert gap > .002, (name, q, gap)
