"""Verify the whole ZED end assembly rotates together about the final arm node."""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "payload/data/models"
LEGACY = ROOT / "workbench/tests/apps/pilot/fixtures/hug_underslung/assembly.urdf"


def end_poses(path):
    robot = ElementTree.parse(path)
    poses = {"node9": np.eye(4)}
    for child in ("gripper_base", "gripper_claw_left", "gripper_claw_right", "camera"):
        joint = robot.find(f"./joint/child[@link='{child}']/..")
        origin = joint.find("origin")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy"), sep=" ")
        ).as_matrix()
        transform[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        poses[child] = poses[joint.find("parent").get("link")] @ transform
    return poses


def test_zed_assembly_is_a_rigid_half_turn():
    previous = end_poses(LEGACY)
    roll = np.diag([1., -1., -1., 1.])
    assembly = MODELS / "assemblies/zed-mini"
    for path in [*assembly.glob("*.urdf"), MODELS / "planning/zed-mini/arm.urdf"]:
        for name, pose in end_poses(path).items():
            if name != "node9":
                np.testing.assert_allclose(pose, roll @ previous[name], atol=1e-7,
                                           err_msg=f"{path} {name}")
