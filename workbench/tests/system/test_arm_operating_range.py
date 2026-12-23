"""Cross-role/model operating-range integration; protocol gate stays role-free."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import yaml

from elesim_protocol.messages import (
    ControlU, SimMappingConfig, control_u_to_sim_q, linear_effective_q_bounds,
)

ROOT = Path(__file__).resolve().parents[3]


def test_shipped_models_and_robot_agree_on_linear_limits():
    expected = linear_effective_q_bounds(SimMappingConfig())[0]
    for profile in ("zed-mini", "d435"):
        for name in ("arm.urdf", "robot.urdf"):
            tree = ET.parse(ROOT / "payload/data/models/assemblies" / profile / name)
            joint = tree.find(".//joint[@name='j_plate_housing']")
            assert joint.find("axis").get("xyz") == "1 0 0"
            assert float(joint.find("limit").get("lower")) == pytest.approx(expected)
            assert float(joint.find("limit").get("upper")) == 0.0
    model = json.loads((ROOT / "payload/data/models/arm/default.json").read_text())
    assert model["context"]["linear_min_m"] == pytest.approx(expected)
    robot = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    assert expected == pytest.approx(-260/2000)
    assert robot["mapping"]["linear_q_min_m"] == pytest.approx(-260/2000)
    assert robot["mapping"]["linear_u_max"] == 260.0
    assert robot["mapping"]["linear_u_limit"] == 260.0


def test_role_defaults_and_rl_share_operating_range():
    from elesim_pilot.config import load_app_config as pilot_config
    from elesim_sim.config import load_app_config as sim_config
    from elesim_robot.config import load_config as robot_config
    from workbench.research.experiments.wrap_grasp.app_config import load_mechanism

    mappings = [
        SimMappingConfig(),
        pilot_config(ROOT / "payload/config/pilot/config.yaml").mapping_config,
        sim_config(ROOT / "payload/config/sim/config.yaml").mapping_config,
        robot_config(ROOT / "payload/config/robot/default.yaml").mapping,
    ]
    for mapping in mappings:
        assert mapping.linear_u_max == 260.0
        assert mapping.linear_u_limit == 260.0
        assert linear_effective_q_bounds(mapping) == pytest.approx((-260/2000, 0.0))
        assert control_u_to_sim_q(ControlU(260, 180, 180, 180), mapping).linear_m == pytest.approx(-260/2000)
    assert load_mechanism().linear_m == pytest.approx((-260/2000, 0.0))


def test_rl_respects_a_custom_operating_cap(tmp_path):
    from workbench.research.experiments.wrap_grasp.app_config import load_mechanism
    config = yaml.safe_load((ROOT / "payload/config/sim/config.yaml").read_text())
    config["robot"]["arm"]["mapping"]["linear_u_limit_deg"] = 150.0
    path = tmp_path / "sim.yaml"
    path.write_text(yaml.safe_dump(config))
    assert load_mechanism(path).linear_m == pytest.approx((-150/2000, 0.0))


def test_role_mounts_match_shipped_assembly():
    from elesim_pilot.config.schema import SpawnConfig as PilotSpawn
    from elesim_sim.config.schema import SpawnConfig as SimSpawn

    model = ET.parse(ROOT / "payload/data/models/assemblies/zed-mini/robot.urdf")
    origin = model.find("./joint[@name='j_go2_base_arm_plate']/origin")
    expected = tuple(map(float, origin.attrib["xyz"].split()))

    def mounts(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "mount_offset_m":
                    yield tuple(item)
                else:
                    yield from mounts(item)
        elif isinstance(value, list):
            for item in value:
                yield from mounts(item)

    for role, spawn, count in (("pilot", PilotSpawn, 3), ("sim", SimSpawn, 1)):
        assert spawn().go2_mount_offset_m == expected, role
        config = yaml.safe_load((ROOT / f"payload/config/{role}/config.yaml").read_text())
        assert list(mounts(config)) == [expected] * count, role


def test_robot_world_offset_applied_once_and_mirror_reset_is_display_only():
    import time
    import numpy as np
    from scipy.spatial.transform import Rotation
    from elesim_robot.go2.odom_parser import world_to_elesim
    from elesim_sim.control_state import MirrorOrigin
    from elesim_pilot.config import load_app_config
    from elesim_pilot.pick import ControlClient
    from elesim_pilot.robot.arm.iklib.kinematics import base_world_transform_from_context
    from elesim_pilot.runtime import build_control_runtime

    config = str(ROOT / "payload/config/pilot/config.yaml")
    client = ControlClient(cfg=load_app_config(config).mapping_config)
    client.target_changed("robot")
    client.peer_connected(True)
    service = build_control_runtime(config, client).service
    pos, rpy = world_to_elesim((.3, -.4, .32), (.08, -.12, .25), (1, 2, .03), 90)
    mount = service._go2_arm_mount
    expected = np.eye(4)
    expected[:3, :3] = Rotation.from_euler("xyz", [.08, -.12, .25 + np.pi/2]).as_matrix()
    expected[:3, 3] = [1.4, 2.3, .35]
    plate = np.eye(4)
    plate[:3, :3] = Rotation.from_quat(mount.mount_rot_body_quat_xyzw).as_matrix()
    plate[:3, 3] = mount.mount_pos_body
    mirror = MirrorOrigin(("robot", "boot"))
    for reset in (False, True):
        if reset:
            mirror.deadline = 2.
        shown, angles = mirror.transform(pos, rpy, 1.)
        assert shown == pytest.approx((0., 0., .35) if reset else pos)
        assert angles[2] == pytest.approx(0. if reset else rpy[2])
        stamp = time.time()
        client.accept_telemetry(dict(q=[-.1, 0., 0., 0.], claw_closed=False,
                                     go2_base_pos=pos, go2_base_rpy=rpy, go2_base_timestamp_s=stamp,
                                     go2_base_sim_time_s=stamp, go2_base_lin_vel_body=[0]*3,
                                     go2_base_ang_vel=[0]*3))
        ctx = service._ik_context_for_host(client.refresh_state())
        np.testing.assert_allclose(base_world_transform_from_context(ctx), expected @ plate, atol=1e-9)
