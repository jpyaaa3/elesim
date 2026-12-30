from dataclasses import replace

import pytest

from elesim_protocol import SimMappingConfig
from elesim_sim.config import SimParam
from elesim_sim.robot.arm.rates import command_rates


def test_default_position_mode_limits_match_robot_registers():
    linear, roll, seg1, seg2 = command_rates(SimParam(), SimMappingConfig())
    assert linear == pytest.approx(.149766)
    assert roll == pytest.approx(2.61391, rel=.001)
    assert seg1 == pytest.approx(.58513, rel=.001)
    assert seg2 == pytest.approx(1.04556, rel=.001)


def test_independent_motor_profiles_and_lower_sim_cap():
    params = replace(SimParam(), profile_vel_seg2=30, roll_rate=.7)
    _, roll, seg1, seg2 = command_rates(params, SimMappingConfig())
    assert roll == .7
    assert seg2 == pytest.approx(seg1 * 30 / 122)


def test_yaml_loads_independent_seg2_profile(tmp_path):
    from elesim_sim.config import load_app_config

    path = tmp_path / "config.yaml"
    path.write_text("schema_version: 1\nrobot:\n  arm:\n    speed:\n      profile_vel_seg2: 30\n")
    bundle = load_app_config(str(path))
    _, _, seg1, seg2 = command_rates(bundle.sim_param, bundle.mapping_config)
    assert seg2 == pytest.approx(seg1 * 30 / 122)


def test_sub_register_software_limit_still_caps_the_joint_command():
    params = replace(SimParam(), max_linear_m_s=.0001)
    assert command_rates(params, SimMappingConfig())[0] == params.max_linear_m_s
