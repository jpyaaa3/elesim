from pathlib import Path
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from elesim_sim.config.schema import SimConfig
from elesim_sim.robot.arm.gear_chain import GearedModel, bend_groups, bind_gears
from elesim_sim.robot.arm.actuation import PositionActuator, PositionGains

ROOT=Path(__file__).resolve().parents[4]
NAMES=['j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)]


@pytest.mark.parametrize("mode", ["ideal","position","kinematic"])
def test_old_configs_cannot_reenable_pose_override(mode):
    assert SimConfig(arm_control_mode=mode).arm_control_mode == 'position'


@pytest.mark.parametrize("model", ["arm","robot"])
@pytest.mark.parametrize("assembly", ["d435","zed-mini"])
def test_gears_do_not_mutate_bundle(model,assembly):
    source=ROOT/f"payload/data/models/assemblies/{assembly}/{model}.physics.urdf"
    before=source.read_bytes()
    geared=GearedModel(source,NAMES)
    assert source.read_bytes()==before
    root=ET.parse(geared.path)
    for master,*followers in bend_groups(NAMES):
        for name in followers:
            assert root.find(f"joint[@name='{name}']/mimic").attrib == dict(
                joint=master,multiplier="1",offset="0")
    with pytest.raises(ValueError,match='eight'):
        bind_gears(Mock(equalities=[]),NAMES,None)


def test_servo_integrates_once_per_command_and_never_drives_followers():
    entity=Mock(_solver=None)
    entity.get_dofs_position.return_value=np.zeros(12)
    entity.get_dofs_velocity.return_value=np.zeros(12)
    servo=PositionActuator(entity,range(12),0,PositionGains(ki=10,linear_ki=50),
                           dt=.01,groups=bend_groups(range(2,12)))
    np.testing.assert_equal(servo.kp,[2000,200,1000,0,0,0,0,1000,0,0,0,0])
    np.testing.assert_equal(servo.kv,[200,20,100,0,0,0,0,100,0,0,0,0])
    q=np.full(12,.01)
    servo.command(q)
    np.testing.assert_allclose(servo.integral,[.005,.001,.005,0,0,0,0,.005,0,0,0,0])
    servo.command_trajectory(q,np.zeros(12))
    assert servo.integral[2]==pytest.approx(.01)
    servo.command(np.ones(12))
    assert servo.integral[2]==pytest.approx(.01)
    servo.disable()
    assert not servo.integral.any()
    entity.set_dofs_position.assert_not_called()

def test_servo_profile_configuration(tmp_path):
    from elesim_sim.config import load_app_config
    from elesim_sim.config.yaml_schema import ConfigValidationError

    config = tmp_path / "config.yaml"
    base = ROOT / "payload/config/sim/config.yaml"
    config.write_text(f"schema_version: 1\nextends: {base}\nsimulation:\n  arm:\n"
                      "    control_mode: ideal\n    ki: 1.25\n    linear_ki: 2.5\n")
    cfg = load_app_config(str(config)).sim_config
    assert (cfg.arm_control_mode,cfg.arm_ki,cfg.arm_linear_ki)==("position",1.25,2.5)
    config.write_text(config.read_text().replace("1.25","-1.25"))
    with pytest.raises(ConfigValidationError):
        load_app_config(str(config))
