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


def test_automatic_step_drives_servo_from_measurement_without_moving_the_joints():
    from types import SimpleNamespace
    from elesim_protocol import SimQ
    from elesim_sim.config import JointLimit, SimParam
    from elesim_sim.runtime import SimMover, SimScene

    joints = ['j_plate_housing', 'j_housing_wedge', *NAMES]
    entity = Mock(_solver=None)
    entity.equalities = [
        SimpleNamespace(name=f'mimic_{joint}_to_{master}', set_sol_params=Mock())
        for master, *followers in bend_groups(NAMES) for joint in followers
    ]
    entity.get_joint.side_effect = lambda name: SimpleNamespace(dofs_idx_local=joints.index(name))
    actual = np.zeros(12)
    entity.get_dofs_position.return_value = actual
    entity.get_dofs_velocity.return_value = np.zeros(4)
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90., 90., 36.), 10,
                     roll_joint_name='j_housing_wedge', bend_joint_names=NAMES)
    scene = SimScene(mover=mover)
    # Handoff interrupts a manual move while the servo is behind its reference.
    scene.apply_sim_q(SimQ(-.06, -.5, -.25, .25))
    actual[:2] = [-.11, .2]
    scene.apply_sim_q(SimQ(-.1096, .209, .0028, -.0028), automatic=True)
    target, velocity = entity.control_dofs_position_velocity.call_args.args
    np.testing.assert_array_equal(velocity, np.zeros(12))
    np.testing.assert_allclose(target[:2], [-.1096, .209], atol=.0004)
    for group, expected in zip(bend_groups(range(2, 12)), (.0028, -.0028)):
        np.testing.assert_allclose(np.array(target)[list(group)], expected, atol=.00016)
    entity.set_dofs_position.assert_not_called()
    entity.set_dofs_velocity.assert_not_called()
    scene.apply_sim_q(SimQ(-.06, .5, .25, -.25))
    assert mover.motors.automatic_reference is None
    assert np.any(entity.control_dofs_position_velocity.call_args.args[1])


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
