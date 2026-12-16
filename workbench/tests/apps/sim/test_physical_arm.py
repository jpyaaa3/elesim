"""Actuator, model and contact invariants without importing Genesis."""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from elesim_sim.robot.arm.actuation import PositionActuator
from elesim_sim.simulation.materials import apply_link_friction,apply_foot_friction
from elesim_sim.simulation.contact_metrics import camera_side_axes_from_frames,classify_faces,arm_contact_faults
from elesim_sim.model_bundle import physical_model_path


def test_position_actuator_does_not_write_poses_or_clear_velocity():
    calls=[]
    entity=NS(set_dofs_kp=lambda q,**kw:calls.append(('kp',q,kw)),
        set_dofs_kv=lambda q,**kw:calls.append(('kv',q,kw)),
        set_dofs_force_range=lambda lo,hi,**kw:calls.append(('limits',lo,hi)),
        control_dofs_position=lambda q,**kw:calls.append(('target',q,kw)))
    actuator=PositionActuator(entity,[6,7,12],6)
    np.testing.assert_equal(calls[0][1],[2000,200,200])
    np.testing.assert_equal(calls[1][1],[200,20,20])
    actuator.command([-.1,.2,-.3]);assert calls[-1][0]=='target'
    assert calls[-1][2]['dofs_idx_local']==[6,7,12]
    np.testing.assert_array_equal(calls[-1][1], [-.1, .2, -.3])
    with pytest.raises(ValueError, match="invalid arm position target"):
        actuator.command([0., float('nan'), 0.])
    assert [call[0] for call in calls] == ["kp", "kv", "limits", "target"]


def test_bent_proximal_link_keeps_its_own_protected_face():
    frames={name:np.eye(4) for name in ('node0','node9','camera','gripper_base')}
    terminal=Rotation.from_euler('y',130,degrees=True).as_matrix()
    for name in ('node9','camera','gripper_base'):frames[name][:3,:3]=terminal
    frames['camera'][:3,3]=terminal@np.array([0.,0.,.05])
    axes=camera_side_axes_from_frames(frames)
    good,bad=classify_faces(np.array([0.,0.,-.04]),np.array([0.,0.,-1.]),np.zeros(3),
        np.array([1.,0.,0.,0.]),axes['node0'])
    assert good and not bad
    # The former node9-world-axis rule calls this very same contact forbidden.
    good,bad=classify_faces(np.array([0.,0.,-.04]),np.array([0.,0.,-1.]),np.zeros(3),
        np.array([1.,0.,0.,0.]),terminal@np.array([0.,0.,1.]))
    assert bad and not good


def test_friction_keeps_feet_and_arm_separate():
    result={}
    links=[NS(name=name,set_friction=lambda mu,n=name:result.update({n:mu}))
        for name in ('node0','FR_foot','gripper_base')]
    apply_link_friction(NS(links=links))
    assert result=={'node0':.5,'FR_foot':.8,'gripper_base':.5}
    apply_foot_friction(NS(links=links),.9)
    assert result=={'node0':.5,'FR_foot':.9,'gripper_base':.5}


def test_physical_model_opens_limits_and_keeps_legacy_bytes():
    import xml.etree.ElementTree as ET
    root=Path(__file__).resolve().parents[4]/'payload/data/models/assemblies/zed-mini'
    physical=physical_model_path(root)
    tree=ET.parse(physical).getroot()
    for name in ('j_housing_wedge','j_wedge_node0'):
        limit=tree.find("joint[@name='%s']/limit"%name)
        assert float(limit.get('lower'))<0<float(limit.get('upper'))
    assert tree.find("link[@name='camera']/collision") is not None
    old=ET.parse(root/'robot.urdf').getroot()
    assert old.find("joint[@name='j_housing_wedge']/limit").get('lower')=='0'


@pytest.mark.parametrize('a,b,expected',[(1,4,False),(1,2,True),(1,3,True),(1,0,True),(3,0,False),(4,3,True)])
def test_contact_faults_allow_only_admissible_contact_pairs(a,b,expected):
    roles=np.array([0,1,2,3,0]);objects=np.array([False,False,False,False,True])
    raw=dict(link_a=np.array([a]),link_b=np.array([b]),valid_mask=np.array([True]),
        force_a=np.array([[1.,0.,0.]]),normal=np.array([[1.,0.,0.]]),position=np.zeros((1,3)))
    assert bool(arm_contact_faults(raw,roles,objects,[])) is expected
    if a==1 and b==2:assert not arm_contact_faults(raw,roles,objects,[(1,2)])


def test_velocity_reference_only_assists_slider_toward_current_setpoint():
    from unittest.mock import Mock
    entity = Mock()
    # Slider DOF isn't first in command vector; claws also use the linear PD gains.
    actuator = PositionActuator(entity, [6, 3, 5, 7], [3, 5, 7])
    target = [.1, -.1, 0., .01]
    def reference(actual):
        entity.get_dofs_position.return_value = np.array([actual])
        actuator.command(target, linear_velocity_m_s=-.005)
        entity.get_dofs_position.assert_called_with(dofs_idx_local=[3])
    reference(-.0992)
    q, velocity = entity.control_dofs_position_velocity.call_args.args
    np.testing.assert_allclose(q, target)
    np.testing.assert_allclose(velocity, [0., -.005, 0., 0.])
    reference(-.0999)
    np.testing.assert_allclose(entity.control_dofs_position_velocity.call_args.args[1], [0., -.001, 0., 0.])
    for actual in [-.1, -.1001, -.098]:
        reference(actual)
    assert entity.control_dofs_position_velocity.call_count == 2
    assert entity.control_dofs_position.call_count == 3
    actuator.command(target)
    assert entity.get_dofs_position.call_count == 5


def test_roll_feedforward_uses_roll_dof_and_tapers_at_current_target():
    from unittest.mock import Mock
    entity = Mock()
    actuator = PositionActuator(entity, [4, 7, 3], 7, roll_dof=4)
    entity.get_dofs_position.return_value = np.array([.0, .091])
    actuator.command([.1, .0005, .02], linear_velocity_m_s=.01, roll_velocity_rad_s=.7)
    entity.get_dofs_position.assert_called_once_with(dofs_idx_local=[7, 4])
    np.testing.assert_allclose(entity.control_dofs_position_velocity.call_args.args[1], [.09, .005, 0.])
    for actual in [.12, .081, .1]:
        entity.get_dofs_position.return_value = np.array([actual])
        actuator.command([.1, .0005, .02], roll_velocity_rad_s=.7)
    assert entity.control_dofs_position.call_count == 3


def test_transport_hold_only_changes_slider_gains_on_stage_transitions():
    writes = []
    def setter(name):
        return lambda gains, dofs_idx_local: writes.append((name, list(gains), dofs_idx_local))
    entity = NS(set_dofs_kp=setter('kp'), set_dofs_kv=setter('kv'),
                set_dofs_force_range=lambda *args, **kwargs: None)
    actuator = PositionActuator(entity, [6, 3, 5, 7], [3, 5, 7])
    writes.clear()
    for active in (False, True, True, False):
        actuator.set_transport_hold(active)
    assert writes == [('kp', [8000.], [3]), ('kv', [400.], [3]),
                      ('kp', [2000.], [3]), ('kv', [200.], [3])]
