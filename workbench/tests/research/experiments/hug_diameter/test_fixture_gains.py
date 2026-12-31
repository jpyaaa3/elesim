"""Exercise the calibrated PPO fixture with Sim's real gain and material adapters."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q
from elesim_sim.simulation import materials
from workbench.research.experiments.hug_c import fixture


# Scramble entity-local indices so a contiguous slice cannot pass accidentally.
ARM = (22, 2, 17, 4, 21, 6, 20, 8, 19, 10, 18, 12)
LEGS = (0, 1, 3, 5, 7, 9, 11, 13, 14, 15, 16, 23)
CLAWS = (25, 24)


def _tensor(values, *, device, dtype):
    assert device == "cpu" and dtype is np.float32
    values = np.asarray(values, dtype=dtype)

    def expand(n, width):
        assert width == -1
        return SimpleNamespace(contiguous=lambda: np.tile(values, (n, 1)))

    return SimpleNamespace(expand=expand)


@pytest.fixture
def scene(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(tensor=_tensor, float32=np.float32))
    joints = dict(zip(GO2_STAND_Q, LEGS, strict=True))
    joints.update(j_gripper_base_claw_left=CLAWS[0], j_gripper_base_claw_right=CLAWS[1])
    links = [SimpleNamespace(name=name, set_friction=Mock()) for name in
             ("FL_foot", "RR_foot", "FL_calf", "node5", "gripper_claw_right", "trunk")]
    robot = Mock(links=links)
    robot.get_joint.side_effect = lambda name: SimpleNamespace(dofs_idx_local=np.array([joints[name]]))
    return SimpleNamespace(robot=robot, n_envs=3, device="cpu", floor=Mock(),
                           arm_dofs=SimpleNamespace(all_indices=ARM, linear=ARM[0]))


def test_materials_exclude_floor_from_link_friction(scene, monkeypatch):
    apply_friction = Mock(wraps=materials.apply_link_friction)
    monkeypatch.setattr(materials, "apply_link_friction", apply_friction)
    cfg = fixture.profile(fixture.settings_for_replay(42))
    # Distinguish forwarded values from the adapter's own defaults.
    cfg["friction"] = dict(arm=.45, feet=.72, floor=.013)
    fixture.configure_joints(scene, cfg)
    apply_friction.assert_called_once_with(scene.robot, arm=.45, feet=.72)
    for link in scene.robot.links:
        link.set_friction.assert_called_once_with(.72 if link.name.endswith("_foot") else .45)
    assert not scene.floor.mock_calls


def test_position_gains_force_limits_and_support_targets(scene):
    fixture.configure_joints(scene, fixture.profile(fixture.settings_for_replay(42)))
    robot = scene.robot
    for setter, rotary, linear, leg in ((robot.set_dofs_kp, 200., 2000., 90.),
                                       (robot.set_dofs_kv, 20., 200., 6.)):
        arm_call, leg_call = setter.call_args_list
        assert tuple(arm_call.kwargs["dofs_idx_local"]) == ARM + CLAWS
        np.testing.assert_array_equal(arm_call.args[0], [linear] + [rotary]*11 + [linear]*2)
        assert tuple(leg_call.kwargs["dofs_idx_local"]) == LEGS
        np.testing.assert_array_equal(leg_call.args[0], np.full(12, leg))
    force, = robot.set_dofs_force_range.call_args_list
    assert tuple(force.kwargs["dofs_idx_local"]) == ARM + CLAWS
    np.testing.assert_array_equal(force.args[0], np.full(14, -100.))
    np.testing.assert_array_equal(force.args[1], np.full(14, 100.))

    assert scene.go2_leg_dofs == LEGS
    assert scene.support_dofs == LEGS + CLAWS
    stand = np.array([*GO2_STAND_Q.values(), 0., 0.], np.float32)
    initial, = robot.set_dofs_position.call_args_list
    hold, = robot.control_dofs_position.call_args_list
    assert initial.kwargs == dict(dofs_idx_local=LEGS + CLAWS, envs_idx=None, zero_velocity=True)
    assert hold.kwargs == dict(dofs_idx_local=LEGS + CLAWS, envs_idx=None)
    for call in (initial, hold):
        np.testing.assert_array_equal(call.args[0], np.tile(stand, (scene.n_envs, 1)))

    fixture.support_hold(scene, ids=[2, 0])
    robot.set_dofs_position.assert_called_once()
    resumed = robot.control_dofs_position.call_args
    assert resumed.kwargs == dict(dofs_idx_local=LEGS + CLAWS, envs_idx=[2, 0])
    np.testing.assert_array_equal(resumed.args[0], np.tile(stand, (2, 1)))
