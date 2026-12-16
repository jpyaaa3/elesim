from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q
from elesim_sim.robot.go2.mpc.payload_model import ArmPayloadCompensator


class _Go2Entity:
    def __init__(self, missing: str = "") -> None:
        self.joints = {
            name: SimpleNamespace(dofs_idx_local=[index])
            for index, name in enumerate(GO2_STAND_Q)
            if name != missing
        }
        self.position = None
        self.control = None

    def get_joint(self, name):
        return self.joints[name]

    def set_dofs_position(self, value, *, dofs_idx_local):
        self.position = (np.asarray(value), list(dofs_idx_local))

    def control_dofs_position(self, value, *, dofs_idx_local):
        self.control = (np.asarray(value), list(dofs_idx_local))


def test_initial_pose_requires_every_named_go2_joint() -> None:
    from elesim_sim.runtime import _set_go2_initial_leg_pose

    with pytest.raises(ValueError, match="FL_calf_joint"):
        _set_go2_initial_leg_pose(_Go2Entity(missing="FL_calf_joint"))


def test_initial_pose_sets_standard_stand_on_all_twelve_dofs() -> None:
    from elesim_sim.runtime import _set_go2_initial_leg_pose

    entity = _Go2Entity()
    _set_go2_initial_leg_pose(entity)
    assert entity.position is not None and entity.position[1] == list(range(12))
    assert entity.control is not None and entity.control[1] == list(range(12))
    expected = np.asarray(tuple(GO2_STAND_Q.values()), dtype=float)
    np.testing.assert_allclose(entity.position[0], expected)
    np.testing.assert_allclose(entity.control[0], expected)


def test_explicit_payload_links_must_exist() -> None:
    entity = SimpleNamespace(get_link=lambda name: (_ for _ in ()).throw(KeyError(name)))
    with pytest.raises(ValueError, match="missing_link"):
        ArmPayloadCompensator(entity, link_names={"missing_link"})


def test_posture_transition_preserves_world_xy_and_heading_until_respawn():
    from elesim_sim.runtime import Go2Locomotion

    go2 = object.__new__(Go2Locomotion)
    entity = _Go2Entity()
    go2._entity = entity
    go2._spawn_pos = np.array([0., 0., .32])
    go2._spawn_quat = np.array([1., 0., 0., 0.])
    go2._mirror = False
    go2._controller = None
    go2._kin = SimpleNamespace(stand_q=np.zeros(12), ready_q=np.zeros(12))
    go2._leg_dof_idxs = list(range(12))
    go2._posture_dt = .01
    pos = np.array([2.1, -3.2, .32])
    quat = np.array([np.cos(.65), 0., 0., np.sin(.65)])
    entity.get_pos = lambda: pos.copy()
    entity.get_quat = lambda: quat.copy()
    entity.get_dofs_position = lambda **kwargs: np.zeros(12)
    entity.set_pos = lambda value: np.copyto(pos, value)
    entity.set_quat = lambda value: np.copyto(quat, value)
    entity.zero_all_dofs_velocity = lambda: None
    for pose, height in (("stand_down", .16), ("stand_up", .32),
                          ("balance_stand", .32), ("recovery_stand", .32)):
        assert go2.apply_sport_pose(pose)
        for _ in range(180):
            go2.step()
            np.testing.assert_allclose(pos[:2], [2.1, -3.2])
            np.testing.assert_allclose(quat, [np.cos(.65), 0., 0., np.sin(.65)], atol=1e-8)
        assert pos[2] == pytest.approx(height)
