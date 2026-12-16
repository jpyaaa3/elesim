"""Stand return must keep sensing the stance before a recovery can be needed."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.tests.apps.sim.scenarios.go2.torque_support import controller


def returning(loads):
    c, _ = controller()
    c._pose_stage = 'to_stand'
    c._stand_weak = np.zeros(4)
    c._stand_contacts = c._contact_gait
    c._stand_recovery = False
    c._entity.get_quat = lambda: np.array([1., 0., 0., 0.])
    c._entity.get_ang = lambda: np.zeros(3)
    c._normal_contact_forces = lambda: np.array(loads)
    c._current_leg_pose = lambda: np.tile([0., .8, -1.5], 4)
    c._foot_lower = np.full((4,3), -3.)
    c._foot_upper = np.full((4,3), 3.)
    c._bridge = SimpleNamespace(reset=lambda: None)
    c._solver.reset = lambda: None
    c._payload = None
    c._dt = .01
    c._sim_time = 1.
    return c


def test_four_loaded_feet_leave_pose_unchanged():
    c = returning([55., 55., 45., 45.])
    c._guard_stand_return()
    assert not c._stand_recovery and c._pose_stage == 'to_stand'


def test_off_center_stance_corrects_away_from_loaded_corner_without_jump():
    c = returning([102., 26., 44., 8.])
    c._guard_stand_return()
    assert c._stand_recovery and np.all(c._stand_shift[:2] < 0.)
    assert np.linalg.norm(c._stand_shift) <= .065 + 1e-9
    nominal = c._current_leg_pose()
    np.testing.assert_allclose(c._support_stand_pose(nominal), nominal, atol=1e-10)
    c._sim_time += .45
    assert np.linalg.norm(c._support_stand_pose(nominal)-nominal) > .01


@pytest.mark.parametrize('rates, ticks', [([0.,0.,0.],4), ([1.5,0.,0.],1)])
def test_loss_or_outward_motion_preempts_position_control(rates,ticks):
    c = returning([100., 90., 0., 0.])
    c._entity.get_ang = lambda: np.array(rates)
    for _ in range(ticks):
        assert c._pose_stage == 'to_stand'
        c._guard_stand_return()
        c._sim_time += c._dt
    assert c._pose_stage == 'walk' and c._walking_recovery
    assert c._settling and c._brake_force_pending and not c._stand_recovery
