"""No Stand reset, fabricated contacts or extra actuator writes during transfer."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from elesim_sim.robot.go2.home_gait.transfer import MovingTransfer
from elesim_sim.robot.go2.locomotion.types import Go2Command
from workbench.tests.apps.sim.scenarios.go2.test_68_accelerating_footholds import sample_controller


def test_effort_crossfade_converges_without_overshoot():
    transfer = MovingTransfer()
    transfer.previous = np.full(12, -5.)
    transfer.blend = 4
    for expected in [-3., -1., 1., 3., 5.]:
        np.testing.assert_allclose(transfer.effort(np.full(12, 5.), np.zeros(12)), expected)


@pytest.mark.parametrize("yaw,side", [(.8, [1, 2]), (-.8, [0, 3])])
def test_resume_requires_measured_diagonal_then_restarts_from_encoders(yaw, side):
    c, q, _ = sample_controller()
    c._solver.reset = Mock()
    c._bridge.reset = Mock()
    c._forces = np.ones((4, 3))
    c._force_requested = np.ones((4, 3))
    c._tau_filt = np.zeros(12)
    s = SimpleNamespace(rpy=np.zeros((1, 3)), omega=np.zeros((1, 3)),
                        feet=np.full((1, 4, 3), .023))
    cmd = Go2Command(.8, 0., yaw)
    before = q.copy()
    force = np.zeros(4)
    force[side] = 90.
    opposite = 90. - force
    effort = np.arange(12.)
    for bad in [[opposite]*4, [opposite]*3+[force], [force]*3+[opposite]]:
        assert not c.take_running_gait(bad, s, effort, cmd)
    c._bridge.reset.assert_not_called()
    assert c.take_running_gait([force]*4, s, effort, cmd)
    c._bridge.reset.assert_called_once()
    c._solver.reset.assert_called_once()
    np.testing.assert_array_equal(c._contact_gait.confirmed, force > 0)
    np.testing.assert_array_equal(q, before)
    assert c._pose_stage == 'walk'
    assert c._command_shaper.target == cmd
    assert c._command_shaper.current == Go2Command(vx=.8)
    assert not c._forces.any()


def test_zero_and_reversal_never_request_live_handover():
    transfer = MovingTransfer()
    gait = SimpleNamespace(mode='forward', request='brake', segment='teleop-brake')
    c = SimpleNamespace(_normal_contact_forces=lambda: np.full(4, 50.), take_running_gait=Mock())
    transfer.previous = np.zeros(12)
    for cmd in [Go2Command(), Go2Command(-.8, 0., .8), Go2Command(.8, .35, .8),
                Go2Command(.8, 0., .15)]:
        transfer.command = cmd
        assert transfer.exit(gait, c, None) is False
    c.take_running_gait.assert_not_called()


def test_blend_obeys_current_speed_limit_even_if_previous_effort_was_large():
    transfer = MovingTransfer()
    transfer.previous = np.full(12, 20.)
    transfer.blend = 4
    np.testing.assert_array_equal(transfer.effort(np.zeros(12), np.full(12, 30.)), 0.)
