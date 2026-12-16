"""A stop in diagonal overlap may need one final load-gated transfer."""
from dataclasses import replace

import numpy as np
import pytest

from elesim_sim.robot.go2.pympc_controller import needs_final_transfer
from workbench.tests.apps.sim.scenarios.go2.test_76_landing_yaw_progress import turning_sample


@pytest.mark.parametrize('sign', [1., -1.])
def test_short_foot_on_leading_edge_matters_in_heading_frame(sign):
    forward = np.array([0., 1., 0.])
    center = np.array([1., 2., .31])
    feet = center + np.array([[.1, .2, -.29], [-.1, .2, -.29],
                              [.1, -.2, -.29], [-.1, -.2, -.29]])
    speed = .8 * sign * forward
    assert not needs_final_transfer(feet, center, speed, forward, .8 * sign)
    feet[1 if sign > 0 else 2, 1] = center[1]
    assert needs_final_transfer(feet, center, speed, forward, .8 * sign)
    assert not needs_final_transfer(feet, center, -speed, forward, .8 * sign)
    assert not needs_final_transfer(feet, center, .2 * speed, forward, .8 * sign)


@pytest.mark.parametrize('deadline,allow', [(None, False), (1., False), (1.1, True)])
def test_stop_window_expires_or_is_consumed_by_one_swing(deadline, allow):
    c, _, _ = turning_sample(blocked=False)
    q, _ = c._bridge.read_pin_q_dq()
    del c._command_scale  # Exercise the real zero-velocity reference during settling.
    c._settling = True
    c._final_transfer_until = deadline
    forward = np.array([np.cos(.7), np.sin(.7), 0.])
    c._transfer_com = lambda *args: (q[:3] + .18 * forward, forward)
    update = c._contact_gait.update
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs['settling'])
        return update(*args, **kwargs)

    c._contact_gait.update = record
    sample, *_ = c._sample()
    assert calls == [not allow]
    assert c._final_transfer_until is None
    assert c._settling


@pytest.mark.parametrize('incoming_load,can_lift', [(0., False), (55., True)])
def test_final_transfer_still_requires_measured_diagonal_load(incoming_load, can_lift):
    from workbench.tests.apps.sim.scenarios.go2.test_61_support_handover import gait_at

    c, _, _ = turning_sample(blocked=False)
    q, dq = c._bridge.read_pin_q_dq()
    q[3:7] = [0., 0., 0., 1.]
    dq[:6] = [.8, 0., 0., 0., 0., .6]
    del c._command_scale  # Exercise the real zero-velocity reference during settling.
    c._settling = True
    c._final_transfer_until = c._sim_time + .12
    c._config = replace(c._config, gait_hz=2.2)
    c._contact_gait = gait_at(1.86)
    c._transfer_com = lambda *args: (q[:3] + [.12, 0., 0.], dq[:3])
    forces = np.array([incoming_load, 45., 45., incoming_load])
    c._normal_contact_forces = lambda: forces
    for _ in range(4):
        c._contact_gait._record_transfer(forces, .01)
    sample, *_ = c._sample()
    assert bool(c._contact_gait.swing_remaining.any()) == can_lift
    np.testing.assert_array_equal(sample.desired_com_velocity, np.zeros(3))
    if can_lift:
        np.testing.assert_array_equal(sample.contacts[:, 0], [1., 0., 0., 1.])
        assert c._final_transfer_until is None
