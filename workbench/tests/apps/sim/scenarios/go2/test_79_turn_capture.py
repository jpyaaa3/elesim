"""Check longitudinal drift at diagonal transfer, including a rotated chassis."""
import numpy as np
import pytest

from elesim_sim.robot.go2.pympc_controller import protect_trailing_reach, trailing_capture
from workbench.tests.apps.sim.scenarios.go2.test_76_landing_yaw_progress import turning_sample


@pytest.mark.parametrize("sign", [1., -1.])
def test_capture_moves_only_trailing_feet_and_preserves_height(sign):
    forward = np.array([0., 1., 0.])
    center = np.array([1., 2., .30])
    velocity = -.2 * sign * forward
    capture = trailing_capture(center, velocity, forward, .8 * sign)
    feet = np.array([[1., 2.14, .025]] * 2 + [[1., 1.86, .025]] * 2)
    before = feet.copy()
    protect_trailing_reach(feet, capture, velocity, np.array([.1, .5, .1, .5]))
    trailing = slice(2, 4) if sign > 0 else slice(0, 2)
    expected = np.zeros_like(feet)
    expected[trailing, 1] = -sign * np.array([.2 * np.sqrt(.3 / 9.81) + .02, .10])
    np.testing.assert_allclose(feet - before, expected, atol=1e-12)


@pytest.mark.parametrize("speed,ready", [(-1.6, False), (.6, True)])
def test_transfer_checks_next_diagonal_even_if_every_foot_carries_load(speed, ready):
    c, _, rotation = turning_sample(blocked=False)
    _, dq = c._bridge.read_pin_q_dq()
    dq[:3] = rotation.inv().apply([speed * np.cos(.7), speed * np.sin(.7), 0.])
    c._contact_gait.time = (c._config.gait_duty - .5) / c._config.gait_hz - .005
    update = c._contact_gait.update
    calls = []

    def record(*args, **kwargs):
        calls.append(bool(kwargs["liftoff_ready"]))
        return update(*args, **kwargs)

    c._contact_gait.update = record
    c._sample()
    assert calls == [ready]


@pytest.mark.parametrize("sign", [1., -1.])
def test_forecast_discounts_missing_speed_without_changing_turn_or_cruise(sign):
    from elesim_sim.robot.go2.pympc_controller import limit_capture_forecast

    forward = np.array([0., 1., 0.])
    remaining = np.array([.1, .2, .3, .4])
    times = remaining[:, None] + [0., .36]
    bases = np.ones((4, 2, 3))
    bases[:, :, 1] += sign * .8 * times
    before = bases.copy()
    limit_capture_forecast(bases, forward, .8 * sign, .8 * sign * forward, remaining, .30)
    np.testing.assert_array_equal(bases, before)
    limit_capture_forecast(bases, forward, .8 * sign, .1 * sign * forward, remaining, .30)
    np.testing.assert_array_equal(bases[:, :, [0, 2]], before[:, :, [0, 2]])
    np.testing.assert_allclose(bases[:, :, 1], 1. + .1 * sign * times)


def test_attained_forward_speed_relaxes_rear_edge_but_reverse_keeps_front_reserve():
    center = np.array([.3, .1, .3])
    forward = np.array([1., 0., 0.])
    _, point, _ = trailing_capture(center, .6 * forward, forward, .8)
    assert point[0] == pytest.approx(center[0] + .6 * np.sqrt(.3 / 9.81))
    _, point, _ = trailing_capture(center, -.6 * forward, forward, -.8)
    np.testing.assert_array_equal(point, center)
