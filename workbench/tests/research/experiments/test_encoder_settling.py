"""Encoder convergence is measured from the last exit, not the first crossing."""
import numpy as np

from workbench.research.experiments.encoder_settling import metrics, reference


def test_reentry_and_minimum_remaining_hold():
    trace = np.zeros((201, 4), dtype=int)
    trace[:20, 0] = 12
    trace[64, 0] = -3
    trace[99, 1] = -3
    trace[100, 2] = 3
    trace[:, 3] = 2
    settling, peak = metrics(trace, np.array([1, -1, 1, 1]), .001)
    np.testing.assert_allclose(settling, [.065, .100, np.nan, 0.])
    np.testing.assert_array_equal(peak, [3, 0, 0, 0])
    assert np.isnan(metrics(trace, 1, .001, band=1)[0][-1])


def test_reference_endpoints_and_cruise():
    distance = 1.
    speed = np.array([1., 10.])
    accel = np.array([4., 4.])
    start, end = reference(0., distance, speed, accel)
    np.testing.assert_allclose(start, 0.)
    np.testing.assert_allclose(end, [1.25, 1.])
    np.testing.assert_allclose(reference(end/2, distance, speed, accel)[0], .5)
    np.testing.assert_allclose(reference(end, distance, speed, accel)[0], distance)


def test_static_friction_can_hold_at_rest_and_breaks_away_symmetrically():
    from workbench.research.experiments.encoder_settling import friction_torque
    drive = np.array([.4, -.4, .5, -.5])
    net = friction_torque(drive, np.zeros(4), .01, .8, .3, .001)
    np.testing.assert_allclose(net, [0., 0., .2, -.2])


def test_dry_friction_clamps_at_zero_speed_and_viscous_drag_scales_with_speed():
    from workbench.research.experiments.encoder_settling import friction_torque
    v = np.array([.01, -.01, 1., -1.])
    net = friction_torque(0., v, .01, 0., .3, .001)
    np.testing.assert_allclose(v + .001 * net / .01, [0., 0., .97, -.97])
    np.testing.assert_allclose(friction_torque(0., v, .01, .8, 0., .001), -.8*v)
