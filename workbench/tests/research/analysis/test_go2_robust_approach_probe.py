"""Independent kinematics and actuator checks for the final flight experiment."""
import numpy as np

from workbench.research.analysis.go2_robust_approach_probe import bounded_trace, foot_center
from workbench.research.experiments.go2_robust_approach import jacobian


def test_all_leg_contact_jacobians_by_symmetric_difference():
    q = np.array([.02, .78, -1.78, -.13, .72, -1.67, .23, .86, -1.42, -.12, 1., -1.64])
    h = np.eye(12)*1.e-6
    derivative = (foot_center(q+h)-foot_center(q-h))/(2.e-6)
    for i, values in enumerate(q.reshape(4, 3)):
        expected = np.zeros((3, 12))
        expected[:, 3*i:3*i+3] = jacobian(values, i)
        np.testing.assert_allclose(derivative[:, i, :].T, expected, atol=1.e-9, rtol=0.)


def test_recomputed_output_clips_and_holds_an_odd_length_series():
    raw = np.zeros((15, 12))
    raw[:10, 2] = -.2
    raw[1::2] = 1.
    actual = bounded_trace(raw)
    assert not np.delete(actual, 2, axis=1).any()
    np.testing.assert_array_equal(actual[1::2], actual[:-1:2])
    np.testing.assert_allclose(actual[::2, 2], [-.01, -.02, -.03, -.04, -.04, -.03, -.02, -.01])
