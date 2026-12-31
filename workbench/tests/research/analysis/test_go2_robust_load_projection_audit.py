"""Reject a forged projection or a motor change outside measured support."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_robust_load_projection import (
    _RecordedGain, check_projection, sensor_loads, sensor_quat,
)
from workbench.research.experiments.go2_robust_load_projection import vertical_jacobian


def synthetic():
    obs = np.zeros((30, 59))
    obs[:, 10:14] = [70., 0., 0., 80.]
    obs[:, [44, 53]] = [.2, -.2]
    obs[:, 20:32] = np.repeat([0., .8, -1.6], 4)
    p = np.zeros((30, 15))
    p[:, 1:3] = [0, 3]
    p[6, 3:10] = [1., 0., -.4, 1., 1., -1., -.4]
    p[6, 11:15] = [-2., -2., 2., 2.]
    trace = dict(r_projection=p, r_projection_ref=np.array([194., 0., 0.]))
    goal = np.zeros((30, 12))
    gradient = vertical_jacobian(obs[6, 20:32], np.array([0., 0., 1.]))
    goal[6] = (-gradient*np.array([1., 0., 0., -1.])/90.).ravel()
    return obs, {}, trace, np.zeros_like(goal), goal, np.full(12, 90.), 0.


def test_verify_force_projection_and_invalid_previous_load():
    inputs = synthetic()
    assert check_projection(*inputs)['first_projected'] == 26
    inputs[0][5, 13] = 0.
    with pytest.raises(ValueError, match='simultaneous'):
        check_projection(*inputs)


def test_audit_rejects_swapped_foot_or_changed_moment():
    inputs = synthetic()
    changed = deepcopy(inputs)
    changed[4][6, 1] = 1.e-4
    with pytest.raises(AssertionError):
        check_projection(*changed)
    inputs[2]['r_projection'][6, 9] = 0.
    with pytest.raises(AssertionError):
        check_projection(*inputs)


def test_native_load_sum_and_no_silent_rounding():
    rows = np.zeros((1, 14))
    rows[0, 10:] = np.array([125., 13.1, 42., 27.], dtype=np.float32)
    restored = sensor_loads(rows)
    assert restored.dtype == np.float32
    assert float(restored.sum()) != rows.sum()
    rows[0, 10] += 1.e-10
    with pytest.raises(ValueError, match='foot load'):
        sensor_loads(rows)


def test_exact_orientation_without_motor_feedback():
    q = Rotation.from_euler('xyz', [12., -7., 4.], degrees=True).as_quat()
    source = Rotation.from_quat((q*(1.+1.e-7)).astype(np.float32))
    angles = source.as_euler('xyz', degrees=True)
    np.testing.assert_array_equal(sensor_quat(angles), source.as_quat())
    angles[2] += 1.e-8
    with pytest.raises(ValueError, match='quaternion'):
        sensor_quat(angles)


def test_scalar_gain_preserves_cap_rounding_and_vector_precision():
    gain = np.full(12, 90., dtype=np.float32).view(_RecordedGain)
    assert (gain*np.ones(12, dtype=np.float32)).dtype == np.float32
    kp = gain.reshape(3, 4)[:, [0, 3]][0, 0]
    assert kp*.01 == .9
    # W-009 pitch at +39. The worker revoked this foot's authority at +41.
    gradient = .11093187620868024
    delta = -kp*.01/gradient
    assert -gradient*delta/kp > .01
