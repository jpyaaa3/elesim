"""Rigid motion, contact slip, and the two-support cylinder estimate."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis.d100_contact import (
    material_delta, relative_motion, spin_tilt, squeeze_step,
)


def test_common_rigid_motion_preserves_material_contact():
    origins = np.array([[.2, -.3, .5], [.4, .1, .2]])
    frames = Rotation.from_euler('xyz', [[.3, .2, .7], [-.2, .1, .6]]).as_matrix()
    step = Rotation.from_rotvec([.02, -.06, .08]).as_matrix()
    shift = np.array([.01, .04, -.02])
    point = np.array([.26, -.1, .44])
    delta = material_delta(origins, origins @ step.T + shift, frames, step @ frames, point)
    expected = step @ point + shift - point
    np.testing.assert_allclose(delta, [expected, expected], atol=1e-14)


def test_rolling_contact_and_sliding_with_the_same_center_motion():
    # At the lower point, rotation cancels horizontal travel in the first
    # case. Both cases include the same tangential translation of the support.
    angle, radius = .02, .05
    dx = radius*np.sin(angle)
    start = np.array([0., 0., radius])
    support = np.array([[.002, 0., 0.]])
    end = start + support + [dx, 0., 0.]
    rotations = Rotation.from_euler('y', [angle, 0.]).as_matrix()
    obj = material_delta(start, end, np.eye(3), rotations, np.zeros(3))
    normals = np.tile([0., 0., 1.], (2, 1))
    axes = np.tile([0., 1., 0.], (2, 1))
    tangent, around, axial = relative_motion(obj, support, normals, axes)
    np.testing.assert_allclose(tangent, [[0., 0., 0.], [dx, 0., 0.]], atol=1e-14)
    np.testing.assert_allclose(around, [0., -dx], atol=1e-14)
    np.testing.assert_allclose(axial, 0., atol=1e-14)


def test_normal_indentation_is_excluded_and_axial_slip_is_signed():
    step = np.array([[.001, -.002, 0.]])
    axis = np.array([[0., 1., 0.]])
    _, around, axial = relative_motion(step, np.zeros_like(step), np.array([[1., 0., 0.]]), axis)
    np.testing.assert_allclose(around, 0.)
    np.testing.assert_allclose(axial, -.002)
    with pytest.raises(ValueError, match='radial'):
        relative_motion(step, np.zeros_like(step), axis, axis)


def test_spin_and_tilt_are_relative_to_the_original_cylinder_axis():
    start = Rotation.from_euler('xyz', [.4, -.9, .2])
    end = start * Rotation.from_euler('x', .13) * Rotation.from_euler('z', -.21)
    np.testing.assert_allclose(spin_tilt(start.as_matrix(), end.as_matrix()), [-.21, .13])


def test_inward_motion_of_inclined_supports_predicts_upward_travel():
    normal = np.array([[.8, 0., .6], [-.8, 0., .6]])
    motion = np.array([[.003, 0., 0.], [-.003, 0., 0.]])
    delta = squeeze_step(np.array([1, 1]), normal, np.array([15., 23.]), motion, 2)
    assert np.isnan(delta[0]).all()
    np.testing.assert_allclose(delta[1], [0., .004], atol=1e-14)


def test_parallel_or_unloaded_supports_do_not_identify_center_motion():
    normal = np.array([[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.], [0., 0., 1.]])
    delta = squeeze_step(np.array([0, 0, 1, 1]), normal, np.array([2., 3., 2., 0.]),
                         normal*.001, 2)
    assert np.isnan(delta).all()
