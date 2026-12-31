from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_brake_support import (
    baseline, losing_contact, stance_offset, support_center, weak_rear,
)


def test_yaw_only_and_unsteady_measurement():
    warm = np.zeros((120, 52))
    warm[:, :3] = [2., -1., .3]
    warm[:, 3:6] = [.02, .01, np.pi/2]
    warm[:, 6:10] = [65., 65., 35., 35.]
    feet = np.array([[-.17, .2, -.28], [.17, .2, -.28], [-.17, -.26, -.28], [.17, -.26, -.28]])
    warm[:, 28:40] = (feet+warm[0, :3]).ravel()
    offset = stance_offset(warm)
    support = baseline(warm)
    assert weak_rear([67., 80., 14., 7.], 0, support)
    assert weak_rear([80., 67., 7., 14.], 1, support)
    assert not weak_rear([67., 60., 34., 7.], 0, support)
    assert not weak_rear([67., 80., 14., 7.], 0, None)
    np.testing.assert_allclose(offset, [.039, 0.], atol=1e-12)
    state = SimpleNamespace(pos=warm[:1, :3])
    np.testing.assert_allclose(support_center(state, -np.pi/2, offset), [2., -1.039])
    np.testing.assert_allclose(support_center(state, 0., None), [2.01, -1.])
    warm[100, 6] = 5.
    assert stance_offset(warm) is None
    warm[100, 6] = 100.
    assert stance_offset(warm) is None
    warm[100, 6] = np.nan
    with pytest.raises(ValueError):
        stance_offset(warm)


def test_bounce_does_not_count_as_a_stable_landing():
    assert losing_contact(46.7, 7.4, 168.)
    assert not losing_contact(6., 7.4, 168.)
    assert not losing_contact(46.7, 30., 168.)
    assert not losing_contact(40., 21., 200.)
