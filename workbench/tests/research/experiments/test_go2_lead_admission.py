import numpy as np
import pytest

from workbench.research.experiments.go2_compound_domains import CAPTURE, HOME, TRACKING
from workbench.research.experiments.go2_lead_admission import admission


def arm_values(joints):
    return np.r_[np.repeat(joints, (1, 1, 5, 5)), .5, -.5]


def test_decision_uses_only_initial_measured_arm():
    np.testing.assert_array_equal(admission(arm_values(HOME)), [1., 0., 0.])
    np.testing.assert_allclose(admission(arm_values(CAPTURE)), [0., .01793063, 1.52703309])


@pytest.mark.parametrize('column', range(12))
def test_each_joint_independently_disables_prediction(column):
    measured = arm_values(HOME)
    tolerance = np.repeat(TRACKING, (1, 1, 5, 5))[column]
    measured[column] += tolerance*.99
    assert admission(measured)[0] == 1.
    measured[column] += tolerance*.02
    assert admission(measured)[0] == 0.


@pytest.mark.parametrize('invalid', [[], [0.]*12, [0.]*13+[np.nan], np.zeros((14, 1))])
def test_incomplete_or_ambiguous_measurement_is_an_error(invalid):
    with pytest.raises(ValueError):
        admission(invalid)
