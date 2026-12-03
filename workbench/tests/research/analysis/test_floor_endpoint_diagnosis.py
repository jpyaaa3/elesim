"""Sanity checks for the offline collision-box certificate."""
import numpy as np

from workbench.research.analysis.floor_endpoint_diagnosis import certify_self_box


class ToyArm:
    bounds = np.array([[-2., 2.]] * 4)
    uncertainty = np.array([.5, 0., 0., 0.])
    margin_m = .002

    def __init__(self, gap, lipschitz):
        self.gap = gap
        self.pair_lipschitz = np.array([[lipschitz, 0., 0., 0.]])

    def pair_clearances(self, q, *, uncertainty_scale):
        return np.array([self.gap(q[0])])


def test_subdivision_can_certify_a_safe_box_with_a_loose_global_bound():
    arm = ToyArm(lambda x: .1 + .001 * x * x, .1)
    result = certify_self_box(arm, np.zeros(4))
    assert result['status'] == 'certified'
    assert result['checked'] > 1
    assert result['minimum_surplus_mm'] > 0


def test_a_margin_violation_is_not_certified():
    arm = ToyArm(lambda x: .004 - .004 * abs(x), .004)
    result = certify_self_box(arm, np.zeros(4))
    assert result['status'] == 'margin_witness'
    assert result['gap_mm'] <= 2.


def test_exhausting_a_budget_is_not_reported_as_a_proof():
    arm = ToyArm(lambda x: .1 + .001 * x * x, .1)
    result = certify_self_box(arm, np.zeros(4), max_boxes=1)
    assert result['status'] == 'budget_exhausted'
    assert result['remaining'] > 0
