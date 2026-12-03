"""Tracking-box certificates must preserve the existing self-collision margin."""
import itertools
from pathlib import Path
import time

import numpy as np
import pytest
from scipy.stats import qmc

from elesim_pilot.robot.arm.self_collision import ArmSelfCollision


@pytest.fixture(scope='module')
def arm():
    root = Path(__file__).resolve().parents[4] / 'payload/data/models/planning/zed-mini'
    return ArmSelfCollision(root, joint_uncertainty=[.001, .015, .015, .015])


def candidate(arm, index):
    sample = qmc.Halton(4, scramble=True, seed=41).random(1024)[index]
    return sample * np.ptp(arm.bounds, axis=1) + arm.bounds[:, 0]


def test_recorded_coarse_false_rejection_certifies_without_weakening_uncertainty(arm):
    q = candidate(arm, 253)
    assert not arm.configuration_free(q, uncertainty_scale=2.)
    result = arm.certify_uncertainty_box(q, uncertainty_scale=2., max_boxes=512)
    assert result['accepted'] and result['reason'] == 'certified'
    assert result['minimum_surplus_m'] > 0
    for signs in itertools.product((-1, 1), repeat=4):
        actual = q + np.array(signs) * 2 * arm.uncertainty
        assert np.min(arm.pair_clearances(actual)) > arm.margin_m


def test_unsafe_configuration_has_a_witness_not_an_acceptance(arm):
    q = np.array([-.07276929,.23563665,.45083299,-.14086215])
    result = arm.certify_uncertainty_box(q, uncertainty_scale=2., max_boxes=512)
    assert not result['accepted'] and result['reason'] == 'margin_witness'
    assert np.min(arm.pair_clearances(np.asarray(result['witness_q']))) <= arm.margin_m


def test_budget_exhaustion_and_joint_limits_never_admit(arm):
    q = candidate(arm, 253)
    limited = arm.certify_uncertainty_box(q, uncertainty_scale=2., max_boxes=1)
    assert not limited['accepted'] and limited['reason'] == 'budget_exhausted'
    expired = arm.certify_uncertainty_box(q, uncertainty_scale=2., max_boxes=512,
                                          deadline=time.monotonic()-1.)
    assert not expired['accepted'] and expired['reason'] == 'budget_exhausted' and expired['checked']==0
    boundary = q.copy(); boundary[0] = arm.bounds[0, 1]
    outside = arm.certify_uncertainty_box(boundary, uncertainty_scale=2., max_boxes=512)
    assert not outside['accepted'] and outside['reason'] == 'uncertainty_outside_joint_limits'


def test_cancelled_search_never_returns_a_certificate(arm):
    with pytest.raises(InterruptedError, match='cancelled'):
        arm.certify_uncertainty_box(candidate(arm, 253), uncertainty_scale=2.,
                                    max_boxes=512, cancelled=lambda: True)
