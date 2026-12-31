import numpy as np
import pytest

from workbench.research.experiments.go2_compound_reward import terminal_reward, tracking_reward


def test_signed_tracking_controls():
    np.testing.assert_allclose(
        tracking_reward([1, 1, 0, 0, 1, 1.5], [1, 0, 1, 0, -1, 1.5]),
        [1, .4, .4, 0, -.2, .5], atol=1e-12)
    assert tracking_reward(.9, .9) > tracking_reward(1, 1, stance_drift_m=.02)
    assert tracking_reward(1, 1, cross_mps=-.1) == tracking_reward(1, 1, cross_mps=.1)


def test_fault_cannot_improve_return_by_skipping_costs():
    worst = tracking_reward(-1, -1, cross_mps=1, tilt_deg=30,
                            stance_drift_m=.05, residual_delta_fraction=2.)
    assert worst == pytest.approx(-2)
    failure = terminal_reward(home=False, fault=False, remaining_motion_steps=0)
    for remaining in (1, 50, 175):
        early = terminal_reward(home=False, fault=True, remaining_motion_steps=remaining)
        assert early == pytest.approx(worst * remaining + failure)
        assert early < worst * sum(.99**i for i in range(remaining)) + .99**remaining * failure
    assert terminal_reward(home=True, fault=False, remaining_motion_steps=0) > failure
