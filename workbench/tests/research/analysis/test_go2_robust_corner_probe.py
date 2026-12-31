"""Independent preload checks for the first diagonal landing."""
import numpy as np
import pytest

from workbench.research.analysis.go2_robust_corner_probe import first_swing


def trace(previous, current):
    feedback = np.zeros((5, 16))
    feedback[3:, 12:16] = [previous, current]
    return dict(landing_log=[[4, 2, 1, 0, 1, 8, 0, 1]],
                robust_feedback=feedback, stand=np.zeros(12))


@pytest.mark.parametrize("capture", [True, False])
def test_motor_preload_uses_home_joints_even_when_scoring_capture(capture):
    raw = trace([50, 50, 50, 20], [50, 50, 50, 16])
    if capture:
        raw["capture_joints"] = np.ones(12)
    home = np.zeros(12)
    home[[3, 7, 11]] = [-.04, .02, -.08]
    k, toe, share, delta = first_swing(raw, {"joints": home})
    assert (k, toe, share) == (4, 3, .55)
    np.testing.assert_allclose(delta, [.022, -.011, .03], atol=1e-12, rtol=0)


@pytest.mark.parametrize("previous,current", [
    ([50, 50, 50, 5], [50, 50, 50, 6]),
    ([50, 50, 50, 6], [50, 50, 50, 5]),
    ([50, 50, 50, 6], [4, 4, 6, 6]),
])
def test_unconfirmed_support_has_no_retention(previous, current):
    _, _, share, delta = first_swing(trace(previous, current), {"joints": np.ones(12)})
    assert share == 0.
    np.testing.assert_array_equal(delta, np.zeros(3))
