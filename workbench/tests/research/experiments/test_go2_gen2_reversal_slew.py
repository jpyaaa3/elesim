import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_reversal_slew import ReversalSlew


@pytest.mark.parametrize("side", [-.35, .35])
def test_limit_only_after_sign_change(side):
    step = ReversalSlew()
    initial, final = (0, side, .8), (0, -side, .8)
    goal = np.array([.51, -.51, .02])
    step.apply(initial, goal)
    step.apply(initial, goal * 0)
    for x in (.2, .4, .51):
        np.testing.assert_allclose(step.apply(final, goal), [x, -x, .02])
    assert not step.active
    assert step.apply(final, -goal)[0] == -.51
    step.apply(initial, goal)
    assert step.active
    np.testing.assert_array_equal(step.apply((0, 0, 0), goal), goal)
    assert not step.active
