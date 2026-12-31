import numpy as np
import pytest

from workbench.research.analysis.go2_robust_swing_axis import Probe
from workbench.research.experiments.go2_robust_rear_axis import RearAxis


@pytest.mark.parametrize('contact', [76, 80, 89, 90, 98])
def test_rear_only_until_contact_even_if_rebound(contact):
    control = RearAxis(Probe(), 1)
    q = np.repeat([[0., .7, -1.4]], 4, axis=1)
    feet = np.zeros((1,4,3))
    feet[0,:2,1] = .02
    body = np.array([[0.,0.,.33,1.,0.,0.,0.]])
    for tick in range(69, 95):
        loads = np.array([[60., 40.*(tick >= 80), 1.01*(tick == contact), 60.]])
        goal, _, _ = control.goals(np.array([tick*.01]), q, None, None, feet,
                                   loads, body, np.zeros(1))
        np.testing.assert_array_equal(goal[0], control.trace[-1][4:])
        if tick >= 80:
            assert not goal[0,np.arange(12)%4 != 2].any()
            assert bool(goal.any()) == (tick < contact and tick <= 90)
