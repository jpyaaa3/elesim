import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_catch_balance import MODES, offset, CatchGoals
from workbench.research.experiments.go2_repair_home_landing import leg_jacobians


class CatchTest(unittest.TestCase):
    q = np.repeat([0., .8, -1.5], 4)
    loads = np.array([50., 0., 0., 70.])

    def command(self, mode, tick=25, heading=0., loads=None):
        return offset(mode, tick, self.q, self.loads if loads is None else loads,
                      Rotation.from_euler("z", heading), heading)

    def test_timing_and_unload(self):
        for tick in (0, 20, 40, 220):
            self.assertFalse(self.command("joint", tick).any())
        for leg in (0, 3):
            loads = self.loads.copy()
            loads[leg] = 10.
            self.assertFalse(self.command("joint", loads=loads).any())
        self.assertFalse(self.command("zero").any())
        with self.assertRaises(ValueError):
            self.command("other")

    def test_effort(self):
        d = self.command("joint")
        self.assertLessEqual(abs(d).max(), .010)
        np.testing.assert_allclose(d, self.command("coast")+self.command("spread"))
        np.testing.assert_allclose(d, self.command("joint", heading=1.2))
        np.testing.assert_allclose(d*.2, self.command("joint", 21))
        for leg, jac in enumerate(leg_jacobians(self.q)):
            force = np.linalg.solve(jac.T, 90*d[leg::4])
            expected = [(-1.8, 1.5, 0.), (0.,)*3, (0.,)*3, (-1.8, -1.5, 0.)]
            np.testing.assert_allclose(force, expected[leg], atol=1.e-12)

    def test_hold(self):
        class Base:
            start = .20

            def goals(self, *args):
                return np.full((1, 12), .01), [True], [True]

        goals = CatchGoals(Base(), "joint")
        out, _, _ = goals.goals([.24], self.q[None], None, None, None, self.loads[None], None, None)
        np.testing.assert_array_equal(out, np.full((1, 12), .01))
        self.assertFalse(goals.trace[0][1:].any())
