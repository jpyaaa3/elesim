import unittest

import numpy as np

from workbench.research.experiments.go2_diagonal_shared_step import shared_step


class SharedBrakeStepTest(unittest.TestCase):
    def test_distance_conflict_at_one_start_limits_the_shared_update(self):
        base=np.zeros((3,54))
        base[:,0]=[1.2,1.1,1.3]
        base[:,52:]=.98
        slope=np.zeros((3,1,54))
        slope[:,:,0]=-1.
        def correction():
            epsilon=.1
            return shared_step(base,base[:,None]+epsilon*slope,base[:,None]-epsilon*slope,
                               np.ones((1,1)),epsilon).item()
        self.assertAlmostEqual(correction(),.3)
        base[1,52]=1.
        slope[1,0,52]=1.
        self.assertLess(correction(),.01)
