import unittest

import numpy as np

from workbench.research.experiments.go2_diagonal_stance_qp import project_reactions


class PadReactionProjectionTest(unittest.TestCase):
    def test_friction_faces_edge_and_airborne_pad(self):
        force = np.array([[[2., -2., 1.], [-3., .1, 1.],
                           [1., 2., -4.], [0., 0., 5.]]])
        contact = np.array([[True, True, True, False]])
        actual = project_reactions(force, 1., contact)
        expected = np.array([[[1., -1., 2.], [-2., 0., 2.],
                              [0., 0., 0.], [0., 0., 0.]]])
        np.testing.assert_allclose(actual, expected)
