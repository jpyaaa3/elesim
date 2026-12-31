from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from workbench.research.experiments.go2_diagonal_select_brake import read_left_limits


class TestLeftBrakeCalibration(unittest.TestCase):
    def test_opposite_direction_cannot_overwrite_left_distance(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'braking.csv'
            path.write_text('wait,heading,vx,vy,final_distance_cm,peak_distance_cm\n'
                            '100,0,.8,.35,11.0,12.0\n'
                            '100,0,.8,-.35,9.0,10.0\n')
            self.assertEqual(read_left_limits(path), {(100, 0., .8): [10., .25, 11., 12.]})


class TestMirroredHandoff(unittest.TestCase):
    def test_pair_identity_through_flight_and_asymmetric_touchdown(self):
        import numpy as np
        from workbench.research.experiments.go2_diagonal_select_brake import canonical_diagonal_loads
        right = np.array([False, True])
        for left in (np.zeros(4), np.array([1., 52., 39., 3.]), np.array([60., 4., 1., 40.])):
            pair = np.stack((left, left[[1,0,3,2]]))
            a, b = canonical_diagonal_loads(pair, right)
            np.testing.assert_array_equal(a[0], a[1])
            np.testing.assert_array_equal(b[0], b[1])
            self.assertEqual(a[0] >= b[0], a[1] >= b[1])

    def test_fallback_rule_returns_original_profile(self):
        from workbench.research.experiments.go2_diagonal_select_brake import select_capture
        self.assertEqual(select_capture(None, None, None, 0, 0., 0.), 0)
