from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from workbench.research.experiments.go2_gen2_restart_handover import blend_request, opportunity


class TestHandover(TestCase):
    def test_motor_order_and_live_pd(self):
        held = np.array([0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11])*.01
        q = np.arange(12)*.01
        zeros = np.zeros(12)
        kp, kd = np.full(12, 90.), np.full(12, 6.)
        fresh = np.full(12, 9.)
        for age in range(6):
            u = (age+1)/6
            weight = u*u*(3.-2.*u)
            out = blend_request(age, held, q, zeros, kp, kd, fresh)
            np.testing.assert_allclose(out, weight*fresh)
            out = blend_request(age, held, q+.02, zeros, kp, kd, fresh)
            np.testing.assert_allclose(out, weight*fresh-(1-weight)*1.8)

    def test_speed_limits_and_expiry(self):
        z, one = np.zeros(12), np.ones(12)
        for sign in (-1, 1):
            for age in range(6):
                out = blend_request(age, 100*sign*one, z, 30*sign*one, one, z, 25*sign*one)
                np.testing.assert_array_equal(out, z)
        with self.assertRaises(ValueError):
            blend_request(6, z, z, z, one, z, z)

    def setUp(self):
        self.brake = SimpleNamespace(age=17, leg=2, step=10, swing_ticks=10, bearing=1,
                                     fault="", hold=False, landing_loads=None, phase="place_RL")
        self.old = np.full(4, 25.)
        self.sample = SimpleNamespace(loads=np.full((1, 4), 35.))

    def check(self, tick=80):
        return opportunity(self.brake, tick, self.old, self.sample)

    def test_two_observations_and_50hz(self):
        self.assertEqual(self.check(), "touchdown")
        self.assertIsNone(self.check(81))
        self.old[0] = 5.
        self.assertIsNone(self.check())
        self.old[0] = 20.
        self.sample.loads[0, 2] = 5.
        self.assertIsNone(self.check())
        self.assertEqual(self.brake.bearing, 1)

    def test_no_mid_swing_or_stale_contact(self):
        self.brake.bearing = 0
        for step in range(1, 13):
            self.brake.step = step
            self.assertIsNone(self.check())
        self.brake.step = 0
        self.assertEqual(self.check(), "before_lift")
        self.brake.landing_loads = object()
        self.assertIsNone(self.check())

    def test_keep_stand_and_fault_paths(self):
        self.brake.leg = None
        self.brake.phase = "transfer"
        self.assertEqual(self.check(), "transfer")
        self.brake.phase = "settle"
        self.assertEqual(self.check(), "settle")
        self.brake.hold = True
        self.assertIsNone(self.check())
        self.brake.hold = False
        self.brake.fault = "unloaded_stand"
        self.assertIsNone(self.check())
        self.old[2] = np.nan
        with self.assertRaises(ValueError):
            self.check()
