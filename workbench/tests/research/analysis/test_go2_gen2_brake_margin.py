from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from workbench.research.analysis.go2_gen2_brake_margin import forefoot_handoff, front_margin


class TestFrontMargin(TestCase):
    def test_handoff_separates_body_travel_from_toe_travel(self):
        for fore in (0, 1):
            r = np.zeros((29, 59))
            r[:, 0] = np.arange(29)+300
            r[:, 6] = np.linspace(72., 90., 29)
            r[:, 2] = 2.+np.arange(29)*.005
            r[:, 45+3*fore] = 2.05
            r[9:, 45+3*fore] = 2.31
            r[-1, 45+3*fore] = 2.32
            r[:, 11-fore] = 40.
            r[8, 10+fore] = 5.
            r[9:, 10+fore] = 60.
            r[-1, 12] = 8.
            d = forefoot_handoff(r, fore)
            self.assertEqual((d["contact_tick"], d["entry_tick"], d["rear_unloaded_ticks"]),
                             (9, 28, 4))
            self.assertAlmostEqual(d["initial_reach_mm"], 50.)
            self.assertAlmostEqual(d["reach_mm"], 180.)
            self.assertAlmostEqual(d["landing_mm"]+d["toe_after_contact_mm"]
                                   -d["body_ramp_mm"]-d["body_wait_mm"], d["reach_mm"])
            r[15, 10+fore] = 0.
            self.assertEqual(forefoot_handoff(r, fore)["contact_interruptions"], 1)
            for col in (0, 12, 56):
                broken = r.copy()
                broken[-1, col] = 1.
                with self.assertRaises(ValueError):
                    forefoot_handoff(broken, fore)

    def setUp(self):
        self.warm = np.zeros((120, 52))
        self.warm[:, 6:10] = 50.
        self.warm[:, 28:40:3] = .03
        self.s = SimpleNamespace(rpy=np.zeros((1, 3)), pos=np.array([[0., 0., .3]]),
                                 feet=np.array([[[.1, .2, 0.], [.1, -.2, 0.]]]),
                                 loads=np.array([[45., 80., 0., 21.]]),
                                 world_velocity=np.array([[.5, .2, 0.]]))

    def test_heading_and_signed_distance(self):
        for angle in (0., np.pi/2, -1.):
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, s], [-s, c]])
            self.s.rpy[0, 2] = angle
            self.s.feet[0, :, :2] = np.array([[.1, .2], [.1, -.2]]) @ rotation
            self.s.world_velocity[0, :2] = np.array([.5, .2]) @ rotation
            m = front_margin(self.s, self.warm, np.array([.02, 0.]) @ rotation)
            self.assertAlmostEqual(m["static"], .07)
            self.assertAlmostEqual(m["planned"], .05)
            self.assertAlmostEqual(m["extrapolated"], .07-.5*np.sqrt(.3/9.81))

    def test_no_edge_or_offset(self):
        self.s.loads[0, 0] = 5.
        self.assertIsNone(front_margin(self.s, self.warm, np.zeros(3)))
        self.s.loads[0, 0] = 10.
        self.warm[-1, 6] = 0.
        self.assertIsNone(front_margin(self.s, self.warm, np.zeros(3)))
