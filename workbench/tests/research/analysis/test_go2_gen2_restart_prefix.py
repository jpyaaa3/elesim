from unittest import TestCase

import numpy as np

from workbench.research.analysis.go2_gen2_restart_prefix import restart_prefix


class TestRestartPrefix(TestCase):
    def setUp(self):
        self.r = np.zeros((55, 59))
        self.r[:, 0] = np.arange(55)
        self.r[:3, 56] = .8
        self.w = np.zeros((54, 19))
        self.w[:, :2] = 1.
        self.p = np.full(54, "hold", dtype="U10")

    def report(self):
        return restart_prefix(self.r, self.w, self.p, 3)

    def test_no_lookahead(self):
        self.r[30:, 9] = 1
        self.assertFalse(self.report()[30]["eligible"])
        self.r[29, 9] = 1
        self.p[33] = "transfer"
        snap = self.report()[30]
        self.assertTrue(snap["eligible"])
        self.assertFalse(snap["even"])
        self.assertEqual(snap["confirmed"], 30)
        self.w[32, 1] = 0.
        self.assertFalse(self.report()[30]["eligible"])

    def test_revoked_and_flicker(self):
        self.r[4:8, 9] = 1
        self.r[12:, 9] = 1
        self.r[34, 9] = 0
        out = self.report()
        self.assertTrue(out[30]["eligible"])
        self.assertEqual(out[50]["revoked"], 31)
        self.assertFalse(out[50]["eligible"])

    def test_partial_and_restarted_histories(self):
        with self.assertRaises(ValueError):
            restart_prefix(self.r[:-2], self.w[:-2], self.p[:-2], 3)
        self.r[44, 56] = .8
        with self.assertRaises(ValueError):
            self.report()
