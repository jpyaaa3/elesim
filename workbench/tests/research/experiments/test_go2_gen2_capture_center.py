from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from workbench.research.experiments.go2_gen2_capture_center import curb_advance


class TestCaptureCenter(TestCase):
    def setUp(self):
        feet = np.array([[.20, .12, 0.], [.20, -.12, 0.], [-.20, .12, 0.], [-.20, -.12, 0.]])
        self.b = SimpleNamespace(guarded=True, ref=dict(feet=feet), attitude=[0., .15, 0.],
                                 origin=np.array([0., 0., .30]), center=np.array([.04, .01, .30]),
                                 anchors=feet.copy(), targets=feet+[.04, .01, 0.])
        self.s = SimpleNamespace(loads=np.array([[90., 77., 20., 0.]]),
                                 feet=feet[None].copy(), world_velocity=np.array([[.22, .1, 0.]]))
        self.s.feet[0, 0, 0] = .12

    def test_partial_and_full(self):
        for reach, expected in ((.16, .04), (.12, .02), (.06, 0.)):
            self.s.feet[0, 0, 0] = reach
            curb_advance(self.b, self.s)
            np.testing.assert_allclose(self.b.center, [expected, .01, .30], atol=1e-12)
            np.testing.assert_allclose(self.b.targets, self.b.anchors+[expected, .01, 0.])
            np.testing.assert_array_equal(self.b.anchors, self.b.ref['feet'])

    def test_heading_and_other_side(self):
        self.b.attitude[2] = np.pi/2
        self.s.feet[0, :2, 1] = [.18, .115]
        self.b.center[:2] = [.01, .04]
        curb_advance(self.b, self.s)
        np.testing.assert_allclose(self.b.center, [.01, .015, .30])

    def test_preserve_other_entries(self):
        for loads, speed, pitch in (([90, 77, 80, 80], .22, .15), ([5, 150, 40, 10], .22, .15),
                                    ([90, 77, 20, 0], -.2, .15), ([90, 77, 20, 0], .22, .05)):
            self.s.loads[0] = loads
            self.s.world_velocity[0, 0] = speed
            self.b.attitude[1] = pitch
            curb_advance(self.b, self.s)
            np.testing.assert_array_equal(self.b.center, [.04, .01, .30])
