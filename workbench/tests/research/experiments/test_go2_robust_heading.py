"""Straight-line feedback uses only actor-visible state, with reflection symmetry."""
import math
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_control import bounded
from workbench.research.experiments.go2_robust_heading import AxisHeading, COLUMNS


def sample(yaw=0., speed=(.8, 0.), rate=0.):
    # No world position, label, terrain state or goal record is available.
    r = Rotation.from_euler('z', [yaw])
    foot = np.array([[.2, .14, .02], [.2, -.14, .02], [-.2, .14, .02], [-.2, -.14, .02]])
    return SimpleNamespace(
        q=np.array([[0.]*4+[.8]*4+[-1.5]*4]),
        world_velocity=np.array([[*speed, 0.]]),
        omega=np.array([[0., 0., rate]]),
        rpy=r.as_euler('xyz'), rot=r.inv(), loads=np.full((1, 4), 50.),
        feet=r.apply(foot)[None])


class HeadingTests(unittest.TestCase):
    def test_hold_and_reset(self):
        c = AxisHeading()
        u = (.8, 0., 0.)
        self.assertFalse(c.step(0, sample(), u).any())
        self.assertTrue(c.step(2, sample(.02), u).any())
        self.assertGreater(c.trace[-1][10], 0.)
        self.assertFalse(c.step(4, sample(.03), u, 'decel').any())
        self.assertFalse(c.step(6, sample(.03), (.8, 0., .1)).any())
        self.assertFalse(c.step(8, sample(.03), (0., 0., 0.)).any())
        self.assertFalse(c.step(10, sample(.03), (.8, .35, 0.)).any())
        stationary = sample(.03, (0., 0.))
        self.assertFalse(c.step(12, stationary, u).any())
        self.assertFalse(c.step(14, sample(.04, (0., 0.)), (-.8, 0., 0.)).any())
        self.assertEqual(c.export()['axis_trace'].shape, (8, len(COLUMNS)))
        self.assertEqual(c.cross, 0.)
        with self.assertRaises(ValueError):
            c.step(15, stationary, u)
        with self.assertRaises(ValueError):
            c.step(14, stationary, u)

    def test_mirror_and_contact_mask(self):
        a, b = AxisHeading(), AxisHeading()
        for k in range(0, 80, 2):
            left = sample(.001*k, (-.014, .35), .03)
            right = sample(-.001*k, (-.014, -.35), -.03)
            left.loads[0, [0, 3]] = 0.
            right.loads[0, [1, 2]] = 0.
            v = a.step(k, left, (0., .35, 0.))
            w = b.step(k, right, (0., -.35, 0.))
            self.assertFalse(v.reshape(3, 4)[:, [0, 3]].any())
            mirror = v.reshape(3, 4)[:, [1, 0, 3, 2]].copy()
            mirror[0] *= -1
            np.testing.assert_allclose(w, mirror.ravel(), atol=1.e-12, rtol=0.)
        self.assertGreater(a.cross, 0.)
        self.assertAlmostEqual(a.cross, -b.cross)
        self.assertGreater(a.trace[-1][10], 0.)
        self.assertLess(b.trace[-1][10], 0.)
        left.loads[0, 1] = 5.
        self.assertFalse(a.step(80, left, (0., .35, 0.)).any())

    def test_wrapped_heading_and_bounded_actuation(self):
        ctrl = AxisHeading()
        prev = np.zeros(12)
        for i in range(120):
            s = sample(math.pi-.01+.0005*i, (-.8, -.1))
            request = ctrl.step(2*i, s, (.8, 0., 0.))
            self.assertLessEqual(abs(request).max(), .03500001)
            self.assertAlmostEqual(ctrl.trace[-1][4], .0005*i)
            applied = bounded(request, prev)
            self.assertLessEqual(abs(applied-prev).max(), .01000001)
            self.assertLessEqual(abs(applied).max(), .04000001)
            prev = applied
        self.assertGreater(ctrl.trace[-1][10], 0.)
        self.assertLessEqual(abs(ctrl.integral), .85)

    def test_feedback_sign_in_small_signal_model(self):
        # Signed, not a physical pass. A positive requested ground moment
        # must reject a positive yaw-rate disturbance in all four directions.
        for vx, vy in ((.8, 0.), (-.8, 0.), (0., .35), (0., -.35)):
            ctrl = AxisHeading()
            yaw, rate = 0., 0.
            for i in range(250):
                c, s = math.cos(yaw), math.sin(yaw)
                state = sample(yaw, (c*vx-s*vy, s*vx+c*vy), rate)
                ctrl.step(2*i, state, (vx, vy, 0.))
                rate += .25*(.035-.06*ctrl.trace[-1][10]-rate)
                yaw += rate*.02
            self.assertLess(abs(yaw), .005)
            self.assertLess(abs(ctrl.cross), .01)


if __name__ == '__main__':
    unittest.main()
