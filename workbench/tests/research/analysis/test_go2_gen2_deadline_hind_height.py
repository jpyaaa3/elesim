"""Geometry and world-height accounting without recorded trajectories."""
from math import cos, sin
import unittest

import numpy as np

from workbench.research.analysis.go2_gen2_deadline_hind_height import feet, split_height


def rotation_x(a):
    return np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])


def rotation_y(a):
    return np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])


class HindHeightTest(unittest.TestCase):
    def test_zero_angles_include_foot_collision_offset(self):
        # The sphere centre is 2 mm behind the fixed foot joint along calf X.
        expected = np.array([[[.1914, .142, -.426], [.1914, -.142, -.426],
                              [-.1954, .142, -.426], [-.1954, -.142, -.426]]])
        np.testing.assert_allclose(feet(np.zeros((1, 4, 3))), expected, rtol=0., atol=1.e-12)

    def test_mirrored_hips(self):
        q = np.array([[[.25, .8, -1.45], [-.25, .8, -1.45],
                       [-.13, 1.1, -1.8], [.13, 1.1, -1.8]]])
        p = feet(q)
        np.testing.assert_allclose(p[:, 1::2], p[:, ::2] * [1., -1., 1.], rtol=0., atol=1.e-12)

    def test_mixed_rotations_against_serial_link_transforms(self):
        q = np.array([[[.32, .7, -1.6], [-.24, .9, -1.1],
                       [.19, 1.2, -2.], [.11, .4, -1.3]]])
        q = np.concatenate((q, q + [.03, -.04, .07]))
        p = feet(q)
        self.assertEqual(p.shape, (2, 4, 3))
        for t, frame in enumerate(q):
            for leg, (hip, thigh, calf) in enumerate(frame):
                side = 1 if leg % 2 == 0 else -1
                mount = np.array([.1934 if leg < 2 else -.1934, side * .0465, 0.])
                toe = rotation_y(calf) @ [-.002, 0., -.213]
                knee = rotation_y(thigh) @ ([0., 0., -.213] + toe)
                expected = mount + rotation_x(hip) @ ([0., side * .0955, 0.] + knee)
                np.testing.assert_allclose(p[t, leg], expected, rtol=0., atol=1.e-12)

    def test_height_uses_previous_point_and_current_up(self):
        z = np.array([.35, .34, .37])
        up = np.array([[0., 0., 1.], [.6, 0., .8], [0., -.8, .6]])
        points = feet(np.zeros((3, 4, 3)))
        points[1] += [.01, -.02, .03]
        points[2] += np.arange(12).reshape(4, 3) * .001
        parts = split_height(z, up, points)
        self.assertEqual(set(parts), {"base", "attitude", "joint", "total"})
        for part in parts.values():
            self.assertEqual(part.shape, (2, 4))
        for t in range(2):
            base = z[t+1] - z[t]
            attitude = points[t] @ (up[t+1] - up[t])
            joint = (points[t+1] - points[t]) @ up[t+1]
            world = (z[t+1] + points[t+1] @ up[t+1]) - (z[t] + points[t] @ up[t])
            for key, value in (("base", base), ("attitude", attitude), ("joint", joint),
                               ("total", world)):
                np.testing.assert_allclose(parts[key][t], value, rtol=0., atol=1.e-12)
        np.testing.assert_allclose(parts["base"] + parts["attitude"] + parts["joint"],
                                   parts["total"], rtol=0., atol=1.e-12)
