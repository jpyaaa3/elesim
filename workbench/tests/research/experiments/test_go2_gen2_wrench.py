"""Analytic host checks, independent of the GPU solver."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from workbench.research.experiments.go2_gen2_wrench import apply_wrench, audit_impulse, pulse


class TestWrench(TestCase):
    def setUp(self):
        self.robot = Mock()
        self.robot.get_link.return_value = SimpleNamespace(name="base", idx_local=3)
        frames = SimpleNamespace(link_origin="origin", link_COM="com")
        self.ab = SimpleNamespace(array=np.ravel, gs=SimpleNamespace(link_ref_frame=frames))
        self.robot.get_links_pos.side_effect = lambda **kw: (
            [[1, 2, 3]] if kw["ref"] == "origin" else [[1, 2.1, 3]])
        self.robot.get_links_quat.return_value = [[.5**.5, 0., 0., .5**.5]]

    def apply(self, point):
        return apply_wrench(self.robot, self.ab, "base", point, [0., 0., 10.])

    def test_rotated_offset(self):
        # 0.3 m authored X becomes world Y. Payload COM is 0.1 m along Y.
        row = self.apply([.3, 0, 0])
        np.testing.assert_allclose(row['point_world_m'], [1, 2.3, 3])
        self.robot.apply_links_external_wrench.assert_called_once()
        kwargs = self.robot.apply_links_external_wrench.call_args.kwargs
        np.testing.assert_allclose(kwargs.pop("force"), [[0, 0, 10]])
        np.testing.assert_allclose(kwargs.pop("torque"), [[2, 0, 0]], atol=1e-12)
        self.assertEqual(kwargs, dict(links_idx_local=[3], local=False, ref='com'))
        self.robot.get_links_pos.side_effect = lambda **kw: (
            [[1, 2, 3]] if kw["ref"] == "origin" else [[1, 2.4, 3]])
        np.testing.assert_allclose(self.apply([.3, 0, 0])['torque_world_nm'], [-1, 0, 0], atol=1e-12)

    def test_integrals(self):
        rows = [self.apply([.3, 0, 0]) for _ in range(10)]
        samples = np.tile([0., 0., 10., 2., 0., 0.], (10, 4, 1))
        zero = np.zeros(6)
        audit = audit_impulse(rows, samples, zero)
        self.assertTrue(audit['passed'])
        np.testing.assert_allclose(audit['applied'], [0, 0, 1, .2, 0, 0])
        self.assertFalse(audit_impulse(rows, samples, samples[0, 0])['passed'])
        for idx, factor in ((2, 1.011), (3, 1.021), (3, -1), (2, 4)):
            bad = samples.copy()
            bad[:, :, idx] *= factor
            self.assertFalse(audit_impulse(rows, bad, zero)['passed'])
        samples[0, 0] *= 2
        samples[0, 1] *= 0
        self.assertFalse(audit_impulse(rows, samples, zero)['passed'])
        with self.assertRaises(ValueError):
            audit_impulse(rows, samples[:, :3], zero)
        samples[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            audit_impulse(rows, samples, zero)

    def test_com(self):
        rows = [self.apply(None) for _ in range(10)]
        samples = np.tile([0., 0., 10., .009, 0., 0.], (10, 4, 1))
        self.assertTrue(audit_impulse(rows, samples, np.zeros(6))['passed'])
        samples[:, :, 3] = .011
        self.assertFalse(audit_impulse(rows, samples, np.zeros(6))['passed'])
        rows[0]['torque_world_nm'] = [1., 0., 0.]
        with self.assertRaises(ValueError):
            audit_impulse(rows, samples, np.zeros(6))

    def test_pulses(self):
        for ticks in range(5, 21):
            force = pulse([0, -.6, .8], .9, ticks)
            np.testing.assert_allclose(force.sum(axis=0) * .01, [0, -.54, .72])
            np.testing.assert_allclose(force, force[::-1])
        with self.assertRaises(ValueError):
            pulse([1, 0, 0], 2., 5)
        with self.assertRaises(ValueError):
            pulse([1, 0, 0], 1., 11.2)

    def test_invalid_points_and_aliases(self):
        with self.assertRaises(ValueError):
            self.apply([float("inf"), 0, 0])
        self.robot.get_link.return_value.name = "other"
        with self.assertRaises(ValueError):
            self.apply(None)
        self.robot.apply_links_external_wrench.assert_not_called()

    def test_edge_substep_is_not_hidden_by_integrated_tolerance(self):
        forces = pulse([0., 0., 1.], .6, 12)
        samples = np.repeat(np.c_[forces, np.zeros_like(forces)][:, None, :], 4, axis=1)
        commands = [dict(force_world_n=f, torque_world_nm=np.zeros(3), point_world_m=np.zeros(3),
                         com_world_m=np.zeros(3)) for f in forces]
        for factor in (0., 2., -1.):
            bad = samples.copy()
            bad[0, 0] *= factor
            result = audit_impulse(commands, bad, np.zeros(6))
            self.assertLess(result["force_relative_error"], .01)
            self.assertEqual(result["invalid_substeps"], 1)
            self.assertFalse(result["passed"])
