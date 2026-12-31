"""No robot, GPU or archived trajectory required."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_wrench_map_impacts as m


def trace():
    # Body and housing point to world +Y. Housing moves away from the body.
    n = m.WIDTH
    xyz = np.zeros((n, 2, 3))
    xyz[:, 0, :] = [1., 2., 3.]
    xyz[:, 1, :] = xyz[:, 0, :]
    xyz[:, 1, 1] += np.arange(n) * .001
    wxyz = np.tile(np.sqrt(.5)*np.array([1., 0., 0., 1.]), (n, 2))
    return dict(held_ticks=np.arange(n)+12, held_samples=np.c_[np.zeros((n, 14)), xyz.reshape(n, 6), wxyz],
                links=np.array(["base", "housing"]), domain_force=np.empty(0), g2_applied=np.empty(0))


class TestImpactMap(TestCase):
    def test_motion_lever_sign_and_rotation(self):
        body = Rotation.from_euler("z", [90., 90.], degrees=True)
        base = np.array([[3., 2., 0.], [1., 2., 3.]])
        world = base + np.array([[0., .1, 0.], [0., .2, 0.]])
        result = m._transport(base, body, world, np.array([[2., 0., 0.], [0., 0., -3.]]))
        np.testing.assert_allclose(result[0], [0., -2., 0., 0., 0., -.2], atol=1e-14)
        np.testing.assert_allclose(result[1], [0., 0., -3., 0., .6, 0.], atol=1e-14)
        self.assertFalse(result[2:].any())

    def test_seeded_profiles_and_applied_moment(self):
        for stage in (4, 5, 6):
            with self.subTest(stage=stage), patch.object(m, "Surface") as mesh:
                mesh.return_value.sample.return_value = dict(
                    link="housing", point_local_m=[.1, 0., 0.], collision="housing", face=3,
                    outward_local=[0., 0., 1.])
                result = m.sample_impacts(trace(), seed=42, start_tick=12, stage=stage)
                self.assertEqual(mesh.return_value.exposure.call_count, 12)
                self.assertEqual(set(result["region"]), set(m.REGIONS))
                self.assertEqual(result["spherical"].sum(), 0 if stage == 4 else 48)
                force = result["wrench"][:, :, :3]
                self.assertEqual(force.shape, (96, 20, 3))
                magnitudes = np.linalg.norm(force, axis=2)
                self.assertLessEqual(magnitudes.max(), 40. + 1e-12)
                self.assertAlmostEqual(result["impulse_ns"].max(), .9 if stage == 4 else 2.)
                if stage == 4:
                    self.assertFalse(force[:, :, 2].any())
                else:
                    self.assertTrue(np.any(result["ticks"] > result["requested_ticks"]))
                np.testing.assert_allclose(.01*magnitudes.sum(axis=1), result["impulse_ns"])
                np.testing.assert_array_equal(np.count_nonzero(magnitudes, axis=1), result["ticks"])
                arm = np.zeros((20, 3))
                arm[:, 0] = .1 + np.arange(20)*.001
                np.testing.assert_allclose(result["wrench"][:, :, 3:], np.cross(arm, force), atol=1e-12)
                np.testing.assert_allclose(result["wrench"][np.arange(96), result["peak_tick"]-12],
                                           result["peak"])

    def test_reject_incomplete_and_already_disturbed_records(self):
        for patch_data in (dict(domain_force=np.zeros(3)), dict(g2_applied=np.ones(1)),
                           dict(held_ticks=np.arange(20)+11)):
            with self.assertRaisesRegex(ValueError, "undisturbed"):
                m.sample_impacts(dict(trace(), **patch_data), seed=12, start_tick=12)
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            m.sample_impacts(trace(), seed=12, start_tick=12, directions=3)
