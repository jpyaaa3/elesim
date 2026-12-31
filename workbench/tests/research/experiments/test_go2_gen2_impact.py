from dataclasses import replace
from unittest import TestCase

import numpy as np

from workbench.research.experiments.go2_gen2_impact import Impact, direction, schedule


class TestImpact(TestCase):
    event = Impact("arm", "node3", (.02, .01, .04), 100, 10, .9, (.6, -.8, 0.))

    def test_boundaries(self):
        for strength in (.1, .9):
            for length in (10, 20):
                event = replace(self.event, impulse_ns=strength, requested_ticks=length)
                [(f, end)] = schedule([event], 4, 170)
                self.assertEqual(end, 150 + length)
                np.testing.assert_allclose(f.sum(axis=0)*.01, np.array(event.direction_world)*strength)

    def test_duration_grows_at_fixed_impulse(self):
        for length in range(5, 21):
            event = replace(self.event, impulse_ns=2., requested_ticks=length)
            [(f, end)] = schedule([event], 5, 170)
            self.assertEqual(len(f), max(8, length))
            self.assertEqual(end, 150 + len(f))
            self.assertLessEqual(np.linalg.norm(f, axis=1).max(), 40.)
            np.testing.assert_allclose(f.sum(axis=0)*.01, [1.2, -1.6, 0.], atol=1e-12)

    def test_stage_limits(self):
        for change in (dict(region="unknown"), dict(link=" "), dict(point_local_m=None),
                       dict(point_local_m=(0., np.nan, 0.)), dict(direction_world=(0.,0.,1.)),
                       dict(direction_world=(0.,0.,0.)), dict(start=-1), dict(start=True),
                       dict(requested_ticks=9), dict(requested_ticks=21), dict(impulse_ns=.91)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                schedule([replace(self.event, **change)], 4, 300)

    def test_no_recovery_extension(self):
        def plan(*starts):
            return [replace(self.event, start=start) for start in starts]
        for starts in [(100,), (100, 159), (100, 2941), (100, 200, 300, 400, 500)]:
            with self.assertRaises(ValueError):
                schedule(plan(*starts), 6, 3000)
        self.assertEqual([end for _, end in schedule(plan(100, 160, 2940), 6, 3000)],
                         [160, 220, 3000])

    def test_directions(self):
        rng = np.random.default_rng(61)
        for spherical in (False, True):
            vectors = np.array([direction(rng, spherical=spherical) for _ in range(5000)])
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.)
            np.testing.assert_allclose(vectors.mean(axis=0), 0., atol=.03)
            expected = [1/3]*3 if spherical else [.5, .5, 0.]
            np.testing.assert_allclose((vectors**2).mean(axis=0), expected, atol=.025)
