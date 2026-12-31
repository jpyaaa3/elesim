"""CPU contract tests for the E3 collision surface and independent audit."""
from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np

from workbench.research.experiments import go2_robust_terrain as terrain
from workbench.research.experiments.go2_robust_reserve_cases import _three


@dataclass
class Sample:
    pos: np.ndarray
    feet: np.ndarray
    loads: np.ndarray


def standing():
    return dict(body=np.array([0., 0., .3]), rpy=np.zeros(3),
                feet=np.array([[.2, .15, -.278], [.2, -.15, -.278],
                               [-.2, .15, -.278], [-.2, -.15, -.278]]))


def fixture(case, distance=5.5):
    """Artificial rows with known geometry, for checking the scorer only."""
    c = terrain.Course(case['physical']['terrain'])
    n = case['n']
    count = n+221
    travel = distance*np.minimum(np.arange(count)/n, 1.)
    xy = np.zeros((count, 5, 2))
    xy[:, 1:, :] = standing()['feet'][:, :2]
    xy += travel[:, None, None]*c.along
    heights = c.interpolate(xy)
    world = np.concatenate((xy, heights[:, :, None]), -1)
    world[:, 0, 2] += .3
    world[:, 1:, 2] += .022
    relative = world.copy()
    relative[:, :, 2] -= heights[:, [0]]
    estimate = np.median(heights[:, 1:], axis=1)
    estimate[np.abs(estimate) <= .01] = 0.
    rows = np.zeros((count, 59))
    rows[:, 0] = np.arange(count)
    rows[:, 1:4] = relative[:, 0]
    rows[:, 9] = 1.
    rows[:, 10:14] = 43.
    rows[:, 44:56] = relative[:, 1:].reshape(count, 12)
    probes = c.interpolate(c.probes)
    return dict(rows=rows, terrain_grid=c.grid, terrain_world=world, terrain_ground=heights,
                terrain_neutral=np.full(4, .022), terrain_estimate=estimate,
                terrain_probes=np.stack((probes, probes)))


class TerrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = dict(terrain.development())

    def test_plans_and_guards(self):
        self.assertEqual(list(self.plans), ['terrainClimb', 'terrainDescent',
                                            'terrainCross', 'terrainUndulation'])
        for c in self.plans.values():
            self.assertTrue(c['boot'])
            self.assertEqual(c['path'], 'D2')
            self.assertEqual(c['physical']['foot_friction'], [.8]*4)
            self.assertEqual(sum(w['kind'] == 'terrain' for w in c['windows']), 1)
        ab = SimpleNamespace(build_plant='flat')
        self.assertIsNone(terrain.terrain_setup(ab, [dict(key='W')], True))
        self.assertEqual(ab.build_plant, 'flat')
        with self.assertRaisesRegex(ValueError, 'plane'):
            terrain.terrain_setup(ab, [dict(suite='E3')], True)
        with self.assertRaisesRegex(ValueError, 'immutable'):
            terrain.terrain_setup(ab, list(self.plans.values()), True)
        c = self.plans['terrainCross']
        with self.assertRaisesRegex(ValueError, 'immutable'):
            terrain.terrain_setup(ab, [c], False)
        run = terrain.terrain_setup(ab, [c], True)
        self.assertEqual(ab.build_plant, run.build_plant)
        fake = SimpleNamespace(morphs=SimpleNamespace(Terrain=SimpleNamespace))
        morph = run.course.morph(fake)
        np.testing.assert_array_equal(morph.height_field*morph.vertical_scale, run.course.grid)
        np.testing.assert_array_equal(morph.pos[:2], run.course.origin)
        self.assertEqual(morph.horizontal_scale, .025)

    def test_direction_and_interpolation(self):
        rng = np.random.default_rng(17)
        for shape in terrain.TERRAIN:
            for key in 'WSAD':
                with self.subTest(shape=shape, key=key):
                    case = dict(group=shape, key=key, draw=1, cmd=terrain.velocity(key), physical={})
                    _three(case, 2)
                    spec = case['physical']['terrain']
                    c = terrain.Course(spec)
                    exact = [terrain.terrain_height(spec, pt @ c.along, pt @ c.left) for pt in c.probes]
                    np.testing.assert_allclose(c.interpolate(c.probes), exact, atol=1e-7)
                    xy = rng.uniform(c.origin, c.maximum, (350, 2))
                    xy = np.vstack((xy, c.origin, c.maximum))
                    np.testing.assert_allclose(c.interpolate(xy), [c.body_height(v) for v in xy],
                                               atol=1.e-7, rtol=0.)
                    self.assertTrue(c.contains(xy).all())
                    self.assertFalse(c.contains(c.origin-.001))

    def test_safety_and_actor_observations_are_separate(self):
        case = self.plans['terrainClimb']
        t = terrain.Course(case['physical']['terrain'])
        run = terrain.TerrainRun(None, t)
        run.reset(standing())
        # A raised foot has no influence on the estimated support level.
        feet = np.zeros((1, 4, 3))
        feet[..., 2] = [.072, .072, .172, .172]
        s = Sample(np.array([[2., 0., .35]]), feet, np.array([[33., 45., 2., 0.]]))
        sensed = run.observation(s)
        checked = run.audit(0, s)
        self.assertAlmostEqual(sensed.pos[0, 2], .3)
        self.assertAlmostEqual(checked.pos[0, 2], .35-t.body_height([2., 0.]))
        self.assertNotAlmostEqual(sensed.pos[0, 2], checked.pos[0, 2])
        self.assertAlmostEqual(s.pos[0, 2], .35)
        np.testing.assert_allclose(checked.feet-checked.pos[:, None], s.feet-s.pos[:, None])
        s.loads.fill(0.)
        self.assertAlmostEqual(run.observation(s).pos[0, 2], .3)
        s.loads.fill(25.)
        s.feet[..., 2] = .022
        self.assertIs(run.observation(s), s)

    def test_scoring_replays_geometry_and_classifies_missed_exposure(self):
        for c in self.plans.values():
            with self.subTest(group=c['group']):
                z = fixture(c)
                info, issues = terrain.terrain_checks(z, c)
                self.assertEqual(issues, [])
                self.assertAlmostEqual(info['release_m'], 5.5)
                self.assertTrue(all(info['hits']))
        c = self.plans['terrainClimb']
        short = fixture(c, distance=2.)
        info, issues = terrain.terrain_checks(short, c)
        self.assertIsNone(info['final_flat_tick'])
        self.assertIn('terrain_tracking_window', {issue for k, issue in issues})
        self.assertIn((c['n'], 'terrain_flat_end'), issues)
        no_load = fixture(c)
        no_load['rows'][1:, 10] = 0.
        # Exercise the exposure failure without a spurious estimator mismatch.
        no_load['terrain_estimate'][1:] = np.median(no_load['terrain_ground'][1:, 2:], axis=1)
        no_load['terrain_estimate'][abs(no_load['terrain_estimate']) <= .01] = 0.
        _, issues = terrain.terrain_checks(no_load, c)
        self.assertIn((c['n'], 'terrain_missing_contact'), issues)

    def test_invalid_measurements(self):
        c = self.plans['terrainCross']
        for key, at in [('terrain_grid', (0, 0)), ('terrain_ground', (120, 1)),
                        ('terrain_probes', (1, 2)), ('rows', (200, 3)),
                        ('terrain_estimate', (200,)), ('terrain_world', (40, 1, 2))]:
            with self.subTest(field=key):
                z = fixture(c)
                z[key][at] += .003
                with self.assertRaises(ValueError):
                    terrain.terrain_checks(z, c)


if __name__ == '__main__':
    unittest.main()
