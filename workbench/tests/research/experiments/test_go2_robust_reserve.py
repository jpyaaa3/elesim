"""CPU-only registration tests. No actual held-out seed or simulator is used."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from workbench.research.analysis import go2_robust_acceptance_registry as registry
from workbench.research.experiments import go2_robust_reserve as reserve
from workbench.research.experiments import go2_robust_reserve_cases as cases
from workbench.research.experiments import go2_compound_domains
from workbench.tests.research.support.registered_arm import registered_arm, replay_registered_arm


class LiveArmTest(unittest.TestCase):
    def test_live_path_and_registration_are_checked_independently(self):
        registered = registered_arm()
        self.assertEqual(cases.digest(registered), cases.ARM_CERTIFICATE)
        current = go2_compound_domains.certify_arm()
        self.assertTrue(current['accepted'])
        self.assertEqual(set(current), set(registered))
        for field in current.keys() - {'checker_hash', 'metadata_hash'}:
            self.assertEqual(current[field], registered[field], field)
        if cases.digest(current) == cases.ARM_CERTIFICATE:
            self.assertEqual(cases.arm_certificate(), registered)
        else:
            with self.assertRaisesRegex(ValueError, 'arm path or model changed'):
                cases.arm_certificate()


def development(i):
    return sha256(f'unit-test-only-{i}'.encode()).digest()


def dev_rows(i=0):
    return cases.generate(development(i))


def matching(rows, **criteria):
    return [row for row in rows if all(row[k] == v for k, v in criteria.items())]


class SamplingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        replay = replay_registered_arm()
        replay.start()
        cls.addClassCleanup(replay.stop)
        cls.rows = dev_rows()

    def test_roster_and_pairings(self):
        public = cases.roster()
        self.assertEqual(len(public), 414)
        self.assertEqual(sum(len(c['roles']) for c in public), 1082)
        self.assertTrue(all(not {'mu', 'delay', 'n', 'events', 'phase', 'seed', 'order'} & c.keys()
                            for c in public))
        self.assertEqual(self.rows, dev_rows())
        self.assertEqual(Counter(c['group'] for c in matching(public, suite='E1')), registry.NEW)
        for c in self.rows:
            self.assertCountEqual(c['roles'], c['order'])
            self.assertEqual(c['windows'][0], dict(kind='whole', start=0, end=c['n']+221))
            self.assertEqual(c['windows'][-1], dict(kind='stand', start=c['n']+121, end=c['n']+221))
        r = matching(self.rows, group='R')
        a, d = [matching(r, key=k)[0] for k in ('PA', 'PD')]
        for field in ('seed', 'noise_seed', 'physical', 'heading', 'wait', 'environment_hash'):
            self.assertEqual(a[field], d[field])
        self.assertEqual(a['displacement'][1], -d['displacement'][1])
        for k, pair in cases.LIMITS_CM.items():
            self.assertEqual(matching(r, key=k)[0]['limits_cm'], pair)

    def test_balanced_exposure(self):
        rows = matching(self.rows, suite='E2')
        registry.check_e2([dict(c, condition=c) for c in rows])
        for block in range(3):
            chosen = [c for c in matching(rows, block=block) if 'off_walk' in c['roles']]
            self.assertCountEqual([c['key'] for c in chosen], cases.DIRECTIONS)
            self.assertCountEqual([c['family'] for c in chosen], range(1, 9))
            for c in chosen:
                self.assertTrue(set(cases.PHASES) <= set(c['roles']))
        pushes = [e for c in rows for e in c['events'] if e['type'] == 'push']
        self.assertEqual(len(pushes), 120)
        self.assertEqual({p['trigger'] for p in pushes}, {'travel', 'brake', 'transfer'})
        self.assertEqual({p['axis'] for p in pushes}, {'+x', '-x', '+y', '-y'})
        self.assertTrue({.5, .7, .9} <= {p['impulse_ns'] for p in pushes})
        for c in matching(rows, family=6):
            self.assertEqual(len(set(c['physical']['foot_friction'])), 4)
            self.assertEqual(c['events'][0]['trigger'], 'measured_foot_projection')
        for c in matching(rows, family=7):
            s = c['physical']['delay_ticks']
            self.assertNotEqual(s['imu'], s['joints'])
            self.assertEqual(s['joints'], s['loads'])
            gains = c['physical']['leg_gain']
            self.assertEqual(gains[:2], gains[2:])
            self.assertNotEqual(gains[0], gains[1])

    def test_domain_and_arm_binding(self):
        for c in self.rows:
            if c['suite'] == 'E1' and 'domain' in c:
                self.assertEqual(c['physical']['delay_ticks']['joints'], [[0, c['delay']]])
                self.assertEqual(c['push'], .5 if c['domain'] in ('P6', 'X2') else 0.)
            if c['dynamic'] or c['pose'] == 'capture':
                self.assertEqual(cases.digest(c['arm_certificate']), cases.ARM_CERTIFICATE)
        with patch('workbench.research.experiments.go2_compound_domains.certify_arm',
                   return_value=dict(accepted=True, checker_hash='changed')):
            with self.assertRaisesRegex(ValueError, 'arm path'):
                dev_rows()

    def test_surfaces_and_long_runs(self):
        for c in matching(self.rows, suite='E3'):
            t = c['physical']['terrain']
            h = lambda x, y=0.: cases.terrain_height(t, x, y)
            self.assertEqual(h(.4, .3), 0.)
            self.assertEqual(h(5., .3), h(4., -.3))
            for x in (.5, .9, 3.5, 3.9):
                self.assertLess(abs(h(x+1e-5, .1)-2*h(x, .1)+h(x-1e-5, .1)), 1e-9)
            if c['group'] == 'undulation':
                self.assertAlmostEqual(h(1.3), t['amplitude_mm']/1000)
            elif c['group'] == 'cross':
                self.assertAlmostEqual(h(1., 1.), math.tan(math.radians(t['slope_deg'])))
            else:
                self.assertAlmostEqual(h(2.)-h(1.), math.tan(math.radians(t['slope_deg'])))
            v = max(map(abs, c['cmd']))
            self.assertGreater(c['n']*.01*v, t['exit_m'])
        long = matching(self.rows, suite='E4')
        self.assertCountEqual([c['n']-c['nominal_release'] for c in long], range(0, 48, 2))
        for c in matching(long, group='1'):
            checks = matching(c['windows'], kind='track')
            self.assertEqual((checks[0]['start'], checks[-1]['end']), (150, c['n']))
            self.assertEqual(c['events'][0]['trigger'], 'middle')
        self.assertEqual(len({tuple(c['cmd']) for c in matching(long, group='3')}), 8)

    def test_fail_closed(self):
        for bad in (self.rows[:-1], self.rows[:-1]+self.rows[:1]):
            with self.assertRaises(ValueError):
                cases.validate(bad)
        # Changing labels, observation noise or a near-representational float
        # does not count as drawing a physically new condition.
        old = dict(self.rows[0], mu=self.rows[0]['mu']+1e-12, id='old', seed=4)
        with self.assertRaisesRegex(ValueError, 'prior'):
            cases.validate(self.rows, prior=[dict(condition=old)])
        for kind in ('lag', 'force', 'gain', 'role', 'clock', 'terrain', 'cmd', 'window', 'mirror'):
            with self.subTest(kind):
                rows = deepcopy(self.rows)
                c = matching(rows, suite='E2', family=1)[0]
                if kind == 'lag':
                    c['physical']['delay_ticks']['imu'] = [[0, -1]]
                elif kind == 'force':
                    c['events'][0]['impulse_ns'] = .91
                elif kind == 'gain':
                    c['physical']['leg_gain'][1] = 1.05
                elif kind == 'role':
                    c['roles'].remove('off')
                elif kind == 'clock':
                    c = matching(rows, suite='E4')[0]
                    c['n'] += 1
                elif kind == 'terrain':
                    c = matching(rows, group='climb')[0]
                    c['physical']['terrain']['slope_deg'] *= -1
                elif kind == 'cmd':
                    c['cmd'][0] = .2
                elif kind == 'mirror':
                    c = matching(rows, key='PD')[0]
                    c['noise_seed'] += 1
                if kind == 'window':
                    c['windows'][1]['start'] += 1
                else:
                    c['windows'] = cases._scoring(c)
                c.update(cases._hashes(c))
                with self.assertRaises(ValueError):
                    cases.validate(rows)


class FrozenPackTest(unittest.TestCase):
    def setUp(self):
        replay = replay_registered_arm()
        replay.start()
        self.addCleanup(replay.stop)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.directory = self.root/'reserve'
        self.freeze_path = self.root/'acceptance/freeze.json'
        self.freeze_path.parent.mkdir()
        history = dict(signatures=[], files={}, prior=reserve.PREVIOUS)
        # Never touch the entropy source during development.
        with patch.object(reserve.secrets, 'token_bytes', side_effect=[development(0), development(1)]):
            reserve._commit(self.directory, history, 2)
        self.freeze = self.make_freeze()

    def make_freeze(self, candidate=b'dev-policy', selected=None):
        registered = dict(reserve='reserve', cases=[dict(split='select',
                          condition=selected or dict(key='W', cmd=[.8, 0., 0.], n=111))])
        files = {'acceptance/registered.json': cases.encode(registered),
                 'acceptance/scorers.json': cases.encode(registry.scoring_sources()),
                 'stand.bin': b'development-stand', 'actor.bin': candidate}
        for name, data in files.items():
            (self.root/name).write_bytes(data)
        hashes = {n: reserve._sha(self.root/n) for n in
                  [*files, 'reserve/public.json', 'reserve/history.json']}
        actor = dict(checkpoint='actor.bin', files=['actor.bin'],
                     id=registry.policy_id(hashes, ['actor.bin']))
        roles = {k: actor for k in reserve.REQUIRED_ROLES | {'dr-1216201'}}
        obj = dict(files=hashes, policies=roles, selected='dr-1216201', stand='stand.bin')
        self.freeze_path.write_bytes(cases.encode(obj))
        return reserve._sha(self.freeze_path)

    def test_open_only_once_per_policy(self):
        with self.assertRaisesRegex(ValueError, 'did not open'):
            reserve.verify_opened(self.directory, dev_rows(), freeze_sha256=self.freeze)
        first = reserve.open_next(self.root, freeze_sha256=self.freeze)
        rows = reserve._read(first)['conditions']
        self.assertTrue(reserve.verify_opened(self.directory, rows[::-1], freeze_sha256=self.freeze))
        with self.assertRaisesRegex(ValueError, 'same policy'):
            reserve.open_next(self.root, freeze_sha256=self.freeze)
        with self.assertRaisesRegex(ValueError, 'differs'):
            reserve.verify_opened(self.directory, dev_rows(2), freeze_sha256=self.freeze)
        second_freeze = self.make_freeze(b'second-dev-policy')
        second = reserve.open_next(self.root, freeze_sha256=second_freeze)
        new = reserve._read(second)['conditions']
        self.assertTrue(reserve.verify_opened(self.directory, new, freeze_sha256=second_freeze, prior=rows))
        first.write_bytes(first.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'modified release'):
            reserve.verify_opened(self.directory, new, freeze_sha256=second_freeze)

    def test_refuse_nonregistered_or_mutated_pack_before_access(self):
        with patch.object(reserve, '_unopened', side_effect=AssertionError('early access')):
            with self.assertRaises(ValueError):
                reserve.open_next(self.root, freeze_sha256='0'*64)
            (self.root/'actor.bin').write_bytes(b'mutated')
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                reserve.open_next(self.root, freeze_sha256=self.freeze)
            self.make_freeze()
            obj = json.loads(self.freeze_path.read_bytes())
            del obj['policies']['off_land']
            self.freeze_path.write_bytes(cases.encode(obj))
            with self.assertRaisesRegex(ValueError, 'missing comparator'):
                reserve.open_next(self.root, freeze_sha256=reserve._sha(self.freeze_path))
            self.make_freeze()
            (self.directory/'public.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                reserve.open_next(self.root, freeze_sha256=self.freeze)
        self.assertFalse(list(self.directory.glob('release-*')))

    def test_leakage_and_unprotected_private_inputs(self):
        token = self.directory/'private/0.seed'
        token.chmod(0o644)
        with self.assertRaisesRegex(ValueError, 'unprotected'):
            reserve.open_next(self.root, freeze_sha256=self.freeze)
        token.chmod(0o600)
        freeze = self.make_freeze(selected=dev_rows()[0])
        with self.assertRaisesRegex(ValueError, 'prior'):
            reserve.open_next(self.root, freeze_sha256=freeze)
        token.write_bytes(development(8))
        with self.assertRaisesRegex(ValueError, 'changed reserve'):
            reserve.open_next(self.root, freeze_sha256=freeze)
        self.assertFalse(list(self.directory.glob('release-*')))


if __name__ == '__main__':
    unittest.main()
