"""Unit tests for enrollment and controller ownership, with no release access."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import unittest

from workbench.research.experiments import go2_robust_inventory as inventory
from workbench.research.experiments import go2_robust_reserve_cases as cases
from workbench.tests.research.support.registered_arm import replay_registered_arm


class InventoryTests(unittest.TestCase):
    def test_alternating_reference_paths(self):
        f = dict(name='fixture', key='WQ', mu=.96, seed=1800, group='F', condition='F-WQ',
                 event_stop={'unsafe-leftover': True}, joint_response={'old': True}, path='D2')
        item = inventory._item('old-f', 'C_old', f, inventory.GROUP_ROLES['F'])
        order = [role for row, role in inventory.execution_order([item]*5)]
        self.assertCountEqual(order[::5], item['roles'])
        for role, path in [('MPPI', 'A'), ('CTS', 'B'), ('D0', 'D0')]:
            trial = inventory.trial_input(item, role)
            self.assertEqual(trial['path'], path)
            self.assertEqual(trial['boot'], role != 'MPPI')
            self.assertEqual(trial['mu'], f['mu'])
            self.assertNotIn('event_stop', trial)
            self.assertNotIn('joint_response', trial)
        with self.assertRaisesRegex(ValueError, 'different D2'):
            inventory.trial_input(item, 'candidate')
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            inventory.trial_input(item, 'off')
        self.assertEqual(f, item['condition'])

    def test_development_only_adapter(self):
        seed = sha256(b'inventory-unit-test-only').digest()
        with replay_registered_arm():
            inputs = cases.generate(seed)
        items = [inventory._item(c['id'], c['suite'], c, c['roles']) for c in inputs]
        count = Counter()
        for item, role in inventory.execution_order(items):
            trial = inventory.trial_input(item, role)
            expected = item['condition']
            self.assertEqual(trial['tail'], 220)
            self.assertEqual(trial['key'], expected['key'])
            for key in ('events', 'physical', 'cmd', 'windows', 'mu', 'switch', 'seed'):
                self.assertEqual(trial[key], expected[key])
            count[item['split']] += 1
            if item['group'] == 'R':
                self.assertEqual(trial['suite'], 'R')
                self.assertEqual(trial['split'], 'full')
                self.assertEqual(trial.get('repair_home', False), role != 'RHome')
            if expected.get('dynamic'):
                self.assertTrue(trial['release_arm_servo'])
                self.assertTrue(trial['arm_diagnostics'])
        self.assertEqual(count, {'E1': 338, 'E2': 672, 'E3': 48, 'E4': 24})
        self.assertEqual([x['condition'] for x in items], inputs)
        items[0]['condition']['order'].pop()
        with self.assertRaisesRegex(ValueError, 'order'):
            list(inventory.execution_order(items))

    def test_matching_without_access_to_physical_draws(self):
        public = cases.roster()
        self.assertTrue(all('seed' not in c for c in public))
        first = next(c for c in public if c['group'] == 'T' and c['reverse'])
        current = dict(group='T', key=first['key'], cmd=cases.velocity(first['key']))
        self.assertTrue(inventory._match(first, current))
        self.assertFalse(inventory._match(first, dict(current, cmd=[.8, 0., 0.])))
        second = next(c for c in public if c['suite'] == 'E4' and c['group'] == '3')
        self.assertTrue(inventory._match(second, dict(group='V', key='WAQ', cmd=[.4, .175, .4])))
        self.assertTrue(inventory._match(second, dict(group='V', key='SDE', cmd=[-.4, -.175, -.4])))
        self.assertFalse(inventory._match(second, dict(group='V', key='WDQ', cmd=[.4, -.175, .4])))

    def test_prior_archive_if_available(self):
        prior = Path(__file__).resolve().parents[3]/'evidence/generated/go2-repair-1215g1'
        if not (prior/'sealed/plan.json').is_file():
            self.skipTest('local historical archive not present')
        inv = inventory.public_inventory(prior)
        self.assertEqual(len(inv['cases']), 1261)
        exposed = [r for r in inv['cases'] if r['split'] != 'D']
        extra = [r for r in inv['cases'] if r['split'] == 'D']
        self.assertEqual(Counter(r['group'] for r in extra), inventory.registry.D)
        self.assertEqual(sum(len(r['roles']) for r in inv['cases']), 2183)
        self.assertEqual(len(inv['followup']['files']), 444)
        sources = inv['followup']['sources']
        self.assertEqual(sum(not x['raw'] for links in sources.values() for x in links), 4)
        self.assertEqual({name for name in sources if not name.startswith('D-')},
                         {'novel-R-RFixed-S-000', 'full-R-RFixed-S-004'})
        from workbench.research.analysis.go2_robust_acceptance_trials import check_condition
        for r, role in inventory.execution_order(extra):
            case = inventory.trial_input(r, role)
            if r['group'] in inventory.MANUAL:
                self.assertEqual(case['path'], 'span')
                self.assertEqual(case['novel'], r['group'] == 'manual_new')
            else:
                check_condition(r['condition'], case)
                self.assertTrue(case['boot'])
                self.assertEqual(case['tail'], 220)
                self.assertEqual(case['path'], 'RFixed' if case.get('suite') == 'R' else 'D2')
                self.assertFalse({'timed_settle', 'floor_return', 'r_airtime',
                                  'observation_lead', 'arm_settle'} & case.keys())
        self.assertEqual(len(inv['related_regressions']), 174)
        self.assertEqual(sum(inv['prior_passes'].values()), 843)
        malformed = deepcopy(exposed)
        malformed[-1]['condition']['n'] = 1
        with self.assertRaisesRegex(ValueError, 'changed prior case'):
            inventory.check_regressions(malformed, inventory.registry.prior_cases(prior))


if __name__ == '__main__':
    unittest.main()
