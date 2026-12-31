import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from workbench.research.analysis.go2_robust_outcome_refit import classify
from workbench.research.analysis.go2_robust_outcome_trials import models


class OutcomeCredit(unittest.TestCase):
    def test_pass_change(self):
        ok, fail = dict(passed=True), dict(passed=False)
        self.assertEqual(classify(ok, fail, -1), 'outcome')
        self.assertEqual(classify(fail, ok, 1), 'outcome')
        self.assertEqual(classify(fail, ok, 0), 'conflict')
        self.assertEqual(classify(fail, fail, 1), 'both_failed')
        with self.assertRaises(ValueError):
            classify(fail, ok, float('nan'))

    def test_stable_interval(self):
        def settled(tick):
            return dict(passed=True, stand=dict(stable_tick=tick))
        for tick in (9, 10, 11):
            self.assertEqual(classify(settled(10), settled(tick), 1), 'tie')
        self.assertEqual(classify(settled(10), settled(8), 1), 'settling')
        self.assertEqual(classify(settled(10), settled(12), -1), 'settling')
        self.assertEqual(classify(settled(10), settled(13), .137), 'conflict')

    def test_modified_report(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'checks/outcome'
            folder.mkdir(parents=True)
            (folder/'updates.json').write_text('{}')
            with self.assertRaises(ValueError):
                models(Path(tmp))
