"""Same-tick handover ordering, fault rollback and provenance controls."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from workbench.research.experiments.go2_robust_handover import (
    SameTick, Timers, development, first_returns, unpack,
)


class Trial:
    """Fixture leaves validation and torque receipt separate from passive gains."""
    def __init__(self, enabled=True):
        self.audit = SimpleNamespace(tick=17)
        self._entry_effort = np.ones(12)
        self._step_i = 0
        self._walking_recovery = self._settling = False
        self._torque_mode_active = True
        self._swing_damping_mask = np.ones(4, dtype=bool)
        self.before = self._swing_damping_mask.copy()
        self.free = np.array([0, 1, 1, 0], dtype=bool)
        self.events = []
        self.force = np.arange(12)
        self.tau = self.force*-1
        self.x = SameTick(self, Timers(self.audit), enabled)

    def _set_swing_damping(self, mask):
        if not np.array_equal(mask, self._swing_damping_mask):
            self.events.append('restore' if np.array_equal(mask, self.before) else 'damp')
            self._swing_damping_mask = mask.copy()

    def solve(self, packet):
        self.events.append('submit')
        def receive():
            self.events.append('receive')
            if packet == 'fault':
                raise ArithmeticError('failed MPC')
            return self.force
        return receive

    def cycle(self, packet, taken=True):
        self.x.take(lambda: taken)()
        finish = self.x.dispatch(self.solve)(packet)
        effort, mask = self.x.airborne(lambda: (self.tau, self.free))()
        force = finish()
        self._set_swing_damping(mask)
        return force, effort


class HandoverTests(unittest.TestCase):
    def test_reorders_only_one_passive_write(self):
        a, b = Trial(False), Trial()
        prior = a.cycle('packet')
        next_ = b.cycle('packet')
        self.assertEqual(a.events, ['submit', 'receive', 'damp'])
        self.assertEqual(b.events, ['submit', 'damp', 'receive'])
        np.testing.assert_array_equal(prior, next_)
        self.assertIs(next_[0], b.force)
        self.assertIs(next_[1], b.tau)
        self.assertEqual(b.x.early, [17])
        self.assertEqual(b.x.accepted, [17])
        self.assertGreaterEqual(b.x.timers.spans[17]['pending_host'],
                                b.x.timers.spans[17]['early_damping'])

    def test_failure_restores_prior_mask(self):
        b = Trial()
        with self.assertRaisesRegex(ArithmeticError, 'failed MPC'):
            b.cycle('fault')
        self.assertEqual(b.events, ['submit', 'damp', 'receive', 'restore'])
        np.testing.assert_array_equal(b._swing_damping_mask, b.before)
        self.assertIsNone(b.x.pending)
        self.assertEqual(b.x.accepted, [])
        self.assertEqual(b.x.rollback, [17])

    def test_no_early_gain_on_veto_recovery_or_other_ticks(self):
        for field, value in (('_walking_recovery', True), ('_settling', True),
                             ('_step_i', 1), ('_entry_effort', None),
                             ('_torque_mode_active', False), ('veto', True)):
            b = Trial()
            setattr(b, field, value)
            b.cycle('packet', taken=field != 'veto')
            self.assertFalse(b.x.early)
            self.assertEqual(b.events, ['submit', 'receive', 'damp'])

    def test_never_accept_out_of_tick_or_repeat_receipt(self):
        b = Trial()
        b.x.take(lambda: True)()
        receive = b.x.dispatch(b.solve)('packet')
        b.x.airborne(lambda: (b.tau, b.free))()
        with self.assertRaisesRegex(RuntimeError, 'outstanding'):
            b.x.dispatch(b.solve)('new')
        b.audit.tick += 1
        with self.assertRaisesRegex(RuntimeError, 'crossed'):
            receive()
        self.assertEqual(b.events, ['submit', 'damp', 'restore'])
        with self.assertRaisesRegex(RuntimeError, 'no longer'):
            receive()

    def test_return_filter_excludes_boot_and_brake(self):
        source = np.array([[1], [1], [2], [1], [2], [1], [3], [2], [1]])
        np.testing.assert_array_equal(first_returns(source, 8), [3, 5])

    def test_registry_guard(self):
        case = dict(name='G-t--hybrid', path='overlap')
        tag = dict(case_id='G-t', role='hybrid', freeze='1'*64, plan_hash='2'*64,
                   policy_sha256='3'*64)
        self.assertEqual(unpack([dict(case, evidence=tag)]), [(case, tag)])
        for bad in (dict(tag, role='mixed'), dict(tag, case_id='different'),
                    dict(tag, policy_sha256=''), dict(tag, extra='')):
            with self.assertRaises(ValueError):
                unpack([dict(case, evidence=bad)])
        for bad in (case, dict(case, name='../trial'), dict(case, path='unforced')):
            with self.assertRaises(ValueError):
                unpack([bad])
        study = dict(name='study-case', path='overlap')
        with self.assertRaises(ValueError):
            unpack([study, deepcopy(study)])

    def test_public_pairs_when_available(self):
        root = Path('workbench/evidence/generated/go2-repair-1215g1')
        if not (root/'sealed/solo_manual.json').exists():
            self.skipTest('The prior study is not staged on this host')
        cases = development(root)
        self.assertEqual([x['path'] for x in cases], ['bearing', 'overlap', 'overlap', 'bearing'])
        self.assertEqual(len(unpack(cases)), 4)
        for a, b in zip(cases[::2], cases[1::2]):
            for k in ('path', 'name'):
                a.pop(k)
                b.pop(k)
            self.assertEqual(a, b)
            self.assertEqual(a['edges'], [210, 260, 310, 360])


if __name__ == '__main__':
    unittest.main()
