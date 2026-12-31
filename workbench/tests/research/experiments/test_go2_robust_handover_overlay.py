"""Offline submission barriers, role admission and checkout-only source guards."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
import unittest

import numpy as np

from workbench.research.experiments.go2_robust_handover import SameTick, Timers
from workbench.research.experiments.go2_robust_handover_overlay import (
    MeasuredDispatch, check_files, schedule, study,
)


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.audit = SimpleNamespace(tick=17)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.pool.shutdown)
        self.origin = get_ident()
        self.queue = MeasuredDispatch(self.pool, lambda: self.audit.tick)
        self.queue.transfer = SimpleNamespace(taken=[17])

    def test_only_submit_runs_on_worker(self):
        submitted, release, joined = Event(), Event(), Event()
        value = object()
        def measured(sample):
            self.assertIs(sample, value)
            self.assertNotEqual(self.origin, get_ident())
            submitted.set()
            if not release.wait(2.):
                raise AssertionError('owner did not handle its independent work')

            def receive():
                self.assertEqual(self.origin, get_ident())
                self.assertFalse(joined.is_set())
                joined.set()
                return sample
            return receive

        finish = self.queue.dispatch(measured)(value)
        self.assertTrue(submitted.wait(2.))
        with self.assertRaisesRegex(RuntimeError, 'Overlapping'):
            self.queue.dispatch(measured)(value)
        release.set()
        self.assertIs(finish(), value)
        self.assertTrue(joined.is_set())
        self.assertEqual(self.queue.sent, [17])
        self.assertEqual(self.queue.received, [17])
        self.assertGreater(self.queue.spans[17]['host_overlap'], 0.)
        with self.assertRaisesRegex(RuntimeError, 'Duplicate'):
            finish()

    def test_preserves_ticket_on_delayed_dispatch(self):
        # The audit exposes the ticket *after* the actual submit call.
        old = np.ones(4, dtype=bool)
        new = np.array([0, 1, 1, 0], dtype=bool)
        owner_done = Event()
        plant = SimpleNamespace(_torque_mode_active=True, _step_i=0, _entry_effort=np.ones(12),
                                 _settling=False, _walking_recovery=False, _swing_damping_mask=old)
        def set_mask(mask):
            self.assertEqual(self.origin, get_ident())
            plant._swing_damping_mask = mask.copy()
            owner_done.set()
        plant._set_swing_damping = set_mask
        transfer = SameTick(plant, Timers(self.audit), True)
        self.queue.transfer = transfer
        transfer.take(lambda: True)()

        def submit():
            if not owner_done.wait(2.):
                raise AssertionError('passive damping was not prepared')
            self.audit.ticket = 15
            return lambda: self.audit.ticket
        ticket = transfer.dispatch(self.queue.dispatch(submit))()
        transfer.airborne(lambda: (np.zeros(12), new))()
        self.assertEqual(ticket(), 15)
        self.assertEqual(transfer.accepted, self.queue.received)
        self.assertEqual(transfer.early, [17])

    def test_no_simultaneous_commit_or_leaked_ticket_on_fault(self):
        def fail():
            raise ArithmeticError('no finite trajectory')
        for method in (fail, lambda: fail):
            receive = self.queue.dispatch(method)()
            with self.assertRaisesRegex(ArithmeticError, 'no finite'):
                receive()
            self.assertIsNone(self.queue.pending)
            self.assertFalse(self.queue.received)

    def test_nontransition_and_serial_stay_on_control_thread(self):
        for i, mode in enumerate((None, self.pool)):
            self.queue.executor = mode
            self.audit.tick = 17+i
            result = self.queue.dispatch(lambda: (lambda x=get_ident(): x))()
            self.assertEqual(result(), self.origin)
        self.assertEqual(self.queue.sent, [17])
        self.assertEqual(self.queue.spans[17]['host_overlap'], 0.)

    def test_stale_worker_result_never_commits(self):
        queue = self.queue
        receipt = queue.dispatch(lambda: lambda: self.fail('stale force'))()
        self.audit.tick += 1
        with self.assertRaisesRegex(RuntimeError, 'crossed'):
            receipt()
        self.assertEqual(queue.received, [])

    def test_experiment_guards(self):
        root = Path('workbench/evidence/generated/go2-repair-1215g1')
        if not (root/'sealed/solo_manual.json').exists():
            self.skipTest('prior development archive unavailable')
        a,b,c = (study(root, p) for p in ('Solver', 'Reader', 'Fanout'))
        self.assertEqual([len(schedule(p)[1]) for p in (a,b,c)], [2,2,4])
        self.assertEqual([q['path'] for q in c], ['overlap','fanout','fanout','overlap'])
        self.assertEqual([q['edges'] for q in a], [q['edges'] for q in b])
        self.assertEqual(schedule(c)[1][1][0]['path'], 'fanout')
        with self.assertRaisesRegex(ValueError, 'isolated'):
            schedule(a+b)
        with self.assertRaisesRegex(ValueError, 'actual hybrid'):
            schedule([dict(c[0], path='mixed')])
        with self.assertRaisesRegex(ValueError, 'checkout source'):
            check_files(root, 'solver')


if __name__ == '__main__':
    unittest.main()
