"""Synthetic contract tests. No physics rollout or training."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from workbench.research.experiments.go2_cts_actor import CTSActor
from workbench.research.experiments.go2_cts_forward_rhythm import (
    ForwardRhythmActor, DiagonalSupport, contact_context, walking_terms, step_predictions,
)


class ForwardRhythmTest(unittest.TestCase):
    def test_opposite_phase_uses_same_residual(self):
        torch.manual_seed(7)
        actor = ForwardRhythmActor(CTSActor())
        h = torch.randn(2, 5, 45)
        h[1] = actor.mirror_history(h[:1])[0]
        torch.testing.assert_close(actor.mirror_history(h[1:]), h[:1])
        task = torch.zeros(2, 13)
        task[:, 0] = 1
        task[:, 6:] = torch.from_numpy(contact_context(
            True, np.array([1,-1]), np.array([.15, -.15]),
            np.array([[8, 0, 0, 8], [0, 8, 8, 0]])))
        with torch.no_grad():
            base = actor.base(h, task[:, :6])
            torch.testing.assert_close(actor(h, task), base)
            actor.residual[-1].weight.normal_()
            residual = actor(h, task) - base
            torch.testing.assert_close(actor.mirror_joints(residual[:1]), residual[1:])
            task[:, 6] = 0
            torch.testing.assert_close(actor(h, task), base)

    def test_steps_require_alternating_measured_support_and_progress(self):
        motion = 100
        state = np.zeros((motion+1, 1, 13))
        state[:, 0, 3] = 1.
        loads = np.zeros((2*motion, 1, 4))
        for t in range(len(loads)):
            loads[t, 0, [0, 3] if t//25%2==0 else [1, 2]] = 10.
        data = dict(state=state, loads=loads, cases=[(0,.2,0.)], motion=motion, brake=0, feet=np.zeros((2*motion,1,4,2)))
        _, standing, _ = walking_terms(data)
        state[:, 0, 0] = np.arange(motion+1)*.004
        _, walking, events = walking_terms(data)
        self.assertEqual(len(events), 7)
        self.assertGreater(walking.sum(), standing.sum())
        loads.fill(10.)
        self.assertEqual(walking_terms(data)[2], [])

    def test_signed_progress_and_heading_in_all_four_directions(self):
        from workbench.research.experiments.go2_cts_forward_rhythm import WALK_CASES
        analysis = Path(__file__).resolve().parents[3] / 'research' / 'analysis'
        with patch.object(sys, 'path', [str(analysis), *sys.path]):
            from workbench.research.experiments.go2_cts_pilot_scores import analyze
        motion, brake = 100, 20
        ticks = np.arange(motion+brake+1)
        heading = .7
        for axis, speed, _ in WALK_CASES:
            with self.subTest(axis=axis, speed=speed):
                state = np.zeros((len(ticks), 1, 13))
                state[:, 0, 2] = .3
                state[:, 0, 3] = np.cos(heading/2)
                state[:, 0, 6] = np.sin(heading/2)
                unit = np.array([np.cos(heading + axis*np.pi/2), np.sin(heading + axis*np.pi/2)])
                state[:, 0, :2] = np.minimum(ticks, motion)[:,None]*.02*speed*unit
                state[1:motion+1, 0, 7+axis] = speed
                loads = np.zeros((2*(motion+brake),1,4))
                for i in range(len(loads)):
                    loads[i, 0, (0,3) if i//25%2==0 else (1,2)] = 10.
                data = dict(cases=[(axis,speed,0.)], state=state, loads=loads, motion=motion, brake=brake,
                            feet=np.zeros((len(loads),1,4,2)))
                _, bonus, steps = walking_terms(data)
                good, rows = analyze(data, .995, walking_alignment=True)
                self.assertTrue(rows[0]['aligned'])
                self.assertAlmostEqual(rows[0]['signed_steady_speed_m_s'], abs(speed))
                self.assertAlmostEqual(rows[0]['cross_track_m'], 0.)
                self.assertTrue(all(s['progress_m']>0 for s in steps))
                self.assertGreaterEqual(len(steps), 6)
                state[:, 0, :2] *= -1
                self.assertLess(walking_terms(data)[1].sum(), .01*bonus.sum())
                state[:, 0, :2] *= -1
                state[1:, 0, 7+1-axis] = .06
                self.assertFalse(analyze(data,.995,walking_alignment=True)[1][0]['aligned'])
                state[1:, 0, 7+1-axis] = 0.
                state[1:, 0, 3] = np.cos((heading+.2)/2)
                state[1:, 0, 6] = np.sin((heading+.2)/2)
                bad, rows = analyze(data, .995, walking_alignment=True)
                self.assertFalse(rows[0]['aligned'])
                discounts = .995**np.arange(motion)
                self.assertLess(discounts @ bad[:motion,0], discounts @ good[:motion,0])

    def test_support_latches_until_stable_opposite_diagonal(self):
        tracker = DiagonalSupport(1)
        def observe(bits):
            return tracker.observe(10*np.array([bits]))[0]
        a, b = [1,0,0,1], [0,1,1,0]
        self.assertEqual([observe(a) for _ in range(3)], [0,0,1])
        for contact in ([1]*4, [0]*4, b, b, a, b, b):
            self.assertEqual(observe(contact), 1)
        self.assertEqual(observe(b), -1)

    def test_cadence_is_free_and_slip_requires_continuous_contact(self):
        # Same total time in completed transfers at two different cadences.
        for samples in (10, 25):
            n = 100 + samples
            loads = np.zeros((n,1,4))
            for t in range(n):
                loads[t,0, [0,3] if t//samples%2==0 else [1,2]] = 10.
            m = n//2
            state = np.zeros((m+1,1,13))
            state[:,0,3] = 1.
            state[:,0,0] = np.arange(m+1)*.016
            data = dict(motion=m, state=state, cases=[(0,.8,0.)], loads=loads[:2*m],
                        feet=np.zeros((2*m,1,4,2)))
            slip, credit, _ = walking_terms(data)
            self.assertAlmostEqual(credit.sum()*2*m, 100.)
            self.assertEqual(slip.sum(), 0.)
            data['feet'][5:,0,0,0] = .02
            data['feet'][5:,0,1,0] = 1.  # airborne at sample 5
            self.assertAlmostEqual(walking_terms(data)[0].sum(), .01)

    def test_predictions_use_only_calibration_and_current_support(self):
        def step(side, dt):
            return dict(lane=0, from_support=side, duration_s=dt, progress_m=.1, cross_m=.01, yaw_rad=0.)
        fit = [step(1,.18),step(1,.22),step(-1,.4)]
        test = [step(1,.7)]
        results = step_predictions(fit, test, 0)
        self.assertAlmostEqual(results['FL_RR']['duration_s_prediction'], .2)
        self.assertAlmostEqual(results['FL_RR']['duration_s_p95_error'], .5)
        self.assertIsNone(results['FR_RL']['duration_s_p95_error'])

    def test_no_transfer_gaps_and_stop_support(self):
        from workbench.research.experiments.go2_cts_forward_rhythm import support_at_stop
        loads = np.zeros((20, 3, 4))
        loads[:, 0] = 8.  # Four feet down for entire command.
        loads[:5, 1:, [0, 3]] = 8.
        loads[5:, 1:, [1, 2]] = 8.  # First actual transfer confirmed at 80 ms.
        loads[-2:, 2] = 8.  # Last confirmed diagonal and current contact differ.
        still, moved, transition = support_at_stop(loads)
        self.assertEqual((still['longest_no_transfer_s'], still['transfer_count']), (.20, 0))
        self.assertEqual(still['stop_support'], 'unconfirmed')
        self.assertEqual((moved['longest_no_transfer_s'], moved['transfer_count']), (.12, 1))
        self.assertEqual(moved['stop_support'], 'FR_RL')
        self.assertEqual(transition['last_stable_support'], 'FR_RL')
        self.assertEqual(transition['stop_support'], 'unconfirmed')
