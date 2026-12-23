"""Contracts for the Home fixed-loop experiment; no Genesis scene is constructed."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

research = Path(__file__).resolve().parents[3] / 'research'
with patch.object(sys, 'path', [str(research/'experiments'), str(research/'analysis'), *sys.path]):
    from go2_cts_half_stride_ppo import HORIZON, PERIOD, feasible, features, limits, mirror, score, tables
    from go2_half_stride_knee_height import KNEE_FIELDS
    from go2_knee_tracking_fit import TRACKING_FIELDS, passes_tracking, phase_table_seeds, rank as tracking_rank


# Use the same physical bundle as the clearance tests, including in a dev checkout.
@patch('go2_flat_ab.MODEL', research.parents[1] / 'payload/data/models/assemblies/zed-mini')
class HalfStrideTest(unittest.TestCase):
    def test_start_phase_shifts_the_waveform_and_preserves_half_stride_symmetry(self):
        coeff = np.random.default_rng(4).normal(0., .02, (5, 6))
        coeff[0] = [.1, .75, -1.4, .12, .92, -1.5]
        shifted, phase = phase_table_seeds(coeff, 32)
        np.testing.assert_array_equal(shifted[0], coeff)
        self.assertEqual(len(np.unique(phase)), 32)
        targets = tables(shifted)
        left = targets[:, :, [0, 1, 2, 6, 7, 8]]
        expected = features(np.arange(PERIOD) / PERIOD + phase[:, None]) @ coeff
        np.testing.assert_allclose(left, expected, atol=1e-12)
        np.testing.assert_array_equal(np.roll(targets, PERIOD // 2, axis=1), mirror(targets))

    def test_knee_rank_uses_all_four_starts_and_both_front_legs(self):
        names = TRACKING_FIELDS
        rows = np.zeros((4, len(names)))
        rows[:, names.index('cycles')] = 30
        rows[:, names.index('speed')] = -.67
        for height in KNEE_FIELDS[:4]:
            rows[:, names.index(height)] = .16
        rows[:, names.index('both_fronts_lift_cycle_fraction')] = 1
        low_knee = rows.copy()
        low_knee[3, names.index('fr_min_sole_m')] = .149
        stationary = rows.copy()
        stationary[:, names.index('speed')] = 0
        stationary[:, names.index('both_fronts_lift_cycle_fraction')] = 0
        self.assertLess(tracking_rank(rows, 30), tracking_rank(low_knee, 30))
        self.assertLess(tracking_rank(rows, 30), tracking_rank(stationary, 30))
        self.assertTrue(passes_tracking(rows, 30).all())
        for name, value in [('max_abs_net_deg', .251), ('max_abs_boundary_drift_deg', 1.001)]:
            with self.subTest(name=name):
                drifting = rows.copy()
                drifting[3, names.index(name)] = value
                self.assertEqual(passes_tracking(drifting, 30).tolist(), [True, True, True, False])
                self.assertLess(tracking_rank(rows, 30), tracking_rank(drifting, 30))

    def test_table_mirrors_at_all_ticks_and_obeys_limits(self):
        coeff = np.random.default_rng(71).normal(size=(32,5,6))
        q = tables(feasible(coeff))
        np.testing.assert_array_equal(np.roll(q,12,axis=1),mirror(q))
        np.testing.assert_array_equal(q,mirror(mirror(q)))
        lo,hi = limits()
        self.assertTrue(np.all((q>=lo)&(q<=hi)))

    def test_reward_order_and_fall_on_last_tick(self):
        n = 4
        state = np.zeros((HORIZON+1,n,13))
        state[:,:,2] = .32
        state[:,:,3] = 1
        state[:,1:,0] = -.016*np.arange(HORIZON+1)[:,None]
        state[:,1:,7] = -.8
        state[-1,3,2] = .14
        feet = np.zeros((2*HORIZON,n,4,2))
        feet[:,2,:,0] = -.008*np.arange(2*HORIZON)[:,None]
        result = score(state,np.zeros((9,n,24)),feet,np.full(feet.shape[:-1],10.),np.zeros(n))
        stand, walk, drag, fall = result['reward']
        self.assertEqual(stand,0.)
        self.assertGreater(walk,drag)
        self.assertGreater(drag,stand)
        self.assertGreater(walk,fall)
        self.assertEqual(result['cycles'].tolist(),[8,8,8,7])


if __name__=='__main__':
    unittest.main()
