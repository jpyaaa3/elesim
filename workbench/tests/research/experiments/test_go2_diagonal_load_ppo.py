"""Check the objective passed from measured rollouts to the PPO update."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

experiments = Path(__file__).resolve().parents[3]/'research/experiments'
with patch.object(sys, 'path', [str(experiments), *sys.path]):
    from go2_diagonal_load_ppo import evaluate


class ForwardRewardTest(unittest.TestCase):
    def test_training_and_selection_use_the_same_matched_cost(self):
        for cycles in (10, 30):
            with self.subTest(cycles=cycles), tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                rows = []
                for candidate in range(3):
                    for lane in range(4):
                        # Only the third table slows down relative to its own direct start.
                        speed = .70 + .02*lane - (.05 if candidate == 2 else 0.)
                        metrics = dict(speed=speed, cycles=cycles, knee=.16, hits=0, swing=.9,
                                       drift=0., path=0., step=0., center=0., early=0., first=0.)
                        rows.append({'path28_'+key: value for key, value in metrics.items()})
                with (out/'scores.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                with patch('go2_diagonal_load_ppo.subprocess.run'):
                    score = evaluate(out, [{}, {}, {}], Path('teacher.npz'), cycles)
                # 60*.05 per lane, weighted as worst + 0.35*mean over the four starts.
                np.testing.assert_allclose(score, [0., 0., -4.05], atol=1e-12)
                with np.load(out/'path28.npz') as audit:
                    np.testing.assert_array_equal(score, -audit['cost'])
                    np.testing.assert_array_equal(audit['passed'].all(1), [True, True, False])
