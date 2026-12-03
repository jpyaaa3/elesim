import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

research = Path(__file__).resolve().parents[3] / 'research'
with patch.object(sys, 'path', [str(research/'experiments'), str(research/'analysis'), *sys.path]):
    from go2_knee_yaw_center import CENTER_FIELDS
    from go2_path28_refine import ANGLES, CYCLES, scores


def test_speed_and_corridor_must_hold_on_every_start():
    rows = np.zeros((4, 4, len(CENTER_FIELDS)))
    rows[..., 0] = CYCLES
    rows[..., 1] = [-.675, -.674, -.673, -.676]
    rows[..., 12:16] = .16
    rows[..., 20] = 1.
    rows[0, :, ANGLES] = 3.
    rows[1, 2, 1] += .0001
    side = np.zeros((CYCLES+1, 4, 4))
    side[15, 2, 0] = .1001
    order, keep, passed, _ = scores(rows, side)
    assert keep.tolist() == [True, False, False, True]
    assert passed.tolist() == [False, False, False, True]
    assert order[0] == 3
