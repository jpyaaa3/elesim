import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

research = Path(__file__).resolve().parents[3] / 'research'
with patch.object(sys, 'path', [str(research/'experiments'), str(research/'analysis'), *sys.path]):
    from go2_path_ab import CYCLES, PERIOD, boundary_error, lane_ratios, path_cost
    from go2_knee_yaw_center import CENTER_FIELDS


def test_sway_can_cancel_but_excursion_cannot_be_erased_at_finish():
    history = np.zeros((CYCLES*PERIOD+1, 4, 2))
    trial = SimpleNamespace(history=history, h=np.full(4, np.pi/2))
    rows = np.zeros((1, 4, len(CENTER_FIELDS)))
    rows[..., 0] = CYCLES
    history[PERIOD//2::PERIOD, :, 0] = .12
    assert path_cost(trial, rows)[0] == 0.
    history[PERIOD, 0, 0] = -.11
    side = boundary_error(trial)
    assert side[-1, 0, 0] == 0.
    np.testing.assert_allclose(lane_ratios(rows, side), [[1.1, 0., 0., 0.]])
    assert path_cost(trial, rows)[0] > 0.
