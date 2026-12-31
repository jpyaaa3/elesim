import numpy as np
import pytest

from workbench.research.analysis.go2_robust_receive_response import response


def test_response_window_starts_after_first_write():
    rows = np.zeros((25,59))
    rows[:,10:14] = 88.
    rows[3:9,13] = [1,2,5,8,10,11]
    rows[2,4] = 28.
    rows[8,5] = -7.
    rows[22,4] = 11.
    rows[23,4] = 35.
    out = response(rows,2,3)
    assert out == dict(impulse_ns=.37, unloaded_ticks=3, peak_tilt_deg=11., tilt_at_60ms_deg=7.)
    with pytest.raises(ValueError, match='short response'):
        response(rows[:22],2,3)
