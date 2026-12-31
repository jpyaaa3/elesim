import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_gen2_reversal_response import measure


def sample():
    case = dict(cmd=[0, -.35, 0], switch=[[8, [0, .35, 0]]], n=28, key="A")
    rows = np.zeros((53, 59))
    rows[:, 0] = np.arange(len(rows))
    rows[:, 56:] = commanded(case, 52)
    rows[:, 10:14] = 40
    return case, rows


def test_physical_response_and_straddling_support_loss():
    case, r = sample()
    r[:, 2] = np.r_[0, np.cumsum(np.r_[np.zeros(8), .01, np.zeros(5),
                                        np.full(14, .0035), np.zeros(24)])]
    r[18:33, [10, 12]] = 5
    r[23, 12] = 6
    r[27, 4], r[30, 4] = -15.1, -16.
    response = measure(case, r)
    assert response.sustained_ms == 60
    assert response.last_100ms_ratio == pytest.approx(1)
    assert response.first_excess_from_release_ms == -10
    assert response.peak_from_release_ms == 20
    assert response.left_unloaded_ms == 90 and response.right_unloaded_ms == 0


def test_signed_yaw_and_late_response():
    case, r = sample()
    case.update(cmd=[.8, 0, .8], switch=[[8, [.8, 0, -.8]]])
    r[:, 56:] = commanded(case, 52)
    r[:, 6] = np.rad2deg(-.008 * np.maximum(0, r[:, 0] - 24))
    result = measure(case, r)
    assert result.sustained_ms is None
    assert result.pulse_ratio == pytest.approx(.2)
    with pytest.raises(ValueError):
        measure(case, r[:-1])
    r[8, 58] *= -1
    with pytest.raises(ValueError):
        measure(case, r)
