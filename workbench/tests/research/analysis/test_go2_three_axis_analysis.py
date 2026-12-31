"""The release frame must remain fixed when measuring trunk travel."""
import numpy as np
import pytest

from workbench.research.analysis.go2_three_axis_analysis import drift


def test_distinguishes_static_stance_from_overrunning_trunk():
    r = np.zeros((6, 59))
    r[1:, 6] = [90., 95., 96., 99., 101.]
    r[4, 1:3] = [.1, .05]
    r[1:5, 10:12] = [71., 80.]
    r[2, 10] = 20.
    r[4, 44:50] = [.003, .004, .028, 0., 0., .021]
    out = drift(r, 1, 4)
    assert out['trunk_mm'] == pytest.approx(50.)
    assert out['toe_mm'] == pytest.approx([5., 0.])
    assert out['minimum_n'] == [20., 80.]


@pytest.mark.parametrize('start,end', [(-1, 3), (1, 7), (4, 3)])
def test_lost_observation_intervals_are_rejected(start, end):
    with pytest.raises(ValueError):
        drift(np.zeros((6, 59)), start, end)
