import numpy as np
import pytest

from workbench.research.analysis.go2_robust_retry_release import outgoing, offset

FEET = np.zeros((4,3))


def trial():
    x = np.zeros((7,52))
    x[:,10] = .8
    x[:,40::3] = [.07,-.06,-.1,.06]
    x[:,6:10] = [90,65,30,60]
    x[0,9] = 0.
    x[3:,7:9] = 0.
    return dict(domain_sensed=x,sensor_timestamp=np.tile(np.arange(7)[:,None],(1,4)))


def test_late_hind_support():
    raw = trial()
    assert offset(raw,FEET,0,False) == (None,0)
    assert offset(raw,FEET,0,True) == (1,4)
    raw["domain_sensed"][0,9] = 60.
    assert offset(raw,FEET,0,True) == offset(raw,FEET,0,False) == (0,4)


def test_only_fresh_and_within_two_ticks():
    raw = trial()
    raw["sensor_timestamp"][1,1] = 0
    assert offset(raw,FEET,0,True) == (2,4)
    raw["sensor_timestamp"][2,1] = 0
    assert offset(raw,FEET,0,True) == (None,0)
    raw["sensor_timestamp"][1,1] = 1
    with pytest.raises(ValueError):
        offset(raw,FEET,0,True)


@pytest.mark.parametrize("col,value", [(9,5.),(6,5.),(7,0.),(10,.49),(40,-.01),(43,.02),(7,500.)])
def test_preserves_geometry_and_support(col,value):
    row = trial()["domain_sensed"][1]
    assert outgoing(row,FEET) == [1,2]
    row[col] = value
    assert outgoing(row,FEET) is None


def test_not_free_for_two_ticks():
    raw = trial()
    raw["domain_sensed"][4::2,7] = 6.
    assert offset(raw,FEET,0,True) == (1,6)
