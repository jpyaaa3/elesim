import numpy as np
import pytest

from workbench.research.analysis.go2_robust_support_compare import compare, divergence


def test_prefixes_and_equal_outputs():
    a = np.zeros((10, 19))
    assert divergence(a, a) is None
    assert divergence(a, a[:6]) == 6


def test_changed_approval_precedes_motion_and_load():
    x = dict(write=np.zeros((5,19)), rows=np.zeros((6,59)),
             landing_log=np.array([[2,1,0,1,1,4,1,0,35.,14.,0.]]))
    y = {k:v.copy() for k,v in x.items()}
    y["landing_log"][0,[7,10]] = [1.,5.6]
    y["write"][2,7] = 1.
    y["rows"][3,10] = 2.
    result = compare(x,y)
    assert result["write"] == 2 and result["state"] == result["load"] == 3
    assert result["first_opposite_gate"]["allowed"] == [False,True]
    y["rows"][2,10] = 3.
    with pytest.raises(ValueError,match="unexplained physical fork"):
        compare(x,y)
