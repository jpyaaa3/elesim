import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_hind_transfer import lift_summary


@pytest.mark.parametrize("moving,opposite,sign", [("RR",12,1),("RL",13,-1)])
def test_other_hind_and_body_coordinates(moving,opposite,sign):
    x = np.zeros((401,59))
    x[:,6] = 90
    x[245,14] = .2*sign
    x[:,12:14] = 30
    x[239:241,opposite] = [5,6]
    x[241,opposite] = 0
    x[241:243,25-opposite] = 0
    x[243,opposite] = 5
    p = np.full(400,"transfer",dtype="U20")
    p[210:220] = "place_FL"
    p[220:230] = "place_FR"
    p[240:250] = "place_"+moving
    p[250:] = "settle"
    result=lift_summary(dict(rows=x, robust_phase=p))
    assert result["k"] == 240
    assert result["settle"] == 250
    assert result["loss_ms"] == 20 and result["both_ms"] == 10
    assert result["side_peak"] == pytest.approx(200)
    np.testing.assert_array_equal(result["other_hind_n"], [5,6])


def test_missing_placement_is_censored():
    z = dict(rows=np.zeros((201,59)),robust_phase=np.full(200,"transfer"))
    assert lift_summary(z) == {"moves":[]}
