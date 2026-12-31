import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_motor_pair import first_output


def sample():
    w = np.zeros((4,19))
    w[:,0] = 1.
    w[2:,1] = 1.
    targets = np.zeros((4,50))
    targets[:,0] = np.arange(4)
    targets[:,1] = w[:,1]
    return dict(write=w, robust_targets=targets, trace=np.zeros((4,39)),
                rows=np.zeros((5,59)), robust_phase=["decel"]*2+["transfer"]*2)


def test_two_modes_and_prefix():
    a,b = sample(),sample()
    assert first_output(a,b,None)["first"] is None
    b["write"][2,-1] = b["robust_targets"][2,-1] = .05
    assert first_output(a,b,1)["mode"] == "position_rad"
    b["rows"][3,2] = 5
    assert first_output(a,b,1)["first"] == 2
    b["rows"][2,2] = 3
    with pytest.raises(ValueError):
        first_output(a,b,1)
    b["write"][1,8] = b["trace"][1,19] = 2.
    result = first_output(a,b,1)
    assert result["mode"] == "torque_Nm" and result["joint"] == 1


@pytest.mark.parametrize("error", ["source","count","time","missing","late","drift"])
def test_malformed_or_unexplained_output(error):
    a,b = sample(),sample()
    if error == "source":
        b["write"][1,7] = .01
    if error == "count":
        b["write"][1,0] = 2
    if error == "time":
        b["robust_targets"][1,0] = 3
    if error == "drift":
        b["rows"][-1,1] = .03
    if error in ("missing","late"):
        b["robust_targets"][2,-2] = b["write"][2,-2] = .01
    with pytest.raises(ValueError):
        first_output(a,b,3 if error == "late" else None)
