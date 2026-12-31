import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_stand_margin import diagnose
from workbench.research.support.go2_gen2_criteria import criteria


@pytest.mark.parametrize("dynamic",[False,True])
def test_distinguish_transient_and_revoked_stand(dynamic):
    case = dict(n=10,dynamic=dynamic)
    rules = criteria(case)
    ref = dict(feet=np.zeros((4,3)),body=np.zeros(3),joints=np.zeros(12),rpy=np.zeros(3))
    r = np.zeros((case["n"]+rules.tail+1,59))
    r[:,10:14] = 15.
    r[:,9] = 1
    r[15,14] = .02
    r[15,9] = 0
    r[21,10] = 5.
    r[21,9] = 0
    r[-1,44] = .0075
    info, errors = rules.stand(r[11:,9].astype(bool).tolist(),10)
    assert errors == [(21,"stand_revoked")]
    score = dict(info,profile=rules.name)
    result = diagnose(r,ref,case,score)
    assert result["first_stand_error"]["tick"] == 21
    assert result["first_stand_error"]["limiting"] == "load"
    assert result["worst_required"]["limiting"] == "foot_xy"
    assert result["worst_required"]["slack"] == pytest.approx(.25)
    assert result["reserve_ticks"] == rules.tail-11-rules.hold
    r[21,9] = 1
    with pytest.raises(AssertionError):
        diagnose(r,ref,case,score)
