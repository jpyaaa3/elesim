from workbench.research.analysis.go2_gen2_threshold_review import review
import pytest


def sample():
    return dict(profile="random",criteria_version=2,execution="finished",fault="",
                independent=True,solver_free=True,reached=True,violations=[[350,"tracking"]],
                tracking_error=17.,windows=[dict(ratios=[83.])],passed=False,final_hold=120)


def test_diagnostic_only():
    x=sample()
    assert review(x)["shadow"]=={"10":False,"15":False,"17":True,"20":True}
    assert not x["passed"]
    for issue in ("stand_revoked","recovery","yaw_leak","support_loss","tilt","interruption"):
        assert not any(review(dict(x,violations=x["violations"]+[[510,issue]]))["shadow"].values())
    assert not any(review(dict(x,reached=False))["shadow"].values())
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        review(dict(x,tracking_error=13.))
