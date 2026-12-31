import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_action_range as audit


def test_restart_timestamp():
    z = dict(rows=np.zeros((401,59)),write=np.zeros((400,19)),held_samples=np.zeros((581,3)))
    digest = audit.prefix(z)
    z["rows"][400,56] = .8
    assert digest == audit.prefix(z)
    z["rows"][400,1] = .001
    assert digest != audit.prefix(z)
    z["write"] = z["write"][:-1]
    assert audit.prefix(z) is None


def test_signed_gain_cannot_leak_into_final_stop(monkeypatch):
    k = audit.brake.BRAKE
    ids = np.full((102,7),-1)
    ids[90:,k] = 0
    data = dict(rl_options=np.array([[180,k,np.arctanh(.95),0.,0.,0.,0.,1.]]),rl_index=ids,
                robust_feedback=np.zeros((204,52)),write=np.zeros((204,19)),
                robust_phase=np.full(204,"decel"),robust_policy_raw=np.zeros((204,12)),
                robust_targets=np.zeros((204,50)),rows=np.zeros((205,59)))
    monkeypatch.setattr(audit.brake,"_basis",lambda _:np.full(12,.001))
    data["robust_policy_raw"][180:] = .00095
    data["robust_targets"][180:,14:26] = .00095
    data["write"][180:,-12:] = .019
    w = np.zeros((7,1))
    assert audit.policy_trace(data,w,.95) == list(range(180,204,2))
    with pytest.raises(ValueError, match="unexpected gain"):
        audit.policy_trace(data,w,-.95)
    extra = data["rl_options"].copy()
    extra[0,0] = 560
    data["rl_options"] = np.vstack((data["rl_options"],extra))
    with pytest.raises(ValueError, match="unexpected gain"):
        audit.policy_trace(data,w,.95)


def test_last_option_is_held_through_extended_deceleration(monkeypatch):
    k = audit.brake.BRAKE
    ids = np.full((201,7),-1)
    ids[90:104,k] = 0
    z = dict(robust_phase=np.array(["walk"]*180+["decel"]*27+["transfer"]*194),
             rows=np.zeros((401,59)),rl_options=np.array([[180,k,0.]]),rl_index=ids,
             robust_feedback=np.zeros((401,52)),robust_policy_raw=np.zeros((401,12)))
    monkeypatch.setattr(audit.brake,"_basis",lambda _:np.ones(12))
    z["rows"][:,10:14] = 10.
    z["rows"][327,14] = .025
    result = audit.transition(z)
    assert result["end"] == result["transfer"] == 207
    assert result["last"] == {"speed_mps":327}
    ids[120,k] = 0
    with pytest.raises(ValueError,match="leaked"):
        audit.transition(z)
