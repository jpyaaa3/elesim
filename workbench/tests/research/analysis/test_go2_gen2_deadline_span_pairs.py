"""Public position-write and settle-clock comparisons without a GPU."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_span_pairs
    return go2_gen2_deadline_span_pairs


def recording(activate=True):
    from workbench.research.support.go2_gen2_deadline_settle_span import SettleSpan
    n = 7
    a = {key:np.zeros((n,d)) for key,d in dict(
        robust_feedback=52, robust_targets=50, robust_policy_raw=12, write=19, trace=39,
        arm_measured=12, arm_target=4, rl_sensors=26, gen2_dispatch=6).items()}
    a.update(rows=np.zeros((n+1,59)), rl_index=np.zeros((4,7)), rl_options=np.zeros((1,37)),
             domain_contacts=np.empty((0,3)), domain_force=np.empty((0,4)),
             pos=np.zeros((2,46,3)), quat=np.zeros((2,46,4)),
             robust_phase=np.array(["walk","settle","settle","hold","settle","settle","settle"]))
    a["robust_targets"][:,0] = np.arange(n)
    a["robust_targets"][1:,1] = 1.
    a["write"][:,0] = 1.
    a["write"][1:,1] = 1.
    a["robust_feedback"][0,0] = -.8
    a["robust_feedback"][:,12:16] = 20.
    a["robust_feedback"][-1,15] = 0. if activate else 17.
    b = deepcopy(a)
    b["cts_settle_span"] = np.zeros((n,6))
    b["cts_settle_span"][:,0] = np.arange(n)
    b["cts_settle_norms"] = np.zeros((n,9))
    hook = SettleSpan(b["cts_settle_span"], b["cts_settle_norms"])
    for k in (4,5,6):
        hook.tick = k
        sample = SimpleNamespace(feet=np.zeros((1,4,3)), loads=b["robust_feedback"][k:k+1,12:16])
        hook.apply(sample, np.ones((4,3))*.01)
    if activate:
        b["write"][6,-1] = b["robust_targets"][6,-1] = b["robust_targets"][6,37] = .015
        b["rows"][7,1] = .001
    case = dict(name="actor-x", scene=1, split="screen", n=4)
    return a,b,case,("settle-span",set(range(16)))


def test_earliest_actual_position_write(audit):
    detail = audit.traces(*recording())
    assert detail["writer"]["first"] == detail["writer"]["trigger"] == 6
    assert detail["writer"]["mode"] == "position_rad"
    assert detail["trace"] == 1
    assert detail["final_settle"][1]["rr_peak_deg"] == pytest.approx(np.degrees(.015))
    assert detail["settle"][1]["crossings"] == detail["settle"][1]["rr_crossings"] == 1
    assert detail["settle"][1]["peak_joint"] == 11


def test_inactive_has_identical_physics_and_commands(audit):
    a,b,case,cfg = recording(False)
    detail = audit.traces(a,b,case,cfg)
    assert detail["writer"]["first"] is detail["writer"]["trigger"] is None
    b["rows"][-1,1] = .01
    with pytest.raises(ValueError, match="different physics"):
        audit.traces(a,b,case,cfg)


@pytest.mark.parametrize("key,k", [("rows",6), ("robust_policy_raw",6), ("robust_targets",6),
                                   ("gen2_dispatch",6), ("write",5), ("arm_measured",5)])
def test_prefix_includes_sensed_state_at_first_change(audit,key,k):
    a,b,case,cfg = recording()
    b[key][k,0] = 13.
    with pytest.raises(ValueError):
        audit.traces(a,b,case,cfg)


def test_no_jump_over_intervening_stage(audit):
    a,_,_,_ = recording()
    a["write"][:3,-1] = 50.
    a["robust_feedback"][:3,12] = 0.
    a["robust_feedback"][-1,15] = 15.
    full = audit.settle(a)
    assert full["pairs"] == 3 and full["ticks"] == 5
    assert full["crossings"] == full["peak_deg"] == 0.
    single = audit.settle(a,6)
    assert single["pairs"] == 0 and single["peak_deg"] is None
    a["write"][6,1] = 0.
    with pytest.raises(ValueError, match="invalid settle"):
        audit.settle(a)


def test_unknown_job_suffix_refused(audit,tmp_path):
    with pytest.raises(ValueError, match="unknown 1211 job"):
        audit.review(tmp_path,"11","d"*64)
