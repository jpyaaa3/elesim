"""Replay early front-leg commands without starting a simulator."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_lead_pairs
    return go2_gen2_deadline_lead_pairs


def recording(audit, study="lead-plus", leg=1, stop=True):
    from workbench.research.support.go2_gen2_deadline_lead import Lead
    n = 30
    a = {key:np.zeros((n,d)) for key,d in dict(
        robust_feedback=52, robust_targets=50, robust_policy_raw=12, write=19, trace=39,
        arm_measured=12, arm_target=4, rl_sensors=26, gen2_dispatch=6).items()}
    a.update(rows=np.zeros((n+1,59)), rl_index=np.zeros((15,7)), rl_options=np.zeros((1,37)),
             domain_contacts=np.empty((0,3)), domain_force=np.empty((0,4)),
             pos=np.zeros((8,46,3)), quat=np.zeros((8,46,4)),
             robust_phase=np.array(["walk"]*4+["decel"]*(n-4)))
    q = np.repeat([0., .8, -1.5], 4)
    a["rows"][:,0] = np.arange(n+1)
    a["rows"][:,20:32] = q
    a["rows"][:,10:14] = 25.
    if stop:
        a["rows"][5:11,10+leg] = 0.
    a["robust_targets"][:,0] = np.arange(n)
    a["robust_targets"][:,26:] = np.tile(q,2)
    a["write"][:,0] = 1.
    a["robust_feedback"][:4,:3] = [.8,0.,.8]
    a["robust_feedback"][:,12:16] = a["rows"][:-1,10:14]
    b = deepcopy(a)
    action = Lead(study)
    for k in range(n):
        y = b["robust_targets"][k]
        y[26:38] += action.apply(k,b["robust_phase"][k],False,b["robust_feedback"][k],
                                 q.copy(),np.zeros(12))
        y[38:50] = y[26:38]
        b["trace"][k,15:27] = 20.*(y[38:50]-q)
        b["write"][k,-12:] = audit._torque(y[38:50], b["rows"][k])
    for key, values in (("base",action.bases), ("extra",action.log), ("step",action.steps)):
        b["cts_swing_"+key] = np.asarray(values)
    case = dict(split="screen",scene=5,n=4)
    row = dict(tracking=dict(pauses=[]),stop=dict(release=4,functional=dict(ok=False)))
    return a,b,case,(study,set(range(16))),row,row


@pytest.mark.parametrize("study,leg", [("lead-plus",0),("lead-minus",1)])
def test_replay_through_contact_and_release(audit,study,leg):
    args = recording(audit,study,leg)
    detail = audit.traces(*args)
    assert detail["leg"] == ("FL","FR")[leg]
    assert detail["writer"]["first"] == detail["writer"]["trigger"] == 6
    assert detail["landing"]["pulse"]["tick"] == 12
    assert detail["active_ticks"][-1] > 12
    assert len(detail["steps_m"]) == detail["torque_replayed_ticks"] == len(detail["active_ticks"])
    assert detail["steps_m"][0] == detail["step_m"]
    assert (detail["step_m"] > 0) == (study == "lead-plus")


def test_no_trigger_keeps_all_commands_and_physics(audit):
    args = recording(audit,stop=False)
    detail = audit.traces(*args)
    assert detail["leg"] is detail["landing"] is None and not detail["active_ticks"]
    args[1]["rows"][-1,3] = .1
    with pytest.raises(ValueError,match="different physics"):
        audit.traces(*args)


def test_leg_selection_ignores_negligible_projection(audit):
    _,b,*_ = recording(audit)
    b["cts_swing_step"][6:8] = 0.
    ticks, leg = audit.audit_motor(b,4)
    assert ticks[0] == 6 and leg == 1


def test_late_torque_drift_cannot_hide_behind_first_change(audit):
    args = recording(audit)
    b = args[1]
    b["write"][13,-1] += .02
    b["trace"][13,26] += .02
    with pytest.raises(AssertionError):
        audit.traces(*args)


@pytest.mark.parametrize("key,tick", [("arm_measured",5), ("gen2_dispatch",6),
                                      ("rows",6), ("robust_policy_raw",6)])
def test_intervention_must_not_follow_prior_drift(audit,key,tick):
    args = recording(audit)
    args[0][key][tick,0] += 1.
    with pytest.raises(ValueError):
        audit.traces(*args)


@pytest.mark.parametrize("change", ["single","slew","combined","other_leg","command","mode"])
def test_invalid_motor_evidence(audit,change):
    _,b,*_ = recording(audit)
    if change == "single":
        b["cts_swing_step"][7] *= .5
    elif change == "slew":
        b["robust_targets"][6:8,14] = .011
    elif change == "combined":
        b["robust_targets"][6:8,14] = .042
    elif change == "other_leg":
        b["cts_swing_extra"][8:10,0] += .0001
        b["robust_targets"][8:10,26] += .0001
    elif change == "command":
        b["robust_feedback"][9,0] = .5
    else:
        b["write"][9,1] = 1.
    with pytest.raises(ValueError):
        audit.audit_motor(b,4)


@pytest.mark.parametrize("suffix", ["10","20","13","31","../11"])
def test_only_signed_branches(audit,tmp_path,suffix):
    with pytest.raises(ValueError,match="signed"):
        audit.review(tmp_path,suffix,"0"*64)
