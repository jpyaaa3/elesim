"""Audit hind-leg torque retention independently of its worker and of the final outcome."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_retention_pairs
    return go2_gen2_deadline_retention_pairs


def recorded(audit, study="retention-plus", leg=3, release=4, delay=0, loss=True):
    from workbench.research.support.go2_gen2_deadline_hind_retention import HindRetention
    n = 32
    a = {key:np.zeros((n,width)) for key,width in dict(
        robust_feedback=52, robust_targets=50, robust_policy_raw=12, write=19, trace=39,
        arm_measured=12, arm_target=4, rl_sensors=26, gen2_dispatch=6).items()}
    a.update(rows=np.zeros((n+1,59)), rl_index=np.zeros((n//2,7)), rl_options=np.zeros((1,37)),
             domain_contacts=np.empty((0,3)), domain_force=np.empty((0,4)),
             pos=np.zeros((n//4,46,3)), quat=np.zeros((n//4,46,4)),
             robust_phase=np.array(["walk"]*release+["decel"]*(n-release)))
    q = np.repeat([.1, .8, -1.5], 4)
    a["rows"][:,0] = np.arange(n+1)
    a["rows"][:,20:32] = q
    a["rows"][:,10:14] = [120.,0.,0.,0.]
    a["rows"][:,10+leg] = 75.
    a["rows"][:,10+5-leg] = 5.
    a["robust_targets"][:,0] = np.arange(n)
    a["robust_targets"][:,26:] = np.tile(q,2)
    a["write"][:,0] = 1.
    f = a["robust_feedback"]
    f[:release,:3] = [.8,0.,-.8]
    f[:,3:6] = [.025,.095,.3]
    f[:,12:16] = a["rows"][:-1,10:14]
    f[:,16:28] = q
    # The delivered q and dq differ from the physical state at motor write.
    # A positive pre-limit CTS effort drops from 4 Nm to 3 Nm at onset.
    start = release + release%2 + delay
    f[:,24+leg] -= .2
    if loss:
        f[start:,36+leg] = 2.
    b = deepcopy(a)
    action = HindRetention(study)
    for k in range(n):
        y = b["robust_targets"][k]
        y[26:38] += action.apply(k,b["robust_phase"][k],False,b["robust_feedback"][k],
                                 q.copy(),np.zeros(12))
        y[38:50] = y[26:38]
        b["trace"][k,15:27] = 20.*(y[38:50]-q)
        b["write"][k,-12:] = audit._torque(y[38:50],b["rows"][k])
    for key, values in (("base",action.bases), ("extra",action.log), ("step",action.steps)):
        b["cts_swing_"+key] = np.asarray(values)
    case = dict(split="screen",scene=5,n=release)
    row = dict(tracking=dict(pauses=[]),stop=dict(release=release,functional=dict(ok=False)))
    return a,b,case,(study,set(range(16))),row,row


@pytest.mark.parametrize("study,leg,release,delay",[
    ("retention-plus",3,4,0), ("retention-minus",2,5,0), ("retention-plus",2,4,10)])
def test_both_legs_signs_and_onset_boundary(audit,study,leg,release,delay):
    args = recorded(audit, study, leg, release, delay)
    data = audit.traces(*args)
    first = release+release%2+delay
    assert data["writer"]["first"] == data["writer"]["trigger"] == first
    assert data["writer"]["joint"] == 3*leg+2
    assert data["support_leg"] == leg
    assert data["cts_torque_nm"] == pytest.approx([4.,3.])
    ticks = data["active_ticks"]
    assert ticks[-1]<release+24 and len(ticks)>2
    assert len(data["steps_rad"])==data["torque_replayed_ticks"]==len(ticks)
    step = data["steps_rad"][0][leg-2]
    assert (step>0.) == (study=="retention-plus")
    assert data["torque_delta_nm"][3*leg+2] == pytest.approx(20.*step)


def test_no_decrease_requires_identical_trajectory(audit):
    args = recorded(audit,loss=False)
    result = audit.traces(*args)
    assert result["writer"]["first"] is None and not result["active_ticks"]
    assert result["support_leg"] is result["cts_torque_nm"] is None
    args[1]["rows"][-1,3] = .1
    with pytest.raises(ValueError,match="different physics"):
        audit.traces(*args)


@pytest.mark.parametrize("k,column,value",[(3,15,7.),(4,15,7.),(4,14,5.01),
                                           (3,0,-.8),(3,1,.35),(3,2,0.),(4,39,0.)])
def test_trigger_requires_support_turn_and_cts_loss(audit,k,column,value):
    _,b,*_ = recorded(audit)
    b["robust_feedback"][k,column] = value
    with pytest.raises(ValueError):
        audit.audit_motor(b,4,"retention-plus")


def test_excludes_learned_torque_from_trigger(audit):
    _,b,*_ = recorded(audit)
    # A decreasing actor correction cannot supply the missing CTS loss.
    b["robust_feedback"][4,39] = 0.
    b["robust_targets"][2:4,25] = .004
    with pytest.raises(ValueError,match="CTS support"):
        audit.audit_motor(b,4,"retention-plus")


@pytest.mark.parametrize("change",["sign","odd","request","mode","slew","bound","step","late_torque",
                                   "hip","second_calf","late","other_stop","late_start"])
def test_checks_independent_of_worker_verifier(audit,change):
    _,b,*_ = recorded(audit)
    study = "retention-plus"
    if change=="sign":
        study = "retention-minus"
    elif change=="odd":
        b["cts_swing_step"][5] *= .8
    elif change=="request":
        b["robust_feedback"][5,0] = .8
    elif change=="mode":
        b["write"][5,1] = 1.
    elif change=="slew":
        b["robust_targets"][4:6,15] = .011
    elif change=="bound":
        b["robust_targets"][4:6,15] = .042
    elif change=="step":
        b["cts_swing_step"][4:6,0] += 1.e-5
    elif change=="late_torque":
        k = np.flatnonzero(b["cts_swing_extra"].any(1))[-1]
        b["write"][k,-1] += .05
    elif change in ("hip","second_calf","late"):
        k = 28 if change=="late" else 6
        j = {"hip":3,"second_calf":10,"late":11}[change]
        b["cts_swing_extra"][k:k+2,j] = .001
        b["robust_targets"][k:k+2,26+j] += .001
        b["cts_swing_step"][:] = b["cts_swing_extra"][:,10:12]
    elif change=="other_stop":
        b["robust_phase"][1] = "decel"
    elif change=="late_start":
        b["cts_swing_extra"][4:16] = 0.
        b["cts_swing_step"][4:16] = 0.
        b["robust_targets"][4:16,26:38] = b["cts_swing_base"][4:16]
    with pytest.raises((AssertionError,ValueError)):
        audit.audit_motor(b,4,study)


@pytest.mark.parametrize("field,tick",[("rows",4),("arm_target",4),("robust_policy_raw",4),
                                        ("gen2_dispatch",4),("trace",3)])
def test_same_initial_command_and_observation(audit,field,tick):
    args = recorded(audit)
    args[0][field][tick,0] += 1.
    with pytest.raises(ValueError):
        audit.traces(*args)


@pytest.mark.parametrize("suffix", ["10","20","13","31","../11"])
def test_only_registered_suffixes(audit,tmp_path,suffix):
    with pytest.raises(ValueError,match="signed"):
        audit.review(tmp_path,suffix,"0"*64)
