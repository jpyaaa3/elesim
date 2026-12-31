"""Audit support compression independently of its worker and of the final outcome."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_compress_pairs
    return go2_gen2_deadline_compress_pairs


def recorded(audit, study="compress-plus", rise=True, release=4):
    from workbench.research.support.go2_gen2_deadline_compress import Compress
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
    a["rows"][:,10:14] = [120.,0.,0.,75.]
    a["rows"][10:,10:14] = [40.,65.,50.,0.]
    a["rows"][:,16] = .15 if rise else -.05
    a["robust_targets"][:,0] = np.arange(n)
    a["robust_targets"][:,26:] = np.tile(q,2)
    a["write"][:,0] = 1.
    f = a["robust_feedback"]
    f[:release,:3] = [.8,0.,-.8]
    f[:,3:6] = [.025,.095,.3]
    f[:,8] = a["rows"][:-1,16]
    f[:,12:16] = a["rows"][:-1,10:14]
    f[:,16:28] = q
    b = deepcopy(a)
    action = Compress(study)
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


@pytest.mark.parametrize("study,release",[("compress-plus",4),("compress-minus",5)])
def test_replay_both_signs_through_support_switch(audit,study,release):
    data = audit.traces(*recorded(audit, study, release=release))
    assert data["writer"]["first"] == data["writer"]["trigger"] == release+release%2
    ticks = data["active_ticks"]
    assert ticks[-1]<release+24 and len(ticks)>2
    assert len(data["steps_m"])==data["torque_replayed_ticks"]==len(ticks)
    assert np.all((np.array(data["steps_m"][0])>0)==(study=="compress-plus"))


def test_no_rise_requires_identical_trajectory(audit):
    args = recorded(audit,rise=False)
    result = audit.traces(*args)
    assert result["writer"]["first"] is None and not result["active_ticks"]
    args[1]["rows"][-1,3] = .1
    with pytest.raises(ValueError,match="different physics"):
        audit.traces(*args)


@pytest.mark.parametrize("column,value",[(8,0.),(12,7.),(15,7.),(0,-.8),(1,.35),(2,0.)])
def test_trigger_requires_measured_rise_and_same_front_and_rear_support(audit,column,value):
    _,b,*_ = recorded(audit)
    f = b["robust_feedback"]
    f[3,column] = value
    if column in (12,15):
        f[3,13 if column==12 else 14] = 100.
    with pytest.raises(ValueError):
        audit.audit_motor(b,4,"compress-plus")


@pytest.mark.parametrize("change",["sign","odd","request","mode","slew","bound","project","late_torque"])
def test_physical_checks_independent_of_worker_verifier(audit,change):
    _,b,*_ = recorded(audit)
    study = "compress-plus"
    if change=="sign":
        study = "compress-minus"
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
    elif change=="project":
        b["cts_swing_step"][4:6,0] += 1.e-5
    elif change=="late_torque":
        k = np.flatnonzero(b["cts_swing_extra"].any(1))[-1]
        b["write"][k,-1] += .05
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
