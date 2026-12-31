"""Audit receiving hind-leg reach independently of its worker and of the final outcome."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_receive_pairs
    return go2_gen2_deadline_receive_pairs


def recorded(audit, study="receive-down", leg=3, release=4, delayed=0, turn=True,
             unloading=False):
    from workbench.research.support.go2_gen2_deadline_hind_receive import HindReceive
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
    start = release + release%2 + delayed
    a["rows"][:,10+leg-2] = 120.
    a["rows"][:,10+5-leg] = 75.
    a["rows"][:start-1,10+leg] = 20.
    if unloading:
        a["rows"][start-1:start+1,10+leg] = [35.,15.]
    a["robust_targets"][:,0] = np.arange(n)
    a["robust_targets"][:,26:] = np.tile(q,2)
    a["write"][:,0] = 1.
    f = a["robust_feedback"]
    f[:release,:3] = [.8,0.,-.8 if turn else 0.]
    f[:,3:6] = [.025,.095,.3]
    f[:,12:16] = a["rows"][:-1,10:14]
    f[:,16:28] = q
    f[:,40:] = np.tile([.1, .1, .022],4)
    f[:,42+3*leg] += .02
    b = deepcopy(a)
    action = HindReceive(study)
    for k in range(n):
        y = b["robust_targets"][k]
        y[26:38] += action.apply(k,b["robust_phase"][k],False,b["robust_feedback"][k],
                                 q.copy(),np.zeros(12))
        y[38:50] = y[26:38]
        b["trace"][k,3:15] = b["trace"][k,15:27] = 20.*(y[38:50]-q)
        b["write"][k,-12:] = audit.swing._torque(y[38:50],b["rows"][k])
    for key, values in (("base",action.bases), ("extra",action.log), ("step",action.steps)):
        b["cts_swing_"+key] = np.asarray(values)
    case = dict(split="screen",scene=5,n=release)
    row = dict(tracking=dict(pauses=[]),stop=dict(release=release,functional=dict(ok=False)))
    return a,b,case,(study,set(range(16))),row,row


@pytest.mark.parametrize("study,leg,release,delay",[
    ("receive-down",3,4,0), ("receive-up",2,5,0), ("receive-down",2,4,8)])
def test_both_legs_signs_and_onset_boundary(audit,study,leg,release,delay):
    args = recorded(audit, study, leg, release, delay)
    data = audit.traces(*args)
    first = release+release%2+delay
    assert data["writer"]["first"] == data["writer"]["trigger"] == first
    assert data["writer"]["joint"]//3 == data["receive_leg"] == leg
    ticks = data["active_ticks"]
    assert ticks[-1]<release+24 and len(ticks)>2
    assert len(data["steps_rad"])==data["torque_replayed_ticks"]==len(ticks)
    extra = args[1]["cts_swing_extra"][first,leg::4]
    np.testing.assert_allclose(data["torque_delta_nm"][3*leg:3*leg+3],20.*extra,atol=1.e-12)
    # Deliberately never assign successful contact to the receiving leg.
    assert not args[1]["rows"][first:,10+leg].any()


def test_no_turn_requires_identical_trajectory(audit):
    args = recorded(audit,turn=False)
    result = audit.traces(*args)
    assert result["writer"]["first"] is None and not result["active_ticks"]
    assert result["receive_leg"] is None
    args[1]["rows"][-1,3] = .1
    with pytest.raises(ValueError,match="different physics"):
        audit.traces(*args)


def test_declining_load_can_trigger_before_actual_liftoff(audit):
    data = audit.traces(*recorded(audit,leg=2,unloading=True))
    assert data["writer"]["first"] == data["release"]
    assert data["receive_leg"] == 2 and data["observation"]["loads_n"][2] == 15.


def rewrite_motors(b):
    extra = b["cts_swing_extra"]
    b["cts_swing_step"][:] = extra[:,10:12]
    y = b["robust_targets"]
    y[:,26:38] = b["cts_swing_base"]+extra
    y[:,38:50] = y[:,26:38]+y[:,14:26]
    torque = 20.*(y[:,38:50]-b["rows"][:-1,20:32])
    b["trace"][:,3:15] = b["trace"][:,15:27] = torque
    b["write"][:,-12:] = torque.reshape(-1,3,4).transpose(0,2,1).reshape(-1,12)


def test_zero_calf_component_does_not_hide_another_joint(audit):
    _,b,*_ = recorded(audit)
    extra = b["cts_swing_extra"]
    extra[:] = 0.
    extra[4:6,3] = .001
    rewrite_motors(b)
    direction = audit.projection(b["robust_feedback"][4:5],extra[4:5])[0,3]
    assert direction != 0.
    active, leg = audit.audit_motor(b,4,"receive-down" if direction<0. else "receive-up")
    assert leg == 3 and active.tolist() == [4,5]


@pytest.mark.parametrize("change",["sign","odd","request","mode","slew","bound","step","late_torque",
                                   "fore","other_hind","late","other_stop","late_start"])
def test_checks_independent_of_worker_verifier(audit,change):
    _,b,*_ = recorded(audit)
    study = "receive-down"
    if change=="sign":
        study = "receive-up"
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
    elif change in ("fore","other_hind","late"):
        k = 28 if change=="late" else 6
        j = {"fore":0,"other_hind":6,"late":11}[change]
        b["cts_swing_extra"][k:k+2,j] = .001
        rewrite_motors(b)
    elif change=="other_stop":
        b["robust_phase"][1] = "decel"
    elif change=="late_start":
        b["cts_swing_extra"][:] = 0.
        b["cts_swing_extra"][14:16,11] = .001
        rewrite_motors(b)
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
