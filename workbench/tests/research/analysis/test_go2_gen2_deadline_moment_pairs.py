"""Verify two separate stops and final clipped authority for public 1233."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_moment_pairs
    return go2_gen2_deadline_moment_pairs


def recorded(audit,study="moment-damp",pause=6,*,clip=0,front=True,side=True):
    from workbench.research.support.go2_gen2_deadline_support_moment import SupportMoment
    n = 108
    a = {k:np.zeros((n,m)) for k,m in dict(
        robust_feedback=52,robust_targets=50,robust_policy_raw=12,write=19,trace=39,
        rl_sensors=26,arm_measured=12,arm_target=4,gen2_dispatch=6,gen2_material=4).items()}
    a.update(rows=np.zeros((n+1,59)),robust_phase=np.full(n,"walk",dtype="U10"),
             rl_index=np.zeros((n//2,7)),rl_options=np.zeros((2,37)),
             domain_contacts=np.empty((0,3)),domain_force=np.empty((0,4)),
             pos=np.zeros((n//4,46,3)),quat=np.zeros((n//4,46,4)),
             held_ticks=np.arange(-10,n+1),held_samples=np.zeros((n+11,12)),
             g2_support=np.zeros((n+11,17)),gen2_reaction=np.zeros((n,4,3)))
    a["rows"][:,0] = np.arange(n+1)
    a["robust_targets"][:,0] = np.arange(n)
    a["write"][:,0] = 1.
    f = a["robust_feedback"]
    f[:pause,:3] = [.8 if front else -.8,0.,.8]
    f[48:69,:3] = [0.,-.35,-.8] if side else [-.8,0.,-.8]
    f[:,3:6] = [.13,-.09,1.2]
    f[:,9:12] = [.06,.12,.48]
    f[:,12:16] = [60.,39.,49.,55.]
    f[:,16:28] = [.1,-.1,.1,-.1,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5]
    for release,end in ((pause,48),(69,n)):
        a["robust_phase"][release:release+24] = "decel"
        a["robust_phase"][release+24:end] = "hold"
        a["write"][release+24:end,1] = a["robust_targets"][release+24:end,1] = 1
    # A large pre-existing CTS demand can hide the probe before clipping ends.
    a["robust_targets"][pause:pause+clip,26:38] = 1.5
    b = deepcopy(a)
    actor = SupportMoment(study)
    for k,y in enumerate(b["robust_targets"]):
        offset = actor.apply(k,b["robust_phase"][k],bool(y[1]),f[k],y[26:38],y[14:26])
        y[26:38] = y[26:38]+offset
    b["cts_swing_base"] = np.array(actor.bases)
    b["cts_swing_extra"] = np.array(actor.log)
    b["cts_swing_step"] = np.array(actor.steps)
    b["cts_moment_ground"] = np.array(actor.forces)
    for z in (a,b):
        y = z["robust_targets"]
        y[:,38:50] = y[:,26:38]
        z["trace"][:,3:15] = 20.*y[:,38:50]
        z["trace"][:,15:27] = np.clip(z["trace"][:,3:15],-23.5,23.5)
        z["write"][:,7:] = z["trace"][:,15:27][:,audit.LEG_ORDER]
    mid = dict(release=pause,restart=48,first_fresh_cts=48,ok=True,precision=dict(ok=False))
    score = dict(tracking=dict(pauses=[mid]),stop=dict(
        release=69, complete=True, functional=dict(ok=True),strict=dict(ok=True)))
    return a,b,dict(split="screen",scene=5,n=69),(study,set(range(16))),score,deepcopy(score)


@pytest.mark.parametrize("study",["moment-damp","moment-reverse"])
@pytest.mark.parametrize("pause",[6,7])
def test_both_stops_use_their_local_force_and_torque(audit,study,pause):
    args = recorded(audit,study,pause)
    d = audit.traces(*args)
    assert d["writer"]["first"] == pause+pause%2
    assert len(d["active_ticks"]) == 44
    for stop,t in zip(d["stops"],[pause+pause%2,70],strict=True):
        assert stop["first_local"] == stop["trigger"] == t
        assert stop["local_ticks"] == stop["changed_ticks"] == list(range(t,t+22))
        np.testing.assert_allclose(stop["torque_delta_nm"],args[1]["write"][t,7:])
        assert abs(sum(stop["ground_n"])) < 1.e-10
        assert np.linalg.norm(stop["step"]) > 0.


def test_clipping_separates_request_from_first_visible_effect(audit):
    data = audit.traces(*recorded(audit,clip=3))
    assert data["writer"]["trigger"] == 6
    assert data["writer"]["first"] == data["stops"][0]["first_local"] == 9
    assert data["stops"][1]["first_local"] == 70
    data = audit.traces(*recorded(audit,clip=22))
    assert data["writer"]["first"] == 70 and data["stops"][0]["first_local"] is None
    data = audit.traces(*recorded(audit,clip=22,side=False))
    assert data["writer"]["first"] is None and data["writer"]["trigger"] == 6


def test_no_eligible_turn_preserves_full_state(audit):
    args = recorded(audit,front=False,side=False)
    assert not audit.traces(*args)["active_ticks"]
    args[1]["held_samples"][-1,2] = .1
    with pytest.raises(ValueError):
        audit.traces(*args)


@pytest.mark.parametrize("key,index",[("robust_feedback",9),("held_samples",19),
                                      ("gen2_reaction",8),("rl_sensors",9),("rl_index",4),
                                      ("robust_policy_raw",9),("arm_target",9)])
def test_identical_physics_and_native_actor_until_first_applied_write(audit,key,index):
    args = recorded(audit,clip=3)
    args[0][key][index,2] += .01
    with pytest.raises(ValueError):
        audit.traces(*args)


@pytest.mark.parametrize("key",["cts_moment_ground","cts_swing_extra","cts_swing_step"])
def test_independent_virtual_work_rejects_wrong_sign_or_joint(audit,key):
    _,b,_,config,*_ = recorded(audit)
    ticks = np.flatnonzero(b["cts_swing_extra"].any(axis=1))
    b[key][ticks[0],0] += .001
    with pytest.raises(ValueError):
        audit.check_moment(b,config[0],ticks)


def test_a_hidden_or_duplicated_motor_change_is_detected(audit):
    args = recorded(audit)
    args[1]["trace"][88,15] += .01
    args[1]["write"][88,7] += .01
    with pytest.raises(AssertionError):
        audit.traces(*args)


def test_extra_at_unregistered_pause_is_rejected(audit):
    args = recorded(audit)
    for score in args[-2:]:
        score["tracking"]["pauses"] = []
    with pytest.raises(ValueError,match="outside a stop"):
        audit.traces(*args)
