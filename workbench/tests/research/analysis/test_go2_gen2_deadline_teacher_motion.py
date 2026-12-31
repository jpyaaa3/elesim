"""Owner-independent physical clock, preparation stages and incomplete teachers."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture
def motion(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_teacher_motion
    return go2_gen2_deadline_teacher_motion


def example(motion, *, pause=True):
    c = dict(n=640, key="WQ", path="A", tail=300, settle=180, dynamic=True)
    if pause:
        c.update(gen2_restart="stand", switch=[[200,[0.,0.,0.]], [420,[0.,-.35,-.8]]])
    u = motion.gates.commanded(c,c["n"]+300)
    x = np.zeros((len(u),59))
    with np.load(motion.gates.STAND_FILE,allow_pickle=False) as ref:
        x[:,0] = np.arange(len(u))
        x[:,3] = ref["body"][2]
        x[:,4:6] = np.rad2deg(ref["rpy"][:2])
        x[1:,6] = np.rad2deg(.01*np.cumsum(u[:-1,2]))
        x[:,10:14] = [40.,50.,60.,70.]
        yaw = np.deg2rad(.5*(x[1:,6]+x[:-1,6]))
        x[1:,14] = np.cos(yaw)*u[:-1,0]-np.sin(yaw)*u[:-1,1]
        x[1:,15] = np.sin(yaw)*u[:-1,0]+np.cos(yaw)*u[:-1,1]
        x[1:,19] = u[:-1,2]
        x[:,1:3] = np.cumsum(x[:,14:16],axis=0)*.01
        x[:,20:32] = ref["joints"]
        rot = Rotation.from_euler("xyz",x[:,4:7],degrees=True).as_matrix()
        x[:,44:56] = ((rot@ref["feet"].T).transpose(0,2,1)+x[:,None,1:4]).reshape(len(x),12)
        x[:,56:] = u
        x[:,9] = motion.stop_gate.measured_stop(x,ref)
    return c, x


def test_motion_is_identical_without_fabricated_cts_dispatch(motion):
    c,x = example(motion)
    a = motion.score(c,x,"")
    d = motion.score(dict(c,path="D2"),x,"")
    assert a==d and a["motion_ok"] and a["analysis_only"] and not a["promote"]
    assert a["stop"]["final_writer"] is None and "passed" not in a
    p, = a["tracking"]["pauses"]
    assert p["final_hold"]==220 and p["precision"]["ok"] and "first_fresh_cts" not in p
    assert a["stop"]["functional"]["tail"]==300
    assert [(w["start"],w["end"]) for w in a["tracking"]["windows"]]==[(150,200),(590,640)]
    assert a["tracking"]["windows"][1]["active_pct"]["vy"]==pytest.approx(100.)
    with pytest.raises(ValueError,match="dispatch"):
        motion.gates.motion(dict(c,path="D2"),x,x[:,9].astype(bool),[],[])


def test_precision_is_diagnostic_and_relapse_still_fails_functional_stop(motion):
    c,x = example(motion)
    x[201:421,20] += .15
    x[201:421,9] = 0.
    x[641:,20] += .15
    x[641:,9] = 0.
    result = motion.score(c,x,"")
    assert result["stand"] and result["motion_ok"] and not result["precise_stand"]
    assert not result["tracking"]["pauses"][0]["precision"]["ok"]
    # A fifth loaded observation confirms the stop. An exact 5 N loses it.
    x[206,11] = 5.
    x[646,13] = 5.
    failed = motion.score(c,x,"")
    assert not failed["motion_ok"] and not failed["stand"]
    assert failed["first_violation"]["tick"]==206
    assert failed["stop"]["functional"]["revoked_tick"]==646
    assert failed["stop"]["functional"]["tail"]==294


def test_ready_hold_does_not_remove_a_motion_failure(motion):
    c,x = example(motion,pause=False)
    stages = np.full(len(x),"walk",dtype="U14")
    stages[:39] = "to_ready"
    stages[39:48] = "ready_hold"
    x[39:49,14:20] = 0.
    x[39:49,20] += .2
    result = motion.score(c,x,"",stages=stages)
    entry, = result["setup_events"]
    assert entry["tick"]==39 and entry["reason"]=="unrequested_stop"
    assert entry["stage"]=="ready_hold" and entry["previous_stage"]=="to_ready"
    assert not result["balance"] and not result["motion_ok"] and result["command"]
    assert not motion.score(c,x,"")["motion_ok"]


def test_legacy_tail_never_inferred_and_partial_pause_never_padded(motion):
    c,x = example(motion)
    del c["tail"]
    legacy = motion.score(c,x[:-80],"")
    assert legacy["stop"]["functional"]["observed"]==220
    assert not legacy["stop"]["complete"] and not legacy["motion_ok"]
    assert legacy["first_violation"]["reason"]=="incomplete"
    brief = motion.score(c,x[:420],"body_envelope")
    assert brief["first_violation"]["tick"]==419 and not brief["balance"]
    assert brief["tracking"]["pauses"][0]["reason"]=="incomplete_pause"
    assert brief["stop"]["functional"]["observed"]==0 and not brief["command"]
    assert not brief["tracking"]["windows"][1]["measured"]


def test_physical_violations_and_invalid_exemptions(motion):
    c,x = example(motion)
    x[15,7] = x[16,8] = 1.
    x[20:30,10:14] = 0.
    x[31,4] = 15.0001
    x[32,3] = .19
    result = motion.score(c,x,"")
    assert [(e["reason"],e["tick"]) for e in result["violations"]]==[
        ("recovery",15),("reposition",16),("support_loss",29),("tilt",31),("low_body",32)]
    with pytest.raises(ValueError,match="exception"):
        motion.score(c,x,"",spans=[(20,40)])
    with pytest.raises(ValueError,match="impact trace"):
        motion.score(dict(c,gen2_impacts={"events":[{}]}),x,"")
    with pytest.raises(ValueError,match="stage clock"):
        motion.score(c,x,"",stages=["walk"]*10)
    with pytest.raises(ValueError,match="180/300"):
        motion.score(dict(c,settle=120),x,"")
    with pytest.raises(ValueError,match="180/300"):
        motion.score(dict(c,tail=220),x,"")


def test_signed_tracking_uses_displacement_and_validates_observed_stand(motion):
    c,x = example(motion)
    # Sensor velocity and the requested command remain unchanged.
    shift = x[590,1:3]-x[591:,1:3]
    x[591:,44:56].reshape(-1,4,3)[:,:,:2] += shift[:,None,:]
    x[591:,1:3] = x[590,1:3]
    result = motion.score(c,x,"")
    assert not result["command"] and result["first_violation"]["tick"]==640
    assert result["first_violation"]["axis"]=="vy"
    x[640,9] = 1.
    with pytest.raises(ValueError,match="Stand disagrees"):
        motion.score(c,x,"")
    x[640,9] = 0.
    x[590,57] *= -1.
    with pytest.raises(ValueError,match="physical timeline"):
        motion.score(c,x,"")


def test_crosscheck_ignores_only_owner_and_exposure_evidence(motion):
    c,x = example(motion)
    actual = motion.score(c,x,"")
    pause, = actual["tracking"]["pauses"]
    tracking = dict(actual["tracking"],pauses=[dict(pause,first_fresh_cts=None)])
    extra = [dict(tick=600,gate="command",reason="restart_not_delivered"),
             dict(tick=940,gate="exposure",reason="arm_not_reached")]
    stored = dict(actual, tracking=tracking, violations=extra, command=False)
    motion.crosscheck(actual,stored)
    tracking["pauses"][0]["final_hold"] -= 1
    with pytest.raises(ValueError,match="v10"):
        motion.crosscheck(actual,stored)


def test_fresh_teacher_requires_post_restart_input_before_final_stop(motion):
    c,x = example(motion)
    stamps = [-1]*(len(x)-1)
    stamps[48],stamps[420],stamps[425],stamps[640] = 47,419,424,640
    audit = dict(fresh_ticks=[48,420,425,640],source_ticks=stamps,eligible=False)
    delivery = motion.mppi_delivery(c,x,audit)
    assert delivery["delivered"] and not delivery["eligible"]
    assert delivery["starts"]==[
        dict(request=0,end=200,first_fresh_mppi=48,delay_ms=480),
        dict(request=420,end=640,first_fresh_mppi=425,delay_ms=50)]
    audit["fresh_ticks"].remove(425)
    audit["eligible"] = True
    missing = motion.mppi_delivery(c,x,audit)
    assert not missing["delivered"] and missing["starts"][1]["first_fresh_mppi"] is None
    stamps[48] = 49
    with pytest.raises(ValueError,match="MPPI clock"):
        motion.mppi_delivery(c,x,audit)
