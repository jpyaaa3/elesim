"""Synthetic receiving-foot contact clocks and paired motor reports."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_receive_report
    return go2_gen2_deadline_receive_report


@pytest.mark.parametrize("leg",[2,3])
def test_first_return_and_second_consecutive_sample_after_unloading(report,leg):
    loads = np.zeros((35,4))
    loads[8:15,leg] = [12.,12.,5.,5.01,5.,11.,12.]
    # The opposite foot's pre-write low value must not count.
    loads[9:13,5-leg] = 8.
    event = report.handoff(loads,leg,6,8,34)
    assert event == report.Transfer(40,50,80,70,False)
    loads[8,leg] = 5.
    event = report.handoff(loads,leg,6,8,34)
    assert event == report.Transfer(20,30,80,70,False)


def test_unbroken_support_requires_full_coverage_and_excludes_later_loss(report):
    loads = np.ones((41,4))*10.
    loads[31:,2:] = 0.
    assert report.handoff(loads,2,6,8,40) == report.Transfer(None,None,None,None,True)
    assert report.handoff(loads,2,6,8,29) == report.Transfer(None,None,None,None,False)
    loads[29,2] = 5.
    loads[30,3] = 5.
    assert report.handoff(loads,2,6,8,40) == report.Transfer(230,240,None,240,False)
    with pytest.raises(ValueError,match="receiving foot"):
        report.handoff(loads,1,6,8,40)


def trace(n,leg,axis,changed):
    t,k = 6,8
    x = np.zeros((n+1,59))
    x[:,0] = np.arange(n+1)
    x[:,3] = .30
    x[:,10:14] = 10.
    x[k+1:k+4,10+leg] = 5.
    x[k+1:k+4,10+5-leg] = 0.
    if changed:
        x[k+1:,10+leg] = 8.
    x[:,46+3*leg] = .022
    x[t+11:t+12,46+3*leg] += .008 if changed else .010
    x[t+24:t+25,46+3*leg] -= .0003
    x[k+1,1] = .025
    x[k+2:,1] = .015
    x[t+25:,1] = .120
    x[t+25:,5] = 19.
    w = np.zeros((n,19))
    if changed:
        w[k,-12+3*leg+axis] = .18
    w[t+24:,1] = 1.
    feedback = np.zeros((n,52))
    feedback[t-1,:3] = [.8,0.,.8]
    f = np.zeros((n,4,3))
    f[:,:,2] = x[1:,10:14]
    held = np.zeros((n+1,21))
    held[:,14:17] = x[:,1:4]
    held[:,17] = 1.
    fault = "" if changed else "body_envelope"
    z = dict(rows=x,write=w,gen2_reaction=f,robust_feedback=feedback,fault=fault,
             held_samples=held,held_centers=np.zeros((1,3)),held_ticks=x[:,0],
             links=np.array(["base"]),g2_mass=np.array([1.]))
    score = dict(ticks=n,fault=fault,violations=[],tracking=dict(pauses=[]),stop=dict(release=t),
                 stand=changed,command=True,balance=changed,passed=changed)
    if n>=t+25:
        score["violations"].append(dict(reason="tilt",tick=t+25,limit_deg=15.,excess_deg=4.))
    return z,score


def trial(report,leg=2,axis=0,n=30):
    a,old = trace(36,leg,axis,False)
    b,new = trace(n,leg,axis,True)
    window = report.pairs.swing.physical
    row = dict(arm="H",key="AQ",release=6,restart=None,receive_leg=leg,
               writer=dict(first=8,trigger=8,mode="torque_Nm",joint=3*leg+axis),
               window=dict(original=window(a["rows"],6,None,dict(ok=False)),
                           pulse=window(b["rows"],6,None,dict(ok=True))),
               original=old,pulse=new)
    return a,b,old,new,row


@pytest.mark.parametrize("leg,axis",[(2,0),(2,1),(3,2)])
def test_any_one_motor_on_receiving_leg_can_change_and_height_is_world_bottom(report,leg,axis):
    args = trial(report,leg,axis)
    values = report.observations(*args)
    left,right,a,b = values
    assert b.torque[axis] == .18
    assert left.tilt_ms == 250 and right.tilt_ms is None
    assert a.common_peak_mm == 25. and a.common_distance_mm == 15.
    first,motion,travel,outcome = report.detail(226101,"내림",args[-1],values)
    assert "|H AQ / WQ|내림|" in first and "|10.00|30 → 계속 지지|60 → –|70 → –|30 → 30|" in first
    assert "|+10.00 → +8.00|-0.30 → -0.30|30 → 0|30 → 0|250 → –|240|30 → 0|" in motion
    assert "|15.0 → 15.0|25.0 → 25.0|300 → 240|120.0 → 15.0|120.0 → 25.0|" in travel
    assert "|body_envelope → –|미달 → 통과|" in outcome


def test_truncation_is_not_held_support_or_missing_height_imputed_as_zero(report):
    args = trial(report,n=17)
    values = report.observations(*args)
    b = values[-1]
    assert b.bottom_110_mm == pytest.approx(8.)
    assert b.low_ms is b.bottom_240_mm is None and not b.transfer.held
    args[-1]["writer"]["joint"] = 11
    with pytest.raises(ValueError,match="receiving leg motor"):
        report.observations(*args)


def test_partial_table_preserves_stage_pin_and_baseline_once(report,tmp_path,monkeypatch):
    folder = tmp_path/"v2-frozen1231"
    folder.mkdir()
    (folder/"stage.sha256").write_bytes(b"sample")
    pin = sha256(b"sample").hexdigest()
    monkeypatch.setattr(report.pairs,"frozen_jobs",lambda *_: ({},None,None))
    monkeypatch.setattr(report.original,"baseline",lambda *_:None)
    monkeypatch.setattr(report,"check_model",lambda:None)
    ok = dict(passed=True,fault="",first_violation=None,stand=True,command=True,balance=True)
    rows = {i:dict(original=ok,pulse=ok) for i in range(16)}
    monkeypatch.setattr(report,"checked",lambda *_:(rows,{}))
    text = report.report(tmp_path,pin,"inputs",["12","11"])
    assert text.count("|226101|원본|")==1 and text.count("|16/16|")==3
    assert "|226102|" not in text and "2/4묶음" in text
    with pytest.raises(ValueError,match="invalid 1231"):
        report.report(tmp_path,pin,"inputs",["11","11"])
    with pytest.raises(ValueError,match="changed input"):
        report.report(tmp_path,"0"*64,"inputs",["11"])
