"""Synthetic checks for the first hind-calf torque write and the ensuing support."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_retention_report
    return go2_gen2_deadline_retention_report


@pytest.mark.parametrize("leg,opposite", [(2,[0,3]), (3,[1,2])])
def test_both_diagonal_feet_must_load_twice_after_the_change(report,leg,opposite):
    loads = np.zeros((15,4))
    loads[:10,leg] = 15.
    loads[10,leg] = 5.
    loads[:10,opposite] = 6.   # k=8 is the pre-write sample
    loads[10,opposite] = [5.,12.]
    loads[11,opposite] = [12.,5.]
    loads[12:,opposite] = 5.001
    assert report.handoff(loads,leg,6,8,9) == (None,None)
    assert report.handoff(loads,leg,6,8,12) == (40,None)
    assert report.handoff(loads,leg,6,8,14) == (40,70)
    loads[8,leg] = 5.
    with pytest.raises(ValueError,match="invalid support"):
        report.handoff(loads,leg,6,8,14)


def test_handoff_clock_stops_at_240_ms_even_during_a_longer_stop(report):
    loads = np.zeros((42,4))
    loads[:31,3] = 10.
    loads[30:,1:3] = 10.
    assert report.handoff(loads,3,6,8,41) == (None,None)
    loads[29,1:3] = 10.
    loads[30,3] = 5.
    assert report.handoff(loads,3,6,8,41) == (240,240)


def trace(n, changed):
    t,k = 6,8
    x = np.zeros((n+1,59))
    x[:,0] = np.arange(n+1)
    x[:,3] = .3
    x[:,10:14] = [65.,0.,0.,30.]
    x[k+1:k+4,13] = 5.
    if changed:
        x[k+1,13] += 2.
    x[k+4:,11:13] = 15.
    x[k+1,1] = .02
    x[t+25:,1] = .15
    x[t+25:,4] = 19.
    x[k+2:k+3,5] = -3.
    w = np.zeros((n,19))
    w[k,-1] = 4.18 if changed else 4.
    w[t+24:,1] = 1.
    feedback = np.zeros((n,52))
    feedback[t-1,:3] = [.8,0.,.8]
    reaction = np.zeros((n,4,3))
    reaction[:,:,2] = x[1:,10:14]
    # One rigid body of unit pitch inertia, rotating at 1 rad/s.
    held = np.zeros((n+1,21))
    held[:,14:17] = x[:,1:4]
    held[:,17] = np.cos(.005*x[:,0])
    held[:,19] = np.sin(.005*x[:,0])
    fault = "body_envelope" if changed else ""
    z = dict(rows=x,write=w,fault=fault,gen2_reaction=reaction,robust_feedback=feedback,
             g2_mass=np.array([1.]),held_ticks=x[:,0],held_samples=held,
             held_centers=np.zeros((1,3)),held_tensors=np.eye(3)[None],held_live=np.eye(3)[None],
             links=np.array(["base"]),g2_wrench="[]",g2_applied=np.array([]),domain_force=np.array([]))
    score = dict(ticks=n, fault=fault, violations=[], tracking=dict(pauses=[]), stop=dict(release=t),
                 stand=not changed,command=True,passed=False)
    if n >= t+25:
        score["violations"].append(dict(reason="tilt",tick=t+25,limit_deg=15.,excess_deg=4.))
    return z,score


def compare(report,n):
    a,older = trace(36,False)
    b,newer = trace(n,True)
    def window(z):
        return report.pairs.swing.physical(z["rows"],6,None,dict(ok=not z["fault"]))
    row = dict(arm="H", key="AQ", release=6, restart=None, support_leg=3,
               writer=dict(first=8, trigger=8, mode="torque_Nm",joint=11),
               original=older, pulse=newer,window=dict(original=window(a),pulse=window(b)))
    return row,report.observations(a,b,older,newer,row)


def test_common_motion_censors_later_peaks_without_erasing_actual_fault_or_tilt(report):
    row,values = compare(report,30)
    left,right,a,b = values
    assert left.roll_peak == right.roll_peak == 0.
    assert left.tilt_ms == 250 and right.tilt_ms is None
    assert a.common_rear_ms == 30 and b.common_rear_ms == 20
    assert a.peak_xy_mm == 20. and a.path_mm == 40.
    assert b.momentum == pytest.approx(1.)
    first,motion,outcome = report.detail(226101,"신전",row,values)
    assert "|RR / FR·RL|20|30.00|+4.000 → +4.180|+0.180|+2.000 / +0.000|30 → 40|70 → 70|" in first
    assert "|30 → 20|+1.0000 → +1.0000|240|30 → 20|" in motion
    assert "|300 → 240|240 → –|250 → –|통과 → 미달|해당 없음 → 해당 없음|" in outcome
    assert "|– → body_envelope|미달 → 미달|" in outcome


def test_early_termination_does_not_fabricate_momentum_or_contact(report):
    row,values = compare(report,9)
    _,right,_,b = values
    assert right.rear_ms is b.momentum is b.loss_ms is b.transfer_ms is None
    assert b.force_n == (7.,)
    assert "|+2.000 / –|30 → –|70 → –|" in report.detail(226101,"신전",row,values)[0]


def test_restart_follows_actual_dispatch_before_last_stop(report):
    pause = dict(release=6,restart=36,first_fresh_cts=None)
    score = dict(ticks=46,tracking=dict(pauses=[pause]),stop=dict(release=42))
    d = np.zeros((46,6))
    d[:,0] = np.arange(46)
    d[36,1:3] = [-1,0]  # held, not fresh
    d[42,1:3] = [-1,1]  # too late
    z = dict(gen2_dispatch=d)
    assert report.restart(z,score,6,36) == "미전송"
    d[38,1:3] = [-1,1]
    with pytest.raises(ValueError,match="fresh CTS"):
        report.restart(z,score,6,36)
    pause["first_fresh_cts"] = 38
    assert report.restart(z,score,6,36) == "20ms"
    pause["first_fresh_cts"] = None
    score["ticks"] = 36
    assert report.restart(dict(gen2_dispatch=d[:36]),score,6,36) == "요청 전 종료"


def test_partial_report_uses_only_requested_signs_and_one_baseline(report,tmp_path,monkeypatch):
    folder = tmp_path/"v2-frozen1225"
    folder.mkdir()
    (folder/"stage.sha256").write_bytes(b"clock")
    pin = sha256(b"clock").hexdigest()
    monkeypatch.setattr(report.pairs,"frozen_jobs",lambda *_: ({},None,None))
    monkeypatch.setattr(report.original,"baseline",lambda *_:None)
    ok = dict(passed=True,fault="",first_violation=None,stand=True,command=True,balance=True)
    rows = {i:dict(original=ok,pulse=ok) for i in range(16)}
    monkeypatch.setattr(report,"checked",lambda *_:(rows,{}))
    text = report.report(tmp_path,pin,"inputs",["22","21"])
    assert text.count("|226102|원본|")==1 and text.count("|16/16|")==3
    assert "|226101|" not in text and "2/4묶음" in text
    with pytest.raises(ValueError,match="invalid 1225"):
        report.report(tmp_path,pin,"inputs",["11","11"])
    with pytest.raises(ValueError,match="changed input"):
        report.report(tmp_path,"0"*64,"inputs",["11"])
