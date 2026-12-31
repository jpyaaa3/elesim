"""Synthetic 100 Hz and 50 Hz onset clocks, physical reactions and early protection."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_onset_report
    return go2_gen2_deadline_onset_report


def requests(report,n=36):
    # At k=8, the last CTS sample is 1.0 but the physical clock already reached .75.
    log = np.zeros((36,10))
    log[::2,2] = 1.
    log[:,0] = np.arange(36)
    log[4:14,4] = [1.,1.,1.,.75,.50,.45,.4,.35,.3,.18]
    log[4:14,7] = [1.,1.,1.,.75,.60,.49,.4,.31,.2,.18]
    log[:,6] = -.5*log[:,4]
    log[:,9] = -.5*log[:,7]
    return dict(release=6,trigger=8,restart=None,command=report.pairs.commands(log[:n],6,8),
                command100=report.pairs.commands100(log[:n],6,8))


def test_first_drop_uses_prior_cts_sample_and_both_command_integrals(report):
    stop = requests(report)
    drop = report.command_drop(stop)
    np.testing.assert_allclose(drop,[[.5,0.,.25],[.4,0.,.2]])
    assert np.allclose(stop["command100"]["sum_change"],0.)
    assert np.allclose(stop["command"]["sum_change"],0.)
    stop["command100"]["sum_change"][2] = -.02
    with pytest.raises(ValueError,match="command sum"):
        report.command_drop(stop)


def test_cannot_attribute_late_change_to_an_earlier_update(report):
    stop = requests(report)
    stop["trigger"] = 10
    with pytest.raises(ValueError,match="before onset"):
        report.command_drop(stop)
    stop["trigger"] = 9
    with pytest.raises(ValueError,match="missing onset"):
        report.command_drop(stop)


def trace(n,changed):
    x = np.zeros((n+1,59))
    x[:,0] = np.arange(n+1)
    x[:,3] = .3
    x[:,10:14] = [70.,0.,0.,30.]
    x[9:11,12:14] = 5.
    if changed:
        x[9,13] = 7.
    x[9,1] = .02
    x[10:,1] = .01
    x[31:,1] = .12
    x[31:,4] = 19.
    w = np.zeros((n,19))
    w[8,-6:] = [1.,2.,3.,4.,5.,6.]
    w[8,-1] += .12 if changed else 0.
    feedback = np.zeros((n,52))
    feedback[5,:3] = [.8,0.,-.8]
    f = np.zeros((n,4,3))
    f[:,:,2] = x[1:,10:14]
    # One rigid link at rest has zero centroidal angular momentum.
    held = np.zeros((n+1,21))
    held[:,14:17] = x[:,1:4]
    held[:,17] = 1.
    fault = "body_envelope" if changed else ""
    z = dict(rows=x,write=w,fault=fault,gen2_reaction=f,robust_feedback=feedback,
             g2_mass=np.array([1.]),held_ticks=x[:,0],held_samples=held,
             held_centers=np.zeros((1,3)),held_tensors=np.eye(3)[None],held_live=np.eye(3)[None],
             links=np.array(["base"]),g2_wrench="[]",g2_applied=np.array([]),domain_force=np.array([]))
    score = dict(ticks=n,fault=fault,violations=[],tracking=dict(pauses=[]),stop=dict(release=6),
                 stand=not changed,command=True,passed=False)
    if n>=31:
        score["violations"].append(dict(reason="tilt",tick=31,limit_deg=15.,excess_deg=4.))
    return z,score


def trial(report,n=30):
    a,old = trace(36,False)
    b,new = trace(n,True)
    stop = requests(report,n)
    stop["original"] = report.pairs.physical(a["rows"],6,None,dict(ok=True))
    stop["ramp"] = report.pairs.physical(b["rows"],6,None,dict(ok=False))
    row = dict(arm="H",key="AQ",writer=dict(first=8,trigger=8),original=old,ramp=new,stops=[stop])
    return row,report.observations(a,b,old,new,row)


def test_motor_order_and_post_write_reactions_use_a_common_end(report):
    row,sample = trial(report)
    _,_,a,b = sample
    assert a.torque == (1.,2.,3.,4.,5.,6.) and b.torque[-1] == 6.12
    assert a.loads == (5.,5.) and b.loads == (5.,7.)
    assert a.peak_mm == b.peak_mm == 20. and a.distance_mm == b.distance_mm == 10.
    commands,motors,motion,outcome = report.detail(226101,row,sample)
    assert "|H AQ / WE|20|0.50000 → 0.40000|0.25000 → 0.20000|" in commands
    assert "+6.000 → +6.120|5.00 → 5.00|5.00 → 7.00|" in motors
    assert "|20 → 10|20 → 10|+0.0000 → +0.0000|250 → –|240|" in motion
    assert "|300 → 240|120.0 → 10.0|120.0 → 20.0|" in outcome
    assert "|– → body_envelope|미달 → 미달|" in outcome


def test_missing_240ms_observation_does_not_become_a_zero(report):
    row,sample = trial(report,n=13)
    commands,_,motion,_ = report.detail(226101,row,sample)
    assert commands.endswith("|–|–|–|–|")
    assert "|20 → –|20 → –|+0.0000 → –|" in motion


def test_partial_report_lists_all_noninterventions_and_preserves_input_pins(report,tmp_path,monkeypatch):
    src = tmp_path/"v2-frozen1227"
    src.mkdir()
    (src/"stage.sha256").write_bytes(b"sample")
    pin = sha256(b"sample").hexdigest()
    monkeypatch.setattr(report.pairs,"frozen_jobs",lambda *_: ({},None,None))
    monkeypatch.setattr(report.original,"baseline",lambda *_:None)
    ok = dict(passed=True,fault="",first_violation=None,stand=True,command=True,balance=True)
    rows = {i:dict(arm="G" if i<8 else "H",key=str(i),original=ok,ramp=ok,writer=dict(first=None))
            for i in range(16)}
    monkeypatch.setattr(report,"checked",lambda *_:(rows,{}))
    text = report.report(tmp_path,pin,"inputs",["21"])
    assert "|226102|원본|16/16|" in text and "|226101|" not in text
    assert "1/2묶음" in text and "|0|0|16|" in text
    assert "|226102|G|8|0, 1, 2, 3, 4, 5, 6, 7|" in text
    for bad in ([],["12"],["11","11"]):
        with pytest.raises(ValueError,match="invalid 1227"):
            report.report(tmp_path,pin,"inputs",bad)
    with pytest.raises(ValueError,match="changed input"):
        report.report(tmp_path,"0"*64,"inputs",["11"])
