"""Compare paired measurements using a synthetic two-link trace with a carried mass."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_compress_report
    return go2_gen2_deadline_compress_report


def trace(n=41):
    t = 6
    x = np.zeros((n+1,59))
    x[:,0] = np.arange(n+1)
    x[:,3] = .33
    x[:,10:14] = [8.,10.,12.,15.]
    x[t,4:6] = [3.,-9.]
    x[t+1,4:6] = [1.,-3.]
    x[t+2:t+4,12:14] = 5.
    x[t+5:t+8,12:14] = 4.
    if n >= t+8:
        x[t+8,3] += .010
        x[t+8,12] = 5.001
    if n >= t+24:
        x[t+24,3] += .022
    if n >= t+26:
        x[t+26,5] = -16.
    if n >= t+27:
        x[t+27,4] = 21.
    w = np.zeros((n,19))
    w[t+24:,1] = 1
    f = np.zeros((n,52))
    f[t-1,:3] = [.8,0.,.8]
    reaction = np.zeros((n,4,3))
    reaction[:,:,2] = x[1:,10:14]
    held = np.zeros((n+1,28))
    held[:,14:17] = x[:,1:4]
    held[:,17:20] = [0.,0.,.60]
    if n >= t+8:
        held[t+8,19] += .030
    held[:,[20,24]] = 1.
    z = dict(rows=x, write=w, fault="", robust_feedback=f, gen2_reaction=reaction,
             held_ticks=x[:,0], held_centers=np.zeros((2,3)), held_samples=held,
             links=np.array(["base","cargo"]), g2_mass=np.array([3.,1.]))
    score = dict(ticks=n, fault="", violations=[])
    if n >= t+26:
        score["violations"] = [dict(reason="tracking",tick=t+1),
                               dict(reason="tilt",tick=t+26,limit_deg=15.,excess_deg=1.)]
    return z,score


def test_reaction_follows_changed_motor_and_common_peak_does_not_extend_to_later_tilt(report):
    z,score = trace()
    # State 7 (= k) still has four loaded legs. The two changed reactions
    # follow k and both end on the inclusive 5 N threshold for the hinds.
    r = report.measure(z,score,6,7,39,31)
    assert r.command=="WQ" and r.force_n==(28.,28.)
    assert r.rear_ms==30 and r.pitch_deg==3.
    assert r.com_mm==pytest.approx(15.) and r.body_mm==pytest.approx(22.)
    assert r.roll_peak==1. and r.pitch_peak==3.
    assert r.position_ms==240 and r.tilt_ms==260 and r.end_ms==330


def test_stop_ends_before_restart_write_and_ignores_later_tilt(report):
    z,score = trace()
    z["robust_feedback"][30:,:3] = [.8,0.,0.]
    r = report.measure(z,score,6,7,30,30)
    assert r.position_ms is r.tilt_ms is None
    assert r.body_mm==pytest.approx(22.) and r.end_ms==240
    with pytest.raises(ValueError,match="zero request"):
        report.measure(z,score,6,7,31,31)


def test_early_termination_does_not_fill_missing_times(report):
    z,score = trace(13)
    r = report.measure(z,score,6,7,13,8)
    assert r.force_n==(28.,) and r.end_ms==70
    assert r.position_ms is r.tilt_ms is r.com_mm is r.body_mm is r.rear_ms is r.pitch_deg is None


def test_invalid_reaction_or_tilt_event_cannot_be_scored(report):
    z,score = trace()
    score["violations"][-1]["excess_deg"] = .2
    with pytest.raises(ValueError,match="measured tilt"):
        report.measure(z,score,6,7,39,31)
    z["gen2_reaction"] = np.roll(z["gen2_reaction"],1,axis=0)
    with pytest.raises(ValueError,match="reaction"):
        report.measure(z,score,6,7,39,31)


def test_same_time_peaks_on_unequal_stop_lengths_preserve_failed_arm(report):
    a,old = trace()
    b,new = trace(31)
    b["fault"] = new["fault"] = "body_envelope"
    b["rows"][8,10] -= .25
    b["gen2_reaction"][7,0,2] -= .25
    b["rows"][9,10] += .75
    b["gen2_reaction"][8,0,2] += .75
    b["rows"][30,4] = -8.
    window = dict(complete=True, longest_low_ticks=3, pitch_peak_deg=3.)
    row = dict(release=6, restart=None, arm="H", key="AQ", writer=dict(first=7,trigger=6),
               original=dict(fault="",passed=False), pulse=dict(fault="body_envelope",passed=False),
               window=dict(original=dict(window,end_tick=41),pulse=dict(window,end_tick=31)))
    values = report.observations(a,b,old,new,row)
    early,late = report.detail(226101,"굽힘",row,values)
    assert "|H AQ / WQ|굽힘|0 / 10|-0.250 / +0.750|" in early
    assert "|350 → 250|250|1.000 → 8.000|3.000 → 3.000|" in late
    assert "|260 → –|– → body_envelope|미달 → 미달|" in late
    row["window"]["original"]["longest_low_ticks"] = 4
    with pytest.raises(ValueError,match="240 ms"):
        report.observations(a,b,old,new,row)


def test_partial_reports_never_count_a_seed_twice(report,tmp_path,monkeypatch):
    src = tmp_path/"v2-frozen1218"
    src.mkdir()
    (src/"stage.sha256").write_bytes(b"clock")
    pin = sha256(b"clock").hexdigest()
    monkeypatch.setattr(report.pairs,"frozen_jobs",lambda *_: ({},None,None))
    monkeypatch.setattr(report.original,"baseline",lambda *_:None)
    ok = dict(passed=True, fault="", first_violation=None, stand=True, command=True, balance=True)
    rows = {i:dict(original=ok,pulse=ok) for i in range(16)}
    monkeypatch.setattr(report,"checked",lambda *_:(rows,{}))
    text = report.report(tmp_path,pin,"inputs",["12","11"])
    assert text.count("|226101|원본|")==1 and text.count("|16/16|")==3
    assert "|226102|" not in text and "2/4묶음" in text
    with pytest.raises(ValueError,match="invalid 1218"):
        report.report(tmp_path,pin,"inputs",["11","11"])
    with pytest.raises(ValueError,match="changed input"):
        report.report(tmp_path,"0"*64,"inputs",["11"])
