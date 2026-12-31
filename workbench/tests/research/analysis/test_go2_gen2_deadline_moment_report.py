"""Synthetic multi-stop motor clocks and censored outcomes for public 1233."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_moment_report
    return go2_gen2_deadline_moment_report


def states(n=750):
    x = np.zeros((n+1,59))
    x[:,0] = np.arange(n+1)
    x[:20,56:] = [.8,0.,.8]
    x[240:450,56:] = [0.,-.35,.8]
    x[:,10:14] = [70.,80.,35.,25.]
    x[22,4:6] = [9.,8.]
    x[23,4:6] = [1.,-2.]
    x[23,17:19] = [-.2,.4]
    x[30,4] = 3.
    x[46,4] = 4.
    if n > 240:
        x[241:449,4] = 20.
        x[461:,1] = .12
    return x


def outcome(n=750, bad=None):
    complete = n == 750
    pause = dict(release=20, restart=240, first_fresh_cts=242 if n>242 else None,
                 ok=n>=240, final_hold=109, precision=dict(ok=False, final_hold=90))
    stop = dict(profile="random", release=450, complete=complete, tilt=15., excess_ticks=1,
                functional=dict(ok=complete, tail=125), strict=dict(ok=complete, tail=117))
    return dict(ticks=n, stop=stop, tracking=dict(pauses=[pause]), stand=complete,
                command=True, precise_stand=complete, balance=complete and bad is None,
                passed=complete and bad is None, observed=complete,
                first_violation=None if bad is None else dict(tick=bad, reason="tilt", excess_deg=.1),
                fault="" if complete else "body_envelope")


def plan(t, k):
    delta = np.zeros(12)
    delta[9] = -.075
    return dict(release=t, restart=240 if t==20 else None, trigger=t if k is not None else None,
                first_local=k, local_ticks=[k,k+1] if k is not None else [], torque_delta_nm=delta,
                ground_n=[1.,1.,-1.,-1.], step=[.1,-.3])


def scene(report, monkeypatch, n=750, bad=473):
    monkeypatch.setattr(report.gates,"replay",lambda x,*_: x)
    x,y = states(),states(n)
    y[23,17] = -.3
    y[23:32,10] = 5.
    y[23:33,12] = 4.
    y[23:26,13] = 0.
    y[240:,1] += .01
    y[491:,1] -= .001
    if n<750:
        y[-10:,11] = 0.
        y[-10:,13] = 5.
    old = outcome(bad=bad)
    new = outcome(n, bad if bad<=22 or n<750 else None)
    row = dict(scene="abcd", arm="H", key="WQ", original=old, pulse=new,
               writer=dict(first=22,mode="torque_Nm"), active_ticks=[20,21,22,23],
               stops=[plan(20,22),plan(450,456 if n>=457 else None)])
    return report.observed(x,y,old,new,226101,row)


def test_sample_offsets_follow_clipped_motor_write_and_exclude_restart(report,monkeypatch):
    row = scene(report,monkeypatch)
    pause,end = row["actions"]
    assert pause["direct"] and not end["direct"]
    assert pause["command"]=="WQ" and end["command"]=="DQ"
    assert pause["joint"]=="RR_hip" and pause["delta"]==-.075
    assert pause["left"]["roll"]==4. and pause["right"]["ms"]==2180
    first,second,last = pause["right"]["samples"]
    assert first==(1.,-2.,-.3,.4,(5.,80.,4.,0.))
    assert second[0]==3. and last[0]==4.
    assert pause["right"]["left"]==90 and pause["right"]["right"]==0
    assert pause["right"]["rear"]==30
    command,physical,support = report.detail("시드|감쇠|장면|",pause)
    assert "|중간 WQ|최초|0|20|2|+0.100/-0.300|" in command
    assert "|10|+1.0000 → +1.0000|-2.0000 → -2.0000|-0.2000 → -0.3000|" in physical[0]
    assert "|0 → 30|0 → 90|0 → 0|" in support
    assert "|최종 DQ|후속|" in report.detail("시드|감쇠|장면|",end)[0]
    assert "중간 거리 증가" in report.gates.losses(row)
    assert not row["stops"][-1].longer


def test_early_protection_truncates_comparison_but_preserves_terminal_loss(report,monkeypatch):
    row = scene(report,monkeypatch,n=472,bad=462)
    item = row["actions"][-1]
    assert item["right"]["ms"]==item["left"]["ms"]==160
    assert item["right"]["samples"][2] is None and item["left"]["samples"][2] is None
    assert item["ends"][1]["tail"]==(1,3)
    _,samples,after = report.detail("시드|반대|장면|",item)
    assert "|240|– → –|" in samples[-1] and after.endswith("|없음 → FR·RR|")
    assert "신규 보호" in report.gates.losses(row)
    assert "비교 불가" in report.distance_line("시드|반대|장면|",row["stops"][-1])


def test_candidate_alone_reaches_final_stop_after_failed_parent(report):
    item = report.intervention(states(100),states(),plan(450,456),22)
    assert not item["direct"] and item["left"] is item["right"] is None
    assert item["ends"][0] is None and item["ends"][1]["ms"]==2940
    _,snapshots,tail = report.detail("시드|반대|장면|",item)
    assert all("– → –" in s for s in snapshots)
    assert "|– → 2940|" in tail


def test_prior_violation_cannot_be_repaired_by_same_tick_torque(report,monkeypatch):
    row = scene(report,monkeypatch,bad=22)
    assert row["early"] and "이미 미달|22 tilt|22 tilt" in report.failures("장면|",row)
    with pytest.raises(ValueError,match="earlier failure"):
        report.prior_failure(dict(row,pulse=outcome()))


def test_clipped_command_cannot_count_as_motor_change(report,monkeypatch):
    monkeypatch.setattr(report.gates,"replay",lambda x,*_:x)
    old = outcome()
    row = dict(writer=dict(first=None),stops=[dict(plan(20,None),trigger=20),plan(450,None)],
               original=old,pulse=old,active_ticks=[20])
    assert not report.observed(states(),states(),old,old,226102,row)["actions"]
    y = states()
    y[241,4] += .01
    with pytest.raises(ValueError,match="unedited"):
        report.observed(states(),y,old,old,226102,row)
    with pytest.raises(ValueError,match="motor change"):
        report.intervention(states(),states(),dict(plan(20,22),torque_delta_nm=np.zeros(12)),22)
    with pytest.raises(ValueError,match="correction clock"):
        report.intervention(states(),states(),plan(20,44),44)


def test_report_pins_both_signs_share_one_frozen_seed_control(report,tmp_path,monkeypatch):
    folder = tmp_path/"v2-frozen1233"
    folder.mkdir()
    (folder/"stage.sha256").write_bytes(b"test")
    stage = sha256(b"test").hexdigest()
    calls = []
    monkeypatch.setattr(report.pairs,"frozen_jobs",lambda *_: ({},None,None))
    monkeypatch.setattr(report.original,"baseline",lambda _,seed: calls.append(seed))
    ok = outcome()
    samples = {i:dict(writer=dict(first=None), original=ok, pulse=ok, actions=[], early=False,
                      scene=str(i), arm="G", key=str(i), active_ticks=[], stops=[],
                      peak_deg=(14.,14.), excess_ticks=(0,0)) for i in range(16)}
    samples[0] = scene(report,monkeypatch)
    monkeypatch.setattr(report,"checked",lambda *_: ({},samples))
    text = report.report(tmp_path,stage,"inputs",["22","21"])
    assert calls==[226102] and "2/4묶음" in text and "|226101|" not in text
    for sign in ("감쇠","반대"):
        assert f"|226102|{sign}|16/16|1|0|" in text
    assert "중간 거리 증가" in text and "240|+4.0000" in text
    columns = None
    for line in text.splitlines():
        if line.startswith("|"):
            columns = columns or line.count("|")
            assert columns==line.count("|")
        else:
            columns = None
    for bad in ([], ["01"], ["21","21"]):
        with pytest.raises(ValueError,match="invalid 1233"):
            report.report(tmp_path,stage,"inputs",bad)
    with pytest.raises(ValueError,match="changed input"):
        report.report(tmp_path,"0"*64,"inputs",["11"])
