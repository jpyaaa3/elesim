"""Synthetic paired stops for the public 1232 choice and writer clocks."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_pick_report
    return go2_gen2_deadline_pick_report


def log(n=750):
    x = np.zeros((n+1, 59))
    x[:, 0] = np.arange(n+1)
    x[:, 10:14] = [105., 37., 53., 8.]
    x[:481, 17] = -3.
    x[481, 17] = -.5
    x[481:485, 10] = 5.
    x[481:487, 13] = 0.
    x[489:491, 13] = 5.
    x[498:, 4] = 20.
    f = np.zeros((n, 52))
    f[449, :3] = [0., .35, .8]
    held = np.zeros((n+181, 42))
    held[:, 26::4] = 1.
    held[661:, 17] = .002
    return dict(rows=x, robust_feedback=f, held_samples=held, held_ticks=np.arange(-180,n+1),
                links=np.array(["FL_foot", "FR_foot", "RL_foot", "RR_foot"]))


def event(tick):
    return dict(tick=tick, reason="tilt", excess_deg=.173)


def trial(tick=490, n=750):
    complete = n == 750
    pause = dict(release=20, restart=240, first_fresh_cts=241, ok=True, final_hold=110,
                 precision=dict(ok=False, final_hold=90))
    stop = dict(profile="random", release=450, complete=complete, tilt=15., excess_ticks=3,
                functional=dict(ok=complete, tail=128), strict=dict(ok=complete, tail=103))
    return dict(ticks=n, stop=stop, tracking=dict(pauses=[pause]), stand=complete,
                command=True, precise_stand=complete, balance=tick is None,
                passed=tick is None and complete, observed=complete,
                first_violation=event(tick) if tick is not None else None,
                fault="" if complete else "body_envelope")


def study(report, monkeypatch, tick=490, n=750):
    a, b = log(), log(n)
    b["rows"][481, 17] = .8
    b["rows"][481:, 13] = 53.
    b["rows"][481:, 1] = .001
    old, new = trial(tick), trial(tick if tick <= 480 or n < 750 else None, n)
    row = dict(writer=dict(trigger=477, first=480), stops=[dict(release=450, restart=None)],
               picks=[dict(release=450, tick=477, original_leg=0, replacement_leg=1,
                           done=1, old_margin_m=-.075, new_margin_m=.024)],
               original=old, pulse=new, key="DE", arm="H", scene="abcd")
    monkeypatch.setattr(report.gates, "replay", lambda z, *_: z["rows"])
    return report.observed(a,b,old,new,226101,row)


def test_response_uses_pre_write_load_and_post_write_body_state(report, monkeypatch):
    row = study(report, monkeypatch)
    duration, old, new = row["response"]
    assert duration == 170 and old["wx"] == -.5 and old["peak_wx"] == .5
    assert old["roll"] == 0. and old["next_n"] == 0. and new["next_n"] == 53.
    assert old["drops"] == 2 and new["drops"] == 0
    assert old["low_ms"] == 60 and old["both_ms"] == 40
    assert old["travel"] == pytest.approx(2.)
    choice, response = report.choice_lines(226101, row)
    assert "|H DE / 최종 AQ|1|2|FL → FR|270|300|tilt +400|미달 전|" in choice
    assert choice.endswith("|RR 8.0|8.0 → 8.0|8.0|")
    assert "|170|-0.500 → +0.800|" in response
    assert "최종 거리 증가" in report.gates.losses(row)
    assert "|증가|0.000 → 1.000|" in report.distance_line("장면|",row["stops"][-1])


def test_rolling_motion_excludes_unloaded_and_initial_contact_intervals(report):
    z = log()
    # The moving FR toe loses its load before the step. The old RR toe
    # recontacts one tick later. Neither event is a loaded sliding interval.
    z["rows"][480, 11] = 5.
    z["held_samples"][667:, 23] = .12
    assert report.loaded_motion(z, z["rows"], 480, 497) == pytest.approx(0.)
    z["held_ticks"][666] = 1000
    with pytest.raises(ValueError, match="foot clock"):
        report.loaded_motion(z, z["rows"], 480, 497)


@pytest.mark.parametrize("tick", [410, 480])
def test_pre_writer_failure_cannot_be_rescued_even_on_same_tick(report, monkeypatch, tick):
    row = study(report, monkeypatch, tick)
    assert row["early"] and "이미 미달" in report.choice_lines(226102, row)[0]
    row["pulse"] = trial(None)
    with pytest.raises(ValueError, match="earlier failure"):
        report.prior_failure(row)


def test_protection_censors_the_common_window_and_full_distance(report, monkeypatch):
    row = study(report, monkeypatch, tick=482, n=483)
    assert row["response"][0] == 30
    assert row["response"][1]["low_ms"] == 30
    assert "신규 보호" in report.gates.losses(row)
    assert "|비교 불가|–|–|33|+1|" in report.distance_line("장면|", row["stops"][-1])


def test_unchanged_commands_require_same_physics(report, monkeypatch):
    monkeypatch.setattr(report.gates, "replay", lambda z, *_: z["rows"])
    old, new = trial(None), trial(None)
    a, b = log(), log()
    row = dict(writer=dict(trigger=None, first=None), original=old, pulse=new, picks=[])
    assert report.observed(a,b,old,new,226101,row)["response"] is None
    b["rows"][700, 4] = .001
    with pytest.raises(ValueError, match="unedited"):
        report.observed(a,b,old,new,226101,row)


def test_partial_pinned_report_and_paired_losses(report, tmp_path, monkeypatch):
    folder = tmp_path/"v2-frozen1232"
    folder.mkdir()
    (folder/"stage.sha256").write_bytes(b"test")
    stage = sha256(b"test").hexdigest()
    monkeypatch.setattr(report.pairs, "frozen_jobs", lambda *_: ({},None,None))
    monkeypatch.setattr(report.original, "baseline", lambda *_: None)
    monkeypatch.setattr(report, "check_model", lambda: None)
    ok = trial(None)
    samples = {i:dict(writer=dict(first=None), original=ok, pulse=ok, picks=[], early=False,
                      scene=str(i), arm="G", key=str(i), stops=[], peak_deg=(12.,12.), excess_ticks=(0,0))
               for i in range(16)}
    samples[0] = study(report, monkeypatch)
    samples[1] = study(report, monkeypatch, tick=410)
    monkeypatch.setattr(report, "checked", lambda *_: ({},samples))
    text = report.report(tmp_path,stage,"inputs",["21"])
    assert "1/2묶음" in text and "|226101|" not in text
    assert "|226102|발 변경|15/16|1|0|" in text and "|2|2|1|14|" in text
    assert "최종 거리 증가" in text and "이미 미달" in text
    columns = None
    for line in text.splitlines():
        if line.startswith("|"):
            columns = columns or line.count("|")
            assert columns == line.count("|")
        else:
            columns = None
    for bad in ([], ["12"], ["21", "21"]):
        with pytest.raises(ValueError, match="invalid 1232"):
            report.report(tmp_path,stage,"inputs",bad)
    with pytest.raises(ValueError, match="changed input"):
        report.report(tmp_path,"0"*64,"inputs",["11"])
