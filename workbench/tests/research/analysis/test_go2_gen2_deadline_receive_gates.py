"""Paired 1231 regression decisions before rounding or censoring."""
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def gates(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_receive_gates
    return go2_gen2_deadline_receive_gates


def outcome(value=None):
    first = None if value is None else dict(reason="tilt",excess_deg=value)
    return dict(first_violation=first,passed=first is None,stand=True,
                balance=first is None,command=True,observed=True,fault="",ticks=750)


def scene(before,after):
    return dict(original=outcome(before),pulse=outcome(after),writer=dict(first=2),stops=[])


def test_first_excess_uses_fixed_parent_cohort_and_exact_boundary(gates):
    rows = [scene(.1,.09),scene(.3,.27),scene(None,1.)]
    assert gates.medians(rows) == (2,Decimal(".2"),Decimal(".18"),True)
    rows[1]["pulse"] = outcome(.27000000001)
    assert not gates.medians(rows)[3]
    rows[1]["pulse"] = outcome()
    assert gates.medians(rows)[2] == Decimal(".045")
    rows[1]["pulse"] = dict(outcome(.4),first_violation=dict(reason="tracking"))
    assert gates.medians(rows) == (2,Decimal(".2"),None,False)
    assert gates.medians([scene(None,None)]) == (0,None,None,False)


def scores(n,strict=True):
    complete = n==750
    pause = dict(release=20,restart=240,first_fresh_cts=240 if n>240 else None,ok=n>=240,
                 final_hold=117,precision=dict(ok=n>=240 and strict,final_hold=105 if strict else 95))
    stop = dict(profile="random",release=450,complete=complete,
                functional=dict(ok=complete,tail=138),strict=dict(ok=complete,tail=118))
    return dict(ticks=n,stop=stop,tracking=dict(pauses=[pause]))


def test_completed_windows_exclude_restart_motion_and_preserve_small_regression(gates):
    a = np.zeros((751,59))
    a[21:241,1] = .120
    a[241:451,1] = 3.
    a[451:,1] = 3.25
    b = a.copy()
    b[240,1] += 1.e-9  # indistinguishable in a 0.1 mm table
    b[451,1] = 3.51
    pause,final = gates.stops(a,b,scores(750),scores(750,False))
    assert pause.comparable and pause.longer and pause.before.distance==.12
    assert pause.after.functional and not pause.after.precise and pause.after.strict_hold==95
    assert final.comparable and not final.longer and final.before.distance==.25
    assert final.common_peak_delta == pytest.approx(.26)
    row = dict(scene(.2,.1),stops=[pause,final])
    assert gates.losses(row) == ["중간 거리 증가"]
    assert "|충족|충족|1/2|0|1|1|" in gates.summary("시드|보정|",[row])


def test_early_protection_is_not_shorter_braking_or_a_successful_final_stop(gates):
    a = np.zeros((751,59))
    b = np.zeros((91,59))
    a[21:241,1] = np.linspace(0.,.220,220)
    b[90,1] = .120
    pause,final = gates.stops(a,b,scores(750),scores(90))
    assert not pause.comparable and not pause.longer and pause.common_delta>0.
    assert final.after.ticks==0 and final.common_delta is final.after.distance is None
    assert "비교 불가" in gates.stop_lines("장면|",pause)[1]
    assert "미도달" in gates.stop_lines("장면|",final)[0]
    row = dict(scene(None,.2),stops=[pause,final])
    row["pulse"].update(fault="body_envelope",ticks=90,stand=False,command=False,observed=False)
    assert {"종합","신규 보호","재출발 소실","기능","명령","균형"} <= set(gates.losses(row))


def test_count_regressions_per_scene_even_when_totals_are_unchanged(gates):
    a = scene(None,.3)
    b = scene(.3,None)
    assert "종합" in gates.losses(a) and not gates.losses(b)
    assert gates.summary("시드|보정|",[a,b]).startswith("|시드|보정|1|1|1|")
    row = scene(.2,.1)
    row["original"].update(fault="body_envelope",ticks=240)
    row["pulse"].update(fault="body_envelope",ticks=237)
    assert gates.losses(row) == ["보호 앞당김"]


def test_mismatched_motion_score_fails_even_when_pass_flag_matches(gates,monkeypatch):
    monkeypatch.setattr(gates.receive.pairs.swing,"check_archive",lambda *_:{})
    monkeypatch.setattr(gates,"score",lambda *_:dict(passed=False,precise_stand=True))
    with pytest.raises(ValueError,match="score replay mismatch"):
        gates.replay({},dict(passed=False,precise_stand=False),226101)


def test_invalid_selection_or_changed_stage_is_rejected_before_reading_results(gates,tmp_path):
    path = tmp_path/"v2-frozen1231"
    path.mkdir()
    (path/"stage.sha256").write_bytes(b"sample")
    pin = sha256(b"sample").hexdigest()
    for suffixes in ([],["10"],["11","11"]):
        with pytest.raises(ValueError,match="invalid 1231"):
            gates.report(tmp_path,pin,"inputs",suffixes)
    with pytest.raises(ValueError,match="changed input"):
        gates.report(tmp_path,"0"*64,"inputs",["11"])
