"""A restart intervention must never replace a failed preselected pilot."""
from copy import deepcopy
import json

import pytest

from workbench.research.analysis import go2_teacher96_handoff_compare as compare


def _sample(passed):
    fault = None if passed else dict(reason="functional_stand", tick=761)
    return dict(passed=passed, observed=True, balance=True, stand=passed, precise_stand=passed,
                command=True, first_violation=fault, violations=[] if passed else [fault],
                preexisting_violations=[], recovery_ticks=0, roll_deg=1., pitch_deg=4.,
                functional=dict(tail=130 if passed else 74), strict=dict(tail=115 if passed else 48),
                tracking=dict(max_error_pp=14., windows=[dict(active_pct=dict(vx=86., wz=95.))]),
                stops=[dict(stop_peak_mm=122., stance_center_mm=14.)])


def _record(rank, parent, result, *, begin=616, end=688, event="final_stop"):
    p = _sample(parent)
    t = dict(_sample(result), status="compared", prefix_equal=True, replay_equal=True,
             active_updates=6, motor=dict(first=begin), solver=dict(queries=2))
    t["archive_result"] = t["local_result"] = compare.scorer._label(p, t)
    return dict(rank=rank, status="compared", source_sha256=f"{rank:064x}", tick=640, event=event,
                begin=begin, end_exclusive=end, archive=p,
                P=dict(p, prefix_equal=True, changed_from_original=[]), high=t, low=deepcopy(t))


def _save(folder, study, rows):
    directory = folder / study
    directory.mkdir(parents=True)
    report = dict(study="live" if study == "live" else "transition_diagnostic",
                  inventory_sha256=compare.scorer.INVENTORY, gates=compare.scorer.gates.VERSION,
                  train=False, promote=False, teacher_certified=False, records=rows)
    raw = json.dumps(report).encode()
    (directory / "report.json").write_bytes(raw)
    return compare.scorer.digest(raw)


def test_restart_success_never_substitutes_for_mid_stop(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    earlier = [_record(k, k == 7, k == 24) for k in compare.scorer.PILOT]
    earlier[-2] = _record(36, False, False, begin=156, end=229, event="first_stop")
    edges = [_record(k, False, k == 24, begin=392, end=587, event="transition_diagnostic")
             for k in compare.RESTARTS]
    monkeypatch.setitem(compare.FROZEN, "live", _save(old, "live", earlier))
    monkeypatch.setitem(compare.FROZEN, "transition", _save(old, "transition", edges))
    _save(new, "live", [_record(7, True, True), earlier[-2]])
    _save(new, "transition", [edges[0], _record(36, False, True, begin=392, end=587,
                                                       event="transition_diagnostic")])
    report = compare.compare(old, new)
    live = report["live"]["high"]["summary"]
    restart = report["transition"]["high"]["summary"]
    assert live["compared"] == 2 and not live["complete"]
    assert live["parent"]["passed"] == live["after"]["passed"] == 1
    assert live["vs_before"]["recovered"] == [7]
    assert live["vs_parent"]["recovered"] == []
    assert live["vs_parent"]["unresolved"] == [36]
    assert live["vs_parent"]["all_successes_preserved"] is None
    assert restart["complete"] and restart["vs_before"]["recovered"] == [36]
    assert len(list(compare._flat(report))) == 28
    assert "740 → 1300" in "\n".join(compare._markdown(report))


def test_restart_only_collection_never_reports_zero_pilot_passes(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    pilot = [_record(k, k == 7, k == 24) for k in compare.scorer.PILOT]
    restarts = [_record(k, False, k == 24, begin=392, end=587, event="transition_diagnostic")
                for k in compare.RESTARTS]
    monkeypatch.setitem(compare.FROZEN, "live", _save(old, "live", pilot))
    monkeypatch.setitem(compare.FROZEN, "transition", _save(old, "transition", restarts))
    _save(new, "transition", restarts)
    report = compare.compare(old, new)
    assert report["live"]["after_sha256"] is None
    for mode in compare.MODES:
        pilot_summary = report["live"][mode]["summary"]
        assert not pilot_summary["complete"] and pilot_summary["compared"] == 0
        assert pilot_summary["vs_parent"]["all_successes_preserved"] is None
        assert report["transition"][mode]["summary"]["compared"] == 2
    assert all(r["status"] == "missing" for r in compare._flat(report) if r["study"] == "live")
    assert "재생까지 검증된 주행이 아직 없다." in "\n".join(compare._markdown(report))


def test_zero_effect_retains_original_and_distinguishes_active_recovery():
    old = _record(7, True, False)
    unchanged = _record(7, True, True)
    branch = unchanged["high"]
    branch.update(motor=dict(first=None), active_updates=0,
                  local_result="no_effect", archive_result="no_effect")
    row = compare._pair(old, unchanged, "high")
    summary = compare._summary([row])
    assert summary["after"]["passed"] == 1
    assert summary["unchanged_motor"] == [7]
    assert summary["vs_parent"]["retained"] == [7]
    assert summary["vs_parent"]["recovered"] == []
    assert summary["vs_before"]["recovered_without_motor_change"] == [7]
    assert row["after"]["queries"] == 2
    branch["functional"]["tail"] += 1
    with pytest.raises(ValueError, match="physical metrics"):
        compare._pair(old, unchanged, "high")


def test_equal_pass_count_can_hide_regression():
    lost = _record(7, True, False)
    recovered = _record(24, False, True)
    rows = [compare._pair(r, r, "high") for r in (lost, recovered)]
    s = compare._summary(rows)
    assert s["complete"] and s["vs_parent"]["net"] == 0
    assert s["vs_parent"]["all_successes_preserved"] is False
    assert s["vs_parent"]["lost"] == [7] and s["vs_parent"]["recovered"] == [24]
    assert s["vs_before"]["all_successes_preserved"] is True


def test_independent_budgets_and_incomplete_rows():
    old = _record(7, True, False)
    trial = _record(7, True, True)
    trial["status"] = "partial"
    del trial["low"]
    assert compare._pair(old, trial, "high")["after"]["passed"]
    assert compare._pair(old, trial, "low")["status"] == "missing"
    assert compare._pair(old, dict(trial, status="drift"), "high")["after"] is None


@pytest.mark.parametrize("override", [{"begin": 392}, {"end_exclusive": 587},
                                       {"source_sha256": "f"*64}, {"event": "transition_diagnostic"}])
def test_mismatched_source_or_clock(override):
    old = _record(7, True, False)
    with pytest.raises(ValueError, match="different source"):
        compare._pair(old, dict(old, **override), "high")


def test_unverified_branch_cannot_be_recovered():
    old = _record(7, True, False)
    trial = _record(7, True, True)
    trial["high"]["replay_equal"] = False
    with pytest.raises(ValueError, match="unverified"):
        compare._pair(old, trial, "high")
    trial["P"]["changed_from_original"] = ["trajectory"]
    with pytest.raises(ValueError, match="parent"):
        compare._pair(old, trial, "high")


def test_duplicate_rank_and_changed_reference_fail_closed(tmp_path):
    r = _record(7, True, False)
    _save(tmp_path, "live", [r, r])
    with pytest.raises(ValueError, match="duplicate"):
        compare._read(tmp_path, "live")
    with pytest.raises(ValueError, match="changed input"):
        compare._read(tmp_path, "live", frozen=True)
