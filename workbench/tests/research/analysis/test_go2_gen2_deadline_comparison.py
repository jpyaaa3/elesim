"""Synthetic public comparison receipts. No policies or simulator are needed."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from workbench.research.analysis import go2_gen2_deadline_comparison as c


def _row(scene):
    group = "pulse" if scene < 8 else "restart"
    return dict(key=str(scene % 8), group=group, scene=str(scene), passed=True, command=True, balance=True,
                stand=True, precise_stand=True, observed=True, fault="", first_violation=None, violations=[],
                family="family", evidence={"environment": "same"}, tracking={"max_error_pp": 1.0},
                stop={"functional": {"ok": True, "tail": 100}, "support_loss": {"ticks": 0}},
                clearance={"longest_rear_unloaded_ticks": 0})


def _fail(row, gate="command", reason="tracking", **extra):
    item = dict(gate=gate, reason=reason, tick=12, phase="tracking", **extra)
    row.update({gate: False}, passed=False, first_violation=item, violations=[item])


def _result(n, *, loss=False, fault=False, seed=226101):
    rows = {role: {str(i): _row(i) for i in range(16 if role in ("legacy", "off", "parent") else n)}
            for role in ("parent", "off", "legacy", "dr", "nom")}
    if not n:
        rows.pop("dr")
        rows.pop("nom")
    else:
        if loss:
            _fail(rows["dr"]["1"], excess_pp=1)
        if fault:
            _fail(rows["dr"]["2"], gate="balance", reason="fault")
            rows["dr"]["2"]["fault"] = "fault"
        for role in ("parent", "off", "nom"):
            _fail(rows[role]["0"], excess_pp=2.0)
    pairs = {}
    if n:
        after = rows["dr"]
        for role in ("parent", "off", "nom"):
            before = {s: rows[role][s] for s in after}
            pairs[role] = c.judge._paired(before, after, {s: dict(applied=True, observed=True) for s in after})
    return dict(records=rows, complete=n == 16, seed=seed, parity={str(i): {} for i in range(16)},
                training_budget_verified=n == 16, screen_pass=n == 16 and not (loss or fault),
                comparative_gain=False, paired_learning_evidence=False, comparisons=pairs, impossible=loss or fault,
                summary={k: c.judge._summary(rows[k]) for k in rows})


def _decision(kit, result):
    kit.mkdir()
    payload = dict(results={result["seed"]: result}, promote=False, sealed=False, registration=c.judge.SCREEN,
                   exclusion_sha256=c.judge.EXPOSED, scorer_sha256=c.judge.pin(Path(c.judge.judge.__file__)))
    (kit/"scores.json").write_text(json.dumps(payload))
    decision = dict(next=c.child.decision(result, "pulse"), phase="pulse", results=result["summary"],
                    seed=result["seed"], promote=False, sealed=False, score=c.judge.pin(kit/"scores.json"))
    (kit/"decision.json").write_text(json.dumps(decision))


def test_unreceived_cannot_become_a_failure_or_a_skipped_restart(tmp_path):
    report = c.report(tmp_path)
    assert report["shared_per_seed"] == 0
    assert all(s["phases"]["restart"]["status"] == "missing" for s in report["seeds"])
    assert not report["both_complete"] and not report["more_training_authorized"]
    dest = tmp_path/"new"
    assert c.save(report, dest) == c.judge.pin(dest/"comparison.json")
    assert "미수신" in (dest/"comparison.md").read_text()
    with pytest.raises(FileExistsError):
        c.save(report, dest)


def test_verified_skip_is_not_eight_new_losses(tmp_path, monkeypatch):
    first = _result(8, loss=True)
    _decision(tmp_path/"v2-select10051pulse", first)
    skip = tmp_path/"v2-select10051restart"
    skip.mkdir()
    (skip/"decision.json").write_text(json.dumps(dict(next="skipped", reason="pulse", promote=False)))
    monkeypatch.setattr(c, "_chain", lambda *args: ([1], dict(status="verified")))
    monkeypatch.setattr(c, "_roles", lambda *args: dict(status="verified"))
    monkeypatch.setattr(c, "_ready", lambda root, kit, board, seed, phase: board == 1)
    monkeypatch.setattr(c.judge, "_chain", lambda *args: True)
    calls = []

    def assess(kits, **kwargs):
        calls.append([p.name for p in kits])
        return dict(results={226101: _result(0) if len(kits) == 1 else first}, promote=False, sealed=False)

    monkeypatch.setattr(c.judge, "assess", assess)
    report = c.report(tmp_path)
    assert calls == [["v2-screen9941"], ["v2-screen9941", "v2-select10051pulse"]]
    seed = report["seeds"][0]
    assert seed["phases"]["restart"]["status"] == "skipped_impossible"
    assert seed["controls"]["parent"]["n"] == 16
    assert {r["n"] for r in seed["matched"]["roles"].values()} == {8}
    assert seed["matched"]["pairs"]["parent"]["lost"] == ["1"]
    assert seed["matched"]["roles"]["dr"]["passed"] == 7
    assert not seed["extension"]["physical_prerequisite"] and "통과 불가로 이월" in c.markdown(report)


def test_quarantine_forged_server_verdict(tmp_path):
    result = _result(8, fault=True)
    kit = tmp_path/"pulse"
    _decision(kit, result)
    stamp = c.judge.read(kit/"decision.json")
    stamp["next"] = "continue"
    (kit/"decision.json").write_text(json.dumps(stamp))
    with pytest.raises(ValueError, match="different stored"):
        c._decision(kit, result, "pulse")


def test_skip_requires_a_verified_stop(tmp_path):
    (tmp_path/"decision.json").write_text(json.dumps(dict(next="skipped", reason="pulse", promote=False)))
    assert c._skip(tmp_path, {}, True)["status"] == "unverified_skip"
    with pytest.raises(ValueError, match="continuation"):
        c._skip(tmp_path, dict(confirmed=True, action="continue"), True)
    result = _result(8)
    result["summary"]["dr"]["observed"] = 7
    assert c.child.decision(result, "pulse") == "stop"
    assert c._skip(tmp_path, dict(confirmed=True, action="stop"), False)["status"] == "skipped_exposure"


def test_common_denominator_even_when_only_one_seed_continues(tmp_path, monkeypatch):
    def seed_report(root, board, seed):
        n = board*8
        result = _result(n, seed=seed)
        return dict(matched=c._cohort(result, set(result["records"]["dr"])), official=result, phases={})

    monkeypatch.setattr(c, "_seed", seed_report)
    report = c.report(tmp_path)
    assert report["shared_per_seed"] == 8 and not report["both_complete"]
    assert [s["matched"]["n"] for s in report["seeds"]] == [8, 16]
    assert [s["same_across_seeds"]["n"] for s in report["seeds"]] == [8, 8]


@pytest.mark.parametrize("n,loss,fault,possible", [(8, False, False, False), (16, True, False, False),
                                                   (16, False, True, False), (16, False, False, True)])
def test_net_gain_cannot_bypass_coverage_or_safety_or_clock(n, loss, fault, possible):
    result = _result(n, loss=loss, fault=fault)
    ext = c._extension(result, c._cohort(result, set(result["records"]["dr"])))
    assert ext["physical_prerequisite"] == possible
    assert bool(ext["new_safety_events"]) == fault
    assert not ext["approved"] and not ext["time_verified"]


def test_first_excess_no_unit_or_denominator_switch():
    parent = {s: _row(s) for s in (1, 2)}
    for item in parent.values():
        _fail(item, excess_pp=10)
    dr = deepcopy(parent)
    dr[1]["first_violation"]["excess_pp"] = 8
    assert c._excess(parent, dr, parent)["meets_10pct"]
    dr[2] = _row(2)
    assert c._excess(parent, dr, parent)["status"] == "unproven"
    for item in (parent[2], dr[2]):
        _fail(item, gate="balance", reason="tilt", excess_deg=5)
    assert c._excess(parent, dr, parent)["status"] == "unproven"


def test_partial_transfer_counts_only_as_files(tmp_path):
    folder = tmp_path/"jobs-select10052pulse/optimized/work/trials/results"
    folder.mkdir(parents=True)
    (folder/"raw.npz").write_bytes(b"unfinished")
    data = c.report(tmp_path)
    assert "원본 수신 중 1/16" in c.markdown(data)
    assert not data["seeds"][1].get("matched") and not data["both_complete"]


def test_role_rebinding_or_wrong_worker_invalidates_identity(tmp_path, monkeypatch):
    root = tmp_path/"v2-select1005roles2"
    folder = root/"dr226102"
    folder.mkdir(parents=True)
    (root/"stage.sha256").write_text("sample")
    roles = {k: dict(actor=k+"-v16", seed=226102) for k in ("dr", "nom")}
    layout = dict(registration=c.judge.SCREEN, pins=dict(split="screen", roles=roles))
    (folder/"role.json").write_text(json.dumps(layout))
    lineage = dict(status="verified", final={k: k+"-v16" for k in roles})
    monkeypatch.setattr(c.judge, "_check_code", lambda *args: c.judge.BASELINE_CODE)
    assert c._roles(tmp_path, 2, 226102, lineage)["status"] == "verified"
    with pytest.raises(ValueError, match="different staged child"):
        c._roles(tmp_path, 2, 226102, dict(status="verified", final={"dr": "mismatch"}))
    monkeypatch.setattr(c.judge, "_check_code", lambda *args: "different")
    with pytest.raises(ValueError, match="different inference"):
        c._roles(tmp_path, 2, 226102, lineage)
