"""Matched public receipts built entirely from synthetic trial records."""
from copy import deepcopy
import sys

import pytest

from workbench.research.analysis import go2_gen2_deadline_brake_overlap as overlap
from workbench.tests.research.analysis import test_go2_gen2_deadline_taper_report as fixture


def save_review(path, data):
    digest = fixture.save(path, data)
    fixture.save(path.with_suffix(".proof"), digest + "  " + path.name + "\n")
    return digest


def build(base, monkeypatch, loss=False):
    path = fixture.build(base, monkeypatch, loss=loss)
    taper = overlap.read(path)
    ref, name = taper["reference"], taper["name"]
    scores = {}
    for job in (ref, name):
        data = overlap.read(base / job / "scores.json")
        records = data["records"]
        for rows in records.values():
            for r in rows.values():
                r["stop"].update(promote=False, analysis_only=True)
                r["violations"] = [r["first_violation"]] if r["first_violation"] else []
        review, pin = fixture.panel(base, job, taper["seed"], data["study"], records)
        if job == ref:
            taper["reference_review"] = review
            monkeypatch.setitem(overlap.taper.PINS, ref, pin)
        else:
            taper["review"] = review
        scores[job] = records
    save_review(path, taper)

    left = "v2-control117510"
    transfer = deepcopy(taper)
    transfer.update(name=left, study="transfer-m2")
    records = deepcopy(scores[name])
    for role, rows in records.items():
        for scene, r in rows.items():
            evidence = r["evidence"]
            evidence.update(job="control117510b0", hash=left + role + scene)
            row = transfer["records"][role][scene]
            row["hashes"][1] = evidence["hash"]
            row.update(peak_extra_rad=0.)
            if row["trace"]:
                row.update(first_phase="transfer", last_trigger=125, peak_extra_rad=.002)
                row["writer"].update(first=124, trigger=124, mode="position_rad")
    transfer["review"], _ = fixture.panel(base, left, taper["seed"], transfer["study"], records)
    groups = {role: list(rows.values()) for role, rows in transfer["records"].items()}
    groups["total"] = groups["parent"] + groups["off"]
    transfer["summary"] = {k: overlap.transfer.count(rows) for k, rows in groups.items()}
    pin = save_review(base / "v2-review1175" / (left + ".json"), transfer)
    monkeypatch.setitem(overlap.PINS, "117510", pin)
    return path


@pytest.mark.parametrize("loss", [False, True])
def test_same_scene_and_no_double_count(tmp_path, monkeypatch, loss):
    build(tmp_path, monkeypatch, loss)
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path), "--out", str(tmp_path / "out.md")])
    overlap.main()
    text = (tmp_path / "out.md").read_text()
    assert "1/4작업 · 32/128시행" in text and "124 / 106" in text
    assert ("|통과|0/0/0|1/0/0|" if loss else "|통과|1/0/0|0/0/0|") in text
    assert "117721 미회수" in text and "140 body_envelope" in text


def test_missing_proof_skips_entire_job(tmp_path, monkeypatch):
    path = build(tmp_path, monkeypatch)
    path.with_suffix(".proof").unlink()
    text = overlap.report(tmp_path)
    assert "0/128시행" in text and "비교 자료 미회수" in text
    fixture.save(tmp_path / "v2-deadline968/v2-control117721/result.json", dict(state="skipped"))
    assert "117721 미실행" in overlap.report(tmp_path)


@pytest.mark.parametrize("change", ["authority", "proof", "reference", "hash", "scene", "summary", "violation"])
def test_reject_different_evidence(tmp_path, monkeypatch, change):
    path = build(tmp_path, monkeypatch)
    data = overlap.read(path)
    rows = data["records"]["parent"]
    if change == "authority":
        data["promote"] = True
    elif change == "reference":
        data["reference_review"] = "changed"
    elif change == "hash":
        rows["m20"]["hashes"][0] = "different"
    elif change == "scene":
        rows["new"] = rows.pop("m21")
    elif change == "summary":
        data["summary"]["total"]["new_faults"] += 1
    elif change == "violation":
        rows["m20"]["first_violation"][0]["tick"] -= 1
    save_review(path, data)
    if change == "proof":
        fixture.save(path.with_suffix(".proof"), "wrong")
    with pytest.raises(ValueError):
        overlap.report(tmp_path)


@pytest.mark.parametrize("side", [0, 1])
def test_solo_recovery_requires_earlier_motor_change(side):
    old = dict.fromkeys(overlap.transfer.FIELDS, False)
    old.update(evidence={"hash": "same"}, stop={"release": 10}, first_violation={"tick": 14}, fault="")
    pair = dict(name="actor-1001-m2-weak-WQ", release=10, hashes=["same", "new"], writer={"first": None},
                **{k: [old[k], old[k]] for k in overlap.transfer.FIELDS})
    rows = [deepcopy(pair), deepcopy(pair)]
    rows[side]["passed"][1] = True
    rows[side]["first_violation"][1] = None
    rows[side]["writer"]["first"] = 14
    with pytest.raises(ValueError, match="before motor"):
        overlap.paired(old, *rows)
    rows[side]["writer"]["first"] = 13
    assert overlap.paired(old, *rows)["changes"]["passed"] == ("회복", ("1175만", "1177만")[side])
