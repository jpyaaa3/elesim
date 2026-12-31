"""Public input registration checks. No actors, outcomes or physics required."""
import json
from pathlib import Path

import pytest

from workbench.research.support import go2_gen2_deadline_fresh_m2 as fresh


ROOT = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"


def test_reject_changed_history(tmp_path):
    folder = tmp_path/"v2-friction1016"
    folder.mkdir()
    (folder/"friction.json").write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        fresh.register(tmp_path, tmp_path/"new")
    assert not (tmp_path/"new").exists()


def test_alias_must_be_in_selection_family(tmp_path, monkeypatch):
    rows = [dict(scene=str(k)) for k in range(8)]
    history = dict(inventory="old", counts={})
    ledger = dict(selection=dict(family=["known"], scene=["old"]))
    docs = {"friction.json": history, "splits.json": ledger, "restart.json": rows}
    monkeypatch.setattr(fresh.ledger, "_json", lambda path, pin: docs[path.name])
    monkeypatch.setattr(fresh.ledger, "exclusions", lambda registry: {})
    monkeypatch.setattr(fresh.ledger, "_identity", lambda row: row["scene"])
    monkeypatch.setattr(fresh.train, "family", lambda row: "known" if row["scene"] != "7" else "new")
    with pytest.raises(ValueError, match="aliases"):
        fresh._prior(tmp_path)


@pytest.mark.skipif(not (ROOT/"v2-friction1016").is_dir(), reason="public input archive absent")
def test_replay_public_screen_and_reject_tampering(tmp_path):
    pin = fresh.register(ROOT, tmp_path)
    assert pin == "4e9422d1e138ecfd4f7e1ee0b7d89f05bef48d740510a4a38eae8fca8b4aba94"
    report = fresh.verify(ROOT, tmp_path, pin)
    assert report["public"] and not any(report[k] for k in ("sealed", "executed", "promote", "training"))
    assert report["budget_per_role"] == dict(boots=2, runs=16, ticks=13449, budget_s=945)
    batches = fresh.panels(ROOT, tmp_path, pin)
    assert list(batches) == ["m2-weak", "m2-new"]
    rows = batches["m2-weak"] + batches["m2-new"]
    assert [r["key"] for r in rows] == list(fresh.KEYS)*2
    assert [r["scene"] for r in rows] == [p["scene"] for p in report["proof"]]
    assert [(p["mode"], p["kg"]) for p in report["proof"]] == [("H", 1.)]*8 + [("G", .5)]*8
    assert all(p["requested_braking_four_axis_ticks"] > 0 for p in report["proof"][8:])
    old = json.loads((ROOT/"v2-friction1016/splits.json").read_bytes())
    new = json.loads((tmp_path/"splits.json").read_bytes())
    current = new.pop(fresh.VERSION)
    assert new == old and len(set(report["aliases"])) == 8
    assert set(current["scene"]).isdisjoint(report["aliases"])
    for field in ("scene", "family"):
        assert len(set(current[field])) == 16
        assert all(set(current[field]).isdisjoint(group[field]) for group in old.values())

    (tmp_path/"m2-weak.json").write_text("[]")
    with pytest.raises(ValueError, match="hash"):
        fresh.panels(ROOT, tmp_path, pin)
    report["promote"] = True
    (tmp_path/"qualification.json").write_text(json.dumps(report, sort_keys=True))
    with pytest.raises(ValueError, match="registration"):
        fresh.verify(ROOT, tmp_path, fresh.digest(report))
