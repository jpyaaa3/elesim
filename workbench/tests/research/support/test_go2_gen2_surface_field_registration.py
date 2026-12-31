"""Synthetic seeds only. No acquisition, selection, or release approval."""
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_surface_field_roles as field
from workbench.research.experiments import go2_gen2_surface_roles as public
from workbench.research.experiments.go2_gen2_carry import common_plant, validate
from workbench.research.support import go2_gen2_surface_field_registration as reg


@pytest.mark.parametrize("brake,folder", [("first248", "v2-history286"), ("buffer370", "v2-history391"),
                                           ("joint413", "v2-history431")])
def test_incomplete_history_does_not_draw(tmp_path, monkeypatch, brake, folder):
    history = tmp_path/folder
    history.mkdir()
    (history/"run.rc").write_text("3")
    (history/"reserved.json").write_text("{}")
    monkeypatch.setattr(reg, "_materialize", lambda batch: pytest.fail("touched unapproved field"))
    with pytest.raises(ValueError, match="incomplete study"):
        reg.build(tmp_path/"plans", root=tmp_path, history_pin="f"*64, brake=brake)
    assert not (tmp_path/"plans").exists()


@pytest.mark.parametrize("brake,history,cert_id,screen,keep,preflight", [
    ("first248", 286, 271, 284, 278, reg.PREFLIGHT),
    ("joint413", 431, 426, 429, 430, reg.JOINT_PREFLIGHT),
    ("buffer370", 391, 385, 389, 390, reg.BUFFER_PREFLIGHT)])
def test_only_full_review_closes_exclusions(tmp_path, monkeypatch, brake, history, cert_id,
                                           screen, keep, preflight):
    expected = dict(groups={k: [f"{i:064x}"] for i,k in enumerate(
        ("history", "field", "retention", "diagnostics", "public"))},
        excluded=[f"{i:064x}" for i in range(5)])
    kit = tmp_path/f"v2-history{history}"
    kit.mkdir()
    (kit/"run.rc").write_text("0")
    cert = tmp_path/f"v2-cert{cert_id}"
    cert.mkdir()
    (cert/"run.rc").write_text("0")
    receipts = {"preflight.ok": preflight, f"../v2-screen{screen}/review.ok": "a"*64,
                f"../v2-keep{keep}/review.ok": "b"*64, f"../v2-cert{cert_id}/review.ok": "c"*64,
                "audit.json": "d"*64, reg.RECORD: "e"*64}
    monkeypatch.setattr(reg, "_receipt", lambda *a, **k: receipts)
    monkeypatch.setattr(reg, "exclusions", lambda *a, **k: expected)
    path = kit/"excluded.json"
    path.write_text(json.dumps(expected))
    receipts["excluded.json"] = reg.fingerprint(path)
    assert reg._verified_history(tmp_path, "f"*64, brake=brake)[0] == expected
    path.write_text(json.dumps(dict(expected, excluded=expected["excluded"][1:])))
    receipts["excluded.json"] = reg.fingerprint(path)
    with pytest.raises(ValueError, match="exclusions"):
        reg._verified_history(tmp_path, "f"*64, brake=brake)
    del receipts["audit.json"]
    with pytest.raises(ValueError, match="certificate"):
        reg._verified_history(tmp_path, "f"*64, brake=brake)


def test_synthetic_free_clocks():
    ids = set()
    for split, seed in (("A", 632), ("B", 633)):
        for kind in ("friction", "friction_reverse"):
            for index in range(4):
                batch = reg.Batch(split, kind, index, seed)
                cases = reg._materialize(batch)
                assert reg._panel(batch, cases) == reg._digest([reg._digest(c) for c in cases])
                for c in cases:
                    assert c["scene"] not in ids
                    ids.add(c["scene"])
                    assert ("switch" in c) == (kind == "friction_reverse")
                cases[0]["tail"] = 220
                with pytest.raises(ValueError, match="criteria"):
                    reg._panel(batch, cases)
    assert len(ids) == 128


@pytest.fixture
def actors(tmp_path, monkeypatch):
    pins, parents, weights = {}, {}, {}
    for i, tag in enumerate(public.V9):
        a = np.full(actor.SHAPE, (i+1)/100.)
        weights[tag] = tmp_path/f"{tag}-v15.npz"
        pins[tag] = actor.save(weights[tag], a, a*0, updates=15)
        if tag.startswith("dr"):
            old = tmp_path/f"{tag}-v9.npz"
            parents[tag] = actor.save(old, -a, a*0, updates=9)
            weights["prev"+tag[2:]] = old
    receipt = tmp_path/public.V15_RECEIPT.name
    receipt.write_text(json.dumps(dict(version=15, parents=parents, weights=pins)))
    monkeypatch.setattr(public, "V15_RECEIPT", receipt)
    monkeypatch.setattr(public, "V9", {**public.V9, **parents})
    monkeypatch.setattr(reg, "SEEDS", {"A": 43, "B": 44})
    monkeypatch.setattr(field, "FIELD_RECEIPT", tmp_path/reg.RECEIPT)
    return weights


@pytest.mark.parametrize("index, mode", [(0, "G"), (1, "H")])
def test_complete_assembly(actors, index, mode):
    b = reg.Batch("A", "friction_load_arm", index, 43)
    rows = reg._materialize(b)
    panels = {g.name: reg._digest(g.name) for g in reg.batches()}
    panels[b.name] = reg._panel(b, rows)
    record = dict(weights=public._actors(15)[0], panels=panels)
    field.FIELD_RECEIPT.write_text(json.dumps(reg._worker_record(record, "0"*64)))
    with pytest.raises(ValueError):
        validate(rows[0])
    expanded = field.expand(rows, actors, trial=b.name)
    assert common_plant(expanded)["expected"]["mode"] == mode
    assert common_plant([dict(c, boot=True) for c in expanded]) == common_plant(expanded)
    with pytest.raises(ValueError):
        common_plant(expanded[1:])
    expanded[1]["n"] += 1
    with pytest.raises(ValueError):
        validate(expanded[1])


def test_one_authorized_panel_only(tmp_path, actors):
    root = tmp_path/"field"
    pins = public._actors(15)[0]
    history = "2"*64
    jobs = list(reg.batches())
    panels = {b.name: reg._digest(b.name) for b in jobs}
    plans = panels.copy()
    for batch in [jobs[0], jobs[12]]:
        rows = reg._materialize(batch)
        folder = root/batch.name/"plans"
        folder.mkdir(parents=True)
        plans[batch.name] = reg._write(folder/"public.json", rows)
        panels[batch.name] = reg._panel(batch, rows)
    manifest = dict(stage=3, version=15, criteria_version=2, promote=False,
                    plans=plans, panels=panels, controller="test", weights=pins,
                    history_sha256=history, seeds=reg.SEEDS)
    pin = reg._write(root/"registration.json", manifest)
    field.FIELD_RECEIPT.write_text(json.dumps(reg._worker_record(manifest, pin)))
    status = dict(stage=3, criteria_version=2, registration_sha256=pin,
                  history_sha256=history, controller="test", weights=pins, inputs={},
                  stop=False, promote=False, next_trial=jobs[0].name)

    def request(batch):
        path = tmp_path/"authorization.json"
        path.write_text(json.dumps(status))
        return reg.registered(root/batch.name, registration_sha256=pin, history_pin=history,
                              weights=actors, authorization=(path, reg.fingerprint(path)))

    assert len(request(jobs[0])) == 72
    with pytest.raises(ValueError, match="prefix"):
        request(jobs[12])
    status.update(inputs={b.name: reg._digest(b.name) for b in jobs[:12]},
                  next_trial=jobs[12].name, eligible_for_B=True, splits={"A": dict(
                      executed=95, missing=1, stop=False, seeds={"226101": {"passed": 95},
                                                               "226102": {"passed": 95}})})
    with pytest.raises(ValueError, match="qualify"):
        request(jobs[12])
    status["splits"]["A"].update(executed=96, missing=0)
    assert len(request(jobs[12])) == 72
    status["stop"] = True
    with pytest.raises(ValueError, match="prefix"):
        request(jobs[12])
