"""Synthetic exposure ledgers. No real A/B plans, operators or physical runs."""
from copy import deepcopy

import pytest

from workbench.research.analysis.go2_robust_acceptance_registry import digest, read
from workbench.research.support import go2_gen2_field_history as hist
from workbench.research.support import go2_gen2_field_reseal as field
from workbench.research.support import go2_gen2_stage_two_development as dev


def _write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    return dev._write(path, data)


def _rows(start, count=8):
    return [dict(key=key, n=start+i) for i, key in enumerate(dev.COMMANDS[:count])]


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root = tmp_path/"source"
    old_ids = [digest(i) for i in range(958)]
    screen, bank, public = {}, {}, {}
    for i, suffix in enumerate(hist.SCREEN):
        p = root/(suffix+".json")
        screen[suffix] = p
        rows = _rows(10*i+1, 4 if suffix in ("tip", "hug") else 8)
        pin = _write(p, rows)
        public[pin] = sorted(dev.inventory(rows))
        old_ids.extend(public[pin])
        for board in ("arc222", "bow223"):
            bank[f"{board}{suffix}/plans/public.json"] = pin
    for i in range(26):
        bank[f"source{i}"] = digest("bank")
    monkeypatch.setattr(hist.surface, "HISTORY", _write(root/"v2-bank242/history.json", bank))
    probes = set()
    for i, tag in enumerate(hist.surface.PROBES):
        for k in range(2):
            rows = _rows(100+i*20+k*10)
            probes.update(dev.inventory(rows))
            _write(root/(tag+str(k))/"plans/d2.json", rows)
    prior, dr = old_ids[:204], old_ids[204:308]
    nom = dr[:24]+[digest("nom"+str(i)) for i in range(77)]
    hold = sorted(old_ids[:78])
    allocation = dict(prior=prior, training=dict(dr=dr, nom=nom, excluded=sorted(set(dr+nom))),
                      grip4=sorted(probes), excluded=sorted(set(prior+dr+nom) | probes))
    monkeypatch.setattr(hist, "RESERVED", _write(root/"v2-history286/reserved.json", allocation))
    monkeypatch.setattr(hist.surface, "reserved", lambda source: deepcopy(allocation))
    half, pins = [], []
    for i in range(2):
        rows = [dict(c, gen2_carry=dict(expected=dict(mode="H", payload=dict(mass_kg=.25))),
                     analysis_only=True, promote=False) for c in _rows(170+10*i)]
        pins.append(dev._hash(dev._serialize(rows)))
        half.append(root/f"half{i}.json")
        _write(half[-1], rows)
    monkeypatch.setattr(hist, "FIELD248_PANELS", tuple(pins))
    old = dict(exposed=sorted(old_ids), reseal=dict(attempt=1),
               history=dict(train={digest("bank"): sorted(old_ids[:958])},
                            screen=public, regression={}))
    ledger = deepcopy(old["history"])
    ledger["regression"][field.RETENTION] = hold
    panels = {}
    for i, name in enumerate((*field.OPENED, *("untouched"+str(i) for i in range(20)))):
        rows = _rows(200+10*i)
        panels[name] = [dict(c, scene=dev.scene_id(c)) for c in rows]
        if name in field.OPENED:
            ledger["regression"][digest(name)] = sorted(dev.inventory(rows))
    monkeypatch.setattr(field, "_baseline", lambda *args: (None, panels, old, deepcopy(ledger)))
    monkeypatch.setattr(dev, "materialize", lambda *args: pytest.fail("unexpected draw"))
    monkeypatch.setattr(dev, "batches", lambda *args: pytest.fail("unexpected generation"))
    return dict(source=root, half=half, screen=screen)


def test_registers_nominal_union_and_matched_recovery_once(inputs):
    fixture = hist.inventory(**inputs)
    report = fixture.report
    assert report["untouched"] == 160 and report["overlaps"] == 0
    assert report["excluded"] == 1014+32+77+32+16
    assert report["counts"]["public"] == dict(unique=56, repeated=56, added=0)
    assert report["counts"]["nominal"] == dict(unique=101, repeated=24, added=77)
    assert report["counts"]["half"]["added"] == 16
    assert report["promote"] is False and report["executed"] is False
    before = inputs["source"].with_name(hist.FIELD)
    _, _, meta = field._context(before, before/"select", field.APPROVAL, field.DEVELOPMENT, fixture, 2)
    assert meta["reseal"]["inventory_sha256"] == fixture.sha256 == digest(report)
    assert digest(meta["exposed"]) == report["excluded_sha256"]
    assert len(meta["history"]["train"][hist.RESERVED]) == 181
    assert len(meta["history"]["regression"][hist.surface.PRIOR]) == 204


def test_disallow_alias_of_undispatched_scene(inputs):
    panel = field._baseline()[1]["untouched0"]
    p = inputs["source"]/"diagnostic.json"
    pin = _write(p, [dict(panel[0], tail=999, name="renamed-after-stop")])
    with pytest.raises(ValueError, match="overlaps the unopened 160"):
        hist.inventory(**inputs, extra={"regression": {p: pin}})


def test_repeated_diagnostic_is_idempotent(inputs):
    panel = field._baseline()[1]["dev2Aload0"]
    p = inputs["source"]/"repeat.json"
    pin = _write(p, panel+panel)
    extra = dict(regression={p: pin})
    result = hist.inventory(**inputs, extra=extra)
    assert result.report["counts"]["extra_regression"] == dict(unique=8, repeated=8, added=0)
    assert result.report["excluded"] == hist.inventory(**inputs).report["excluded"]
    assert result.sha256 != hist.inventory(**inputs).sha256
    with pytest.raises(ValueError, match="fingerprint"):
        hist.inventory(**inputs, extra={"regression": {p: digest("wrong")}})


def test_revalidate_before_binding(inputs):
    history = hist.inventory(**inputs)
    history.report["overlaps"] = 1
    _, original, old, ledger = field._baseline()
    previous = history.source.with_name(hist.FIELD)
    with pytest.raises(ValueError, match="changed exposure report"):
        hist.apply(history, previous, old, original, ledger)
    history = hist.inventory(**inputs)
    p = inputs["half"][1]
    rows = read(p)
    rows[0]["n"] += 1
    p.unlink()
    _write(p, rows)
    with pytest.raises(ValueError, match="H 0.25"):
        hist.apply(history, previous, old, original, ledger)


def test_halves_screen_and_diagnostics_are_mandatory(inputs):
    with pytest.raises(ValueError, match="matched or adjacent"):
        hist.inventory(**dict(inputs, half=inputs["half"][::-1]))
    with pytest.raises(ValueError, match="missing public"):
        hist.inventory(**dict(inputs, screen={}))
    wrong = dict(inputs["screen"], arm=inputs["screen"]["tip"])
    with pytest.raises(ValueError, match="fingerprint"):
        hist.inventory(**dict(inputs, screen=wrong))
    p = inputs["source"]/"uniform2791/plans/d2.json"
    p.unlink()
    with pytest.raises(ValueError, match="missing direct"):
        hist.inventory(**inputs)


def test_no_forged_or_omitted_bank_source(inputs, monkeypatch):
    frozen = read(inputs["source"]/"v2-history286/reserved.json")
    frozen["training"]["nom"].pop()
    monkeypatch.setattr(hist.surface, "reserved", lambda source: frozen)
    with pytest.raises(ValueError, match="changed history286"):
        hist.inventory(**inputs)
    field._baseline()[2]["history"]["train"].clear()
    with pytest.raises(ValueError, match="missing bank242"):
        hist.inventory(**inputs)
