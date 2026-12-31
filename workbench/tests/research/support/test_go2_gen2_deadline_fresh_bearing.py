"""Synthetic M2 ledger and worker bytes. No archived trials or registrations."""
from copy import deepcopy
from hashlib import sha256

import pytest

from workbench.research.support import go2_gen2_deadline_fresh_bearing as adapter
from workbench.research.support import go2_gen2_deadline_panels as panels
from workbench.research.support import go2_gen2_deadline_rear_floor as floor


def actor(seed):
    return dict(mode="gen2", path=f"/source/dr{seed}-v10.npz", sha256=adapter.V10[seed],
                deadline=adapter.judge.MASK, anchor=[0.] * 30)


def pins(rows, seed):
    role = dict(actor=adapter.V10[seed], seed=seed, legacy=False)
    return dict(roles={"actor": role}, split="screen", rows=[adapter.digest(r) for r in rows],
                panels=[adapter.digest(rows[:8]), adapter.digest(rows[8:])])


@pytest.fixture
def draw(tmp_path, monkeypatch):
    fresh = [dict(scene=f"new{i}", name=f"draw-{i}", split="screen", switch=[[i, [0, 0, 0]]])
             for i in range(16)]
    prior = [dict(scene=f"old{i}", name=f"old-{i}", split="screen") for i in range(32)]
    data = {"screen1189": {"m2-weak": fresh[:8], "m2-new": fresh[8:]},
            "m2impact": {"m2impact-weak": prior[:16], "m2impact-new": prior[16:]}}
    monkeypatch.setattr(panels, "inputs", lambda base, study: data[study])
    for seed in adapter.V10:
        monkeypatch.setitem(adapter.judge.ANCHOR, seed, sha256(bytes(30*8)).hexdigest())
    return adapter.config(tmp_path), fresh, data


def bound(fresh, seed=226101):
    return [dict(r, name="actor-"+r["name"], robust=actor(seed)) for r in fresh]


def sources(pins):
    finish = b"""class LoadedFinish:
    def _place(self, s, previous_weight, active, delta, adjust, now, nxt):
        if active:
            now[active] += adjust
            nxt[active] += adjust
"""
    trial = b"""def run():
    roll_log=[]
    if ready:
        if stop:
            landing = finish.command(sensed,tau) if finish and age>=24 else None
    if replay:
        evidence.update(replay.finish())
"""
    return {"go2_compound_finish.py": finish, "go2_compound_trial.py": trial,
            "go2_gen2_phase_worker.py": f"FROZEN = {pins!r}\n".encode()}


@pytest.mark.parametrize("seed", [226101, 226102])
def test_identical_overlay_binds_only_new_actor_rows(draw, monkeypatch, seed):
    cfg, fresh, _ = draw
    rows = bound(fresh, seed)
    pin = pins(rows, seed)
    expected = sources(pin)
    monkeypatch.setattr(adapter.registry, "_frozen_sources", lambda template, p: sources(p))
    monkeypatch.setattr(floor, "PHYSICAL_FINISH", sha256(expected["go2_compound_finish.py"]).hexdigest())
    original = [dict(row, **role) for row in cfg.original for role in ({}, {"ablate": "off"})]
    old = adapter.bearing.overlay(expected, original, ("late-m2impact", {r["scene"] for r in original}, None))
    assert adapter.overlay(expected, rows, cfg) == old
    with pytest.raises(ValueError, match="1186 worker"):
        adapter.worker_sources(None, pin, rows, cfg)
    key = "go2_gen2_phase_worker.py"
    normalized = dict(old, **{key: b"FROZEN = None\n"})
    monkeypatch.setattr(adapter, "CODE", adapter.digest({k: sha256(v).hexdigest() for k, v in normalized.items()}))
    files = adapter.worker_sources(None, pin, rows, cfg)
    assert files == old and files[key] == expected[key]
    assert set(pin["roles"]) == {"actor"} and len(pin["rows"]) == 16
    assert not {adapter.digest(r) for r in cfg.original}.intersection(pin["rows"])
    monkeypatch.setattr(adapter.registry, "_frozen_sources", lambda template, p: sources({}))
    with pytest.raises(ValueError, match="embedded"):
        adapter.worker_sources(None, pin, rows, cfg)


@pytest.mark.parametrize("change", ["origin", "order", "absent", "duplicate", "off", "boot", "scene", "command",
                                    "actor", "mixed", "anchor", "path", "extra"])
def test_reject_changed_launch(draw, change):
    cfg, fresh, _ = draw
    rows = deepcopy(bound(fresh))
    r = rows[-1]
    if change == "origin":
        r["scene"] = "old0"
    elif change == "order":
        rows.reverse()
    elif change == "absent":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = rows[0]
    elif change == "off":
        r["ablate"] = "off"
    elif change == "boot":
        r["boot"] = True
    elif change == "scene":
        r["name"] = "actor-draw-0"
    elif change == "command":
        r["switch"][0][1][0] = 1.
    elif change == "actor":
        r["name"] = "off-draw-15"
    elif change == "mixed":
        r["robust"] = actor(226102)
    elif change == "anchor":
        r["robust"]["anchor"][0] = .25
    elif change == "path":
        r["robust"]["path"] = "/source/dr226102-v10.npz"
    else:
        r["robust"]["sigma"] = 1
    with pytest.raises(ValueError):
        adapter.overlay({}, rows, cfg)


@pytest.mark.parametrize("field", ["rows", "roles", "panels", "split"])
def test_wrong_worker_binding(draw, field):
    cfg, fresh, _ = draw
    rows = bound(fresh)
    pin = pins(rows, 226101)
    pin[field] = None
    with pytest.raises(ValueError, match="binding"):
        adapter.worker_sources(None, pin, rows, cfg)


@pytest.mark.parametrize("kind", ["duplicate", "overlap", "missing"])
def test_incomplete_and_overlapping_panels(draw, tmp_path, kind):
    _, fresh, data = draw
    if kind == "duplicate":
        fresh[1]["scene"] = "new0"
    elif kind == "overlap":
        fresh[0]["scene"] = "old1"
    else:
        data["m2impact"]["m2impact-new"].pop()
    with pytest.raises(ValueError):
        adapter.config(tmp_path)


def test_score_only_booted_registered_draw(draw, monkeypatch):
    cfg, fresh, _ = draw
    row = bound(fresh)[0]
    monkeypatch.setattr(adapter.bearing, "score", lambda case, z, binding, stand: binding)
    assert adapter.score(dict(row, boot=True), {}, cfg, None) == (
        "late-m2", frozenset(r["scene"] for r in fresh), cfg.source)
    for changes in ({}, {"boot": 1}, {"boot": True, "ablate": "off"}, {"boot": True, "scene": "old0"},
                    {"boot": True, "switch": []}, {"boot": True, "gen2_impacts": {}}):
        with pytest.raises(ValueError):
            adapter.score(dict(row, **changes), {}, cfg, None)
