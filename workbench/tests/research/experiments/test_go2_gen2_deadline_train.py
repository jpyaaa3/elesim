"""Synthetic motor traces. These tests never certify actual Genesis exposure."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_audit as audit
from workbench.research.analysis import go2_gen2_mixed_terrain as terrain
from workbench.research.experiments import go2_gen2_deadline as policy
from workbench.research.experiments import go2_gen2_deadline_contract as contract
from workbench.research.experiments import go2_gen2_deadline_split as split
from workbench.research.experiments import go2_gen2_deadline_train as train
from workbench.research.experiments.go2_compound_matrix import velocity
from workbench.research.experiments.go2_robust_control import RobustControl
from workbench.research.support import go2_gen2_deadline_overlay as overlay
from workbench.research.support import go2_gen2_deadline_training as schedule
from workbench.tests.research.experiments.test_go2_robust_control import sample


@pytest.fixture
def parents(tmp_path, monkeypatch):
    path = tmp_path/"dr226101-v10.npz"
    w = np.random.default_rng(42).normal(0., .015, policy.parent.SHAPE)
    pin = policy.parent.save(path, w, w*.5, 10)
    monkeypatch.setitem(contract.V10, 226101, pin)
    monkeypatch.setitem(contract.ANCHOR, 226101, sha256(w[2].tobytes()).hexdigest())
    return dict(dr226101=path, nom226101=path)


def _module(name):
    root = Path(overlay.__file__).parent.parent
    sources = overlay.overlay(root/"experiments", root)
    module = ModuleType(name)
    module.__package__ = "workbench.research.experiments"
    exec(compile(sources[name+".py"], name, "exec"), module.__dict__)
    return module


def _sample(c, fault=False):
    s = sample()
    actor = policy.Actor(c["robust"])
    control = RobustControl(dict(mode="zero"), s.feet[0])
    control.actor = actor
    n = c["n"]
    count = c["training_limit"] - (12 if fault else 0)
    rows = np.zeros((count+1, 59))
    rows[:, 0] = np.arange(count+1)
    rows[:, 10:14] = s.loads[0]
    rows[:, 44:56] = s.feet.ravel()
    rows[:n, 56:] = velocity(c["key"])
    for start, u in c.get("switch", []):
        rows[start:n, 56:] = u
    rows[0, 9] = 1.
    rows[n+60:, 9] = 1.
    if c["robust"]["sign"] < 0 and count > 20:
        rows[20, 4] = 9.
    s.world_velocity[0, :2] = .75*rows[0, 56:58]
    for tick in range(count):
        age = tick-n
        phase = ("walk" if age < 0 else "decel" if age < 24 else
                 "place_FL" if age < 40 else "settle" if age < 60 else "hold")
        actor.observe(tick, tick, np.zeros(12), np.zeros(12))
        control.target(tick, s, rows[tick, 56:], np.zeros(12), age >= 24, phase)
    write = np.zeros((count, 19))
    write[:, 0] = 1.
    result = dict(**control.export(), case=json.dumps(c), rows=rows, mu=np.full(4, .8),
                  knee_z=np.full((count+1, 4), .2), boot=True, prep=np.zeros(5),
                  attempts=[], fault="lost_support" if fault else "", write=write)
    if "gen2_surface" in c:
        spec = c["gen2_surface"]
        later = s.feet[0, :, :2] @ spec["normal"] >= spec["offset_m"]
        material = np.where(later, spec["after"], spec["before"])
        reaction = np.zeros((count, 4, 3))
        reaction[:, :, 2] = rows[1:, 10:14]
        result.update(gen2_material=np.tile(material, (count, 1)), gen2_reaction=reaction)
    if "gen2_terrain" in c:
        result.update(terrain_ground=np.zeros((count+1, 5)), terrain_knee_ground=np.zeros((count+1, 4)))
    return result


def _acquire(folder, plan, parent, *, split_mode, fault=False):
    folder.mkdir()
    output = folder/"results"
    output.mkdir()
    rows = deepcopy(plan)
    _module("go2_gen2_run").initialize(rows, folder, parent)
    effective = folder/"effective.json"
    effective.write_text(json.dumps(rows, sort_keys=True))
    digest = audit.pin(effective)
    def run(c):
        item = _sample(c, fault and c["name"] == rows[0]["name"])
        np.savez(output/(c["name"]+".npz"), plan_hash=digest, **item)
    runner = split.collect if split_mode else _module("go2_robust_train").train
    runner(rows, output, run, digest)
    files = {p.name: audit.pin(p) for p in output.glob("*.npz")}
    (folder/"receipt.json").write_text(json.dumps(dict(accepted=True, files=files)))
    return folder


def test_dense_reversal_uses_body_axes_and_stops_at_release():
    r = np.zeros((122, 59))
    r[:20, 56:] = [.8, 0., .8]
    r[20:67, 56:] = [-.8, 0., -.8]
    r[67:73, 56:] = [.8, 0., -.8]
    r[75:85, 56:] = [-.8, 0., .8]  # restart, not a direct reversal
    v = np.zeros((121, 3))
    v[20:67] = [.8, 0., .8]
    a = train.reversal_reward(audit._kinematic(r, v))
    assert a[20:50].sum() == pytest.approx(-1.8)
    assert a[67:73].sum() == pytest.approx(-.12)
    assert not a[:20].any() and not a[50:67].any() and not a[73:].any()


def test_nominal_update_and_independent_replay(parents, tmp_path):
    rows = schedule.plan(226101, 0, parents, parents)["nom226101"]
    original = tmp_path/"inputs.json"
    original.write_text(json.dumps(rows))
    p = parents["dr226101"]
    folder = _acquire(tmp_path/"normal", rows, p, split_mode=False)
    report = audit.replay(folder, original, p)
    assert report["steps"] == 10880 and report["trajectories"] == 16
    assert report["generation"] == 11 and report["update_reproduced"]
    child = folder/"results/nom226101-v11.npz"
    after = policy.Actor(dict(mode="gen2", deadline=policy.VERSION, path=str(child),
                              sha256=report["after"], anchor=rows[0]["robust"]["anchor"]))
    before, _, _ = policy.parent.read(p, contract.V10[226101])
    for i in (1, 2):
        assert np.any(before[i] != after.w[i])
    with pytest.raises(ValueError, match="anchor"):
        policy.read(child, report["after"], frozen=np.zeros(30))
    credit = next((folder/"results").glob("*.credit.npz"))
    with credit.open("ab") as out:
        out.write(b"changed")
    with pytest.raises(ValueError, match="unverified"):
        audit.replay(folder, original, p)


def test_split_budget_preserves_parent_and_order(parents, tmp_path, monkeypatch):
    # Physical terrain exposure is tested separately. This verifies the
    # signature checks, cut, ordering, reserve and fitting orchestration.
    monkeypatch.setattr(terrain, "audit", lambda z, c: {"ok": True})
    cases = schedule.terrain_cases(schedule.scenes(226101, 0))
    rows = schedule.plan(226101, 0, parents, parents, cases=cases)["dr226101"]
    p = parents["dr226101"]
    grouped = split.groups(rows)
    assert {k: len(g) for k, g in grouped.items()} == {"flat": 8, "climb": 4, "undulation": 4}
    folders = [_acquire(tmp_path/k, records, p, split_mode=True, fault=k == "flat")
               for k, records in grouped.items()]
    with pytest.raises(ValueError, match="not all"):
        split.reserve(rows, folders[:2])
    with pytest.raises(ValueError, match="duplicate"):
        split.reserve(rows, folders+[folders[0]])
    extra = split.reserve(rows, folders)
    assert len(extra) == 1 and extra[0]["training_limit"] == 12
    assert extra[0]["pair_index"] == 8 and extra[0]["robust"]["sign"] == 1
    folders.append(_acquire(tmp_path/"reserve", extra, p, split_mode=True))
    assert split.reserve(rows, folders) == []
    out = tmp_path/"combined"
    result = split.aggregate(rows, p, folders[::-1], out)
    replayed = split.replay(rows, p, folders, out)
    assert result == split.aggregate(rows, p, folders, out)
    assert replayed["update_reproduced"] and replayed["to_sha256"] == result["to_sha256"]
    assert result["steps"] == 10880 and result["generation"] == 11
    assert len(result["trajectories"]) == 17 and result["trajectories"][-1]["budget_cut"]
    assert [item["name"] for item in result["trajectories"]] == [r["name"] for r in rows[:17]]


def test_reversal_sampling_evidence_and_missing_floor(parents, tmp_path):
    anchor = parents["dr226101"]
    w, v, _ = policy.parent.read(anchor, contract.V10[226101])
    children = {}
    for tag in parents:
        children[tag] = tmp_path/(tag+"-v11.npz")
        policy.save(children[tag], w, v, 11, frozen=w[2])
    rows = schedule.plan(226101, 1, children, parents)["dr226101"]
    folder = tmp_path/"reversal"
    folder.mkdir()
    _module("go2_gen2_run").initialize(rows, folder, children["dr226101"])
    row = next(c for c in rows if np.any(velocity(c["key"])[:2]*c["switch"][0][1][:2] < 0))
    c = dict(row, boot=True, training_limit=row["n"]+300)
    z = _sample(c)
    data = train.episode(z, w, v)
    assert data["early"].sum() == 1
    early = int(np.flatnonzero(data["early"])[0])
    z["rl_options"][early, 2] += .1
    with pytest.raises(AssertionError):
        train.episode(z, w, v)
    z["rl_options"][early, 2] -= .1
    z["gen2_material"][0] += .1
    with pytest.raises(ValueError, match="floor"):
        train.episode(z, w, v)
