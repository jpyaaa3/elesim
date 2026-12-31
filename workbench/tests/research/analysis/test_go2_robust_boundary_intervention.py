"""Guard both public boundary conditions and both independent actor paths."""
import json
from itertools import product

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_boundary_intervention as boundary


@pytest.fixture
def registry(tmp_path, monkeypatch):
    plans = tmp_path/"xe02/plans"
    plans.mkdir(parents=True)
    rows = {}
    for label, file in (("dr", "xc01.npz"), ("nominal", "xc02.npz")):
        path = plans/file
        path.write_bytes(label.encode())
        for kind in ("control", "active"):
            name = f"domain-6-WQ-{kind}--{label}"
            rows[name] = dict(name=name, split="development", physical=dict(boundary=kind),
                              robust=dict(mode="context", path="/trial/plans/"+file,
                                          sha256=boundary.fingerprint(path)))
    path = plans/"xe02.json"
    path.write_text(json.dumps(list(rows.values())))
    monkeypatch.setattr(boundary, "PLAN", boundary.fingerprint(path))
    return tmp_path, rows


def test_only_rename_and_mask_each_exact_parent(registry):
    root, rows = registry
    plan = boundary.plan(root)
    assert len(plan) == 16
    assert {r["name"] for r in plan} == {
        n+"--"+p for n, p in product(rows, ("off_walk", "off_prebrake", "off_decel", "off_land"))
    }
    for row in plan:
        parent, phase = row["name"].rsplit("--", 1)
        assert row == dict(rows[parent], name=row["name"], ablate=phase)


@pytest.mark.parametrize("name", ["xe02.json", "xc01.npz", "xc02.npz"])
def test_registration_and_actors_bound_by_digest(registry, name):
    root, _ = registry
    (root/"xe02/plans"/name).write_bytes(b"changed")
    with pytest.raises(ValueError):
        boundary.plan(root)


def test_wrong_variant_refused_before_scores(registry):
    root, _ = registry
    folder = root/"xp02"
    (folder/"plans").mkdir(parents=True)
    cases = boundary.plan(root)
    cases[0]["physical"] = dict(boundary="active")
    (folder/"plans/xp02.json").write_text(json.dumps(cases))
    with pytest.raises(ValueError, match="roster"):
        boundary.audit(folder)


def test_phase_and_early_failure_are_preserved(monkeypatch):
    monkeypatch.setattr(boundary, "_schedule", lambda c: None)
    monkeypatch.setattr(boundary, "domain_checks", lambda z, c: ({"changed_tick": 1}, []))
    monkeypatch.setattr(boundary, "_actor", lambda *a: {"actor_samples": 3})
    raw = dict(rows=np.zeros((4, 59)), write=np.zeros((3, 19)), arm0=np.zeros(14),
               arm_log=np.zeros((3, 3, 14)), fault="body_envelope",
               arm_joint_names=np.array([*boundary._HINGES, *boundary._CLAWS]),
               stages=np.array(["a", "b", "place", "end"]),
               robust_phase=np.array(["walk", "decel", "place"]))
    raw["rows"][0, 56] = 1
    raw["write"][2, 1] = 1
    assert boundary.sensors(raw, {})["issues"] == [(3, "body_envelope")]
    raw["write"][2, 1] = 0
    with pytest.raises(ValueError, match="phase"):
        boundary.sensors(raw, {})
