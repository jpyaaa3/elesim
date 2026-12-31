"""Public surface diagnostics have a separate authority from training and A/B."""
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_carry as carry
from workbench.research.experiments import go2_gen2_surface_roles as roles
from workbench.research.support import go2_gen2_surface_transport as panel


def weights(root, version):
    root.mkdir()
    pins, paths = {}, {}
    for i, tag in enumerate(roles.V9):
        paths[tag] = root/f"{tag}-v{version}.npz"
        values = np.full(actor.SHAPE, (i+1)/100., dtype=float)
        pins[tag] = actor.save(paths[tag], values, np.zeros_like(values), updates=version)
    return paths, pins


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    # Use small stand-ins for the XML and clearance curves. The unmodified D2
    # generator and rail geometry have their own physical registration tests.
    cases = [dict(p["drive"], name=f"surface3-carry-0-{p['key']}", split=p["split"],
                  scene=roles._digest(p), analysis_only=True, promote=False,
                  gen2_carry=dict(mass=p["mass_kg"]), gen2_stage_three=True)
             for p in panel.allocations(0)]
    pins = [roles._digest(c) for c in cases]
    paths, digests = weights(tmp_path/"old", 9)
    monkeypatch.setattr(roles, "PANELS", (roles._digest(pins),))
    monkeypatch.setattr(roles, "V9", digests)
    monkeypatch.setattr(roles, "V15_RECEIPT", tmp_path/"frozen.json")
    return cases, paths


def test_pretraining_roles(inputs):
    cases, paths = inputs
    rows = roles.expand(cases, paths)
    assert len(rows) == 56 and roles.SEED == panel.SEED
    roles.check_panel(rows)
    for row in rows:
        assert carry._surface_transport(dict(row, boot=True))
        assert row["analysis_only"] and not row["promote"]
    assert "gen2_screen" not in cases[0]
    one = {r["gen2_screen"]: r for r in rows if r["key"] == "WQ"}
    assert set(one) == {"base", "nom226101", "nom226102", "dr226101", "dr226102",
                        "off226101", "off226102"}
    assert "robust" not in one["base"]
    assert one["dr226101"]["robust"] == one["off226101"]["robust"]
    assert one["off226101"]["ablate"] == "off"
    for group in (rows[:-1], [rows[1], *rows[1:]], [cases[0], *rows[1:]]):
        with pytest.raises(ValueError):
            carry.common_plant(group)
    with pytest.raises(ValueError):
        roles.expand(list(reversed(cases)), paths)
    with pytest.raises(ValueError):
        roles.expand(cases, dict(paths, prev226101=paths["dr226101"]))


def test_post_training_uses_v9_for_previous_only(inputs, tmp_path):
    cases, old = inputs
    paths, pins = weights(tmp_path/"new", 15)
    parents = {k: v for k, v in roles.V9.items() if k.startswith("dr")}
    for tag in parents:
        paths["prev"+tag[2:]] = old[tag]
    with pytest.raises(ValueError, match="receipt"):
        roles.expand(cases, paths, version=15)
    receipt = dict(version=15, parents=parents, weights=pins)
    roles.V15_RECEIPT.write_text(json.dumps(receipt))
    rows = roles.expand(cases, paths, version=15)
    assert len(rows) == 72
    roles.check_panel(rows)
    for row in rows:
        carry.validate_role(row, row["gen2_screen"])
    one = {r["gen2_screen"]: r for r in rows if r["key"] == "WE"}
    assert one["prev226102"]["robust"]["sha256"] == roles.V9["dr226102"]
    assert one["off226102"]["robust"]["sha256"] == pins["dr226102"]
    with pytest.raises(ValueError):
        roles.expand(cases, dict(paths, prev226102=paths["dr226102"]), version=15)
    roles.V15_RECEIPT.write_text(json.dumps(dict(receipt, parents={})))
    with pytest.raises(ValueError, match="receipt"):
        carry.validate_role(one["dr226101"], "dr226101")


def test_only_registered_physics_and_roles(inputs):
    cases, paths = inputs
    one = {r["gen2_screen"]: r for r in roles.expand(cases, paths) if r["key"] == "WQ"}
    row = one["dr226101"]
    proof = row["gen2_surface_roles"]
    for change in (dict(boot=False), dict(train_block=0), dict(training_limit=10),
                   dict(promote=True), dict(analysis_only=False), dict(split="A"),
                   dict(gen2_surface={}), dict(n=row["n"]+1), dict(scene="0"*64),
                   dict(gen2_carry={}), dict(credit_version=3), dict(seed=11),
                   dict(ablate="off"), dict(gen2_screen="base"), dict(robust={}),
                   dict(robust=one["nom226101"]["robust"]),
                   dict(robust=one["dr226102"]["robust"]),
                   dict(gen2_surface_roles=dict(proof, index=True)),
                   dict(gen2_surface_roles=dict(proof, seed=roles.SEED+1)),
                   dict(gen2_surface_roles=dict(proof, version=10)),
                   dict(gen2_surface_roles=dict(proof, rows=proof["rows"][::-1]))):
        with pytest.raises(ValueError):
            carry.validate(dict(row, **change))
    with pytest.raises(ValueError):
        carry.validate(dict(one["base"], robust=row["robust"]))
    with pytest.raises(ValueError):
        carry.validate(dict(one["off226101"], ablate="disabled"))
    with pytest.raises(ValueError):
        carry.validate_role(row, "dr226102")
    with pytest.raises(ValueError):
        roles.expand(cases, dict(paths, dr226101=paths["dr226102"]))


def test_checkpoint_cannot_self_certify(inputs):
    cases, paths = inputs
    row = next(row for row in roles.expand(cases, paths) if row["gen2_screen"] == "nom226101")
    path = paths["nom226101"]
    path.unlink()
    pin = actor.save(path, np.zeros(actor.SHAPE), np.zeros(actor.SHAPE), updates=8)
    changed = dict(row, robust=dict(row["robust"], sha256=pin))
    with pytest.raises(ValueError, match="checkpoint"):
        carry.validate(changed)
    roles.V9["nom226101"] = pin
    with pytest.raises(ValueError, match="version"):
        roles.expand(cases, paths)
