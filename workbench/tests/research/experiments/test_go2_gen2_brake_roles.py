"""The worker can replay only audited, ordered public H 500 g brake comparisons."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_brake_roles as roles


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data, sort_keys=True, indent=2))
    return _hash(path)


def _sums(path, pairs):
    return _save(path, "".join(f"{pin}  {name}\n" for name, pin in pairs.items()))


@pytest.fixture
def study(tmp_path, monkeypatch):
    base = tmp_path/"base"
    top = tmp_path/"field"
    kit = base/"v2-pair787"
    setup = base/"v2-brake780"
    parents, children, paths = {}, {}, {}
    cases = [dict(name=f"row-{i}-{key}", key=key, path="D2", split=split, n=410+j,
                  gen2_carry=dict(expected=dict(mode="H", payload=dict(mass_kg=.5))))
             for i, split in enumerate(("A", "open")) for j, key in enumerate(roles.KEYS)]
    public = base/"v2-panel782/public.json"
    pin = _save(public, cases)
    monkeypatch.setattr(roles, "PUBLIC", pin)
    monkeypatch.setattr(roles, "ROW_DIGEST", roles._digest([roles._digest(c) for c in cases]))
    seeds = {s:{} for s in roles.SEEDS}
    plans, review, scenes = {}, {}, {}
    for j, tag in enumerate(roles.V9):
        seed = tag[-6:]
        x = np.full(actor.SHAPE, j*.01)
        parent = tmp_path/f"{tag}-v9.npz"
        parents[tag] = actor.save(parent, x, x, 9)
        if tag.startswith("dr"):
            paths["prev"+seed] = parent
        job = top/("jobs-brake780-"+tag)/"optimized"
        trials = job/"work/trials"
        (trials/"results").mkdir(parents=True)
        child = trials/"results"/f"{tag}-v10.npz"
        x[actor.BRAKE] += .1
        children[tag] = actor.save(child, x, x, 10)
        paths[tag] = child
        plan = top/("brake780-"+tag)/"plans/d2.json"
        plans[str(plan)] = _save(plan, dict(branch=tag))
        manifest = job/"manifest.json"
        seeds[seed][str(manifest)] = _save(manifest, dict(complete=True, branch=tag))
        receipt = trials/"receipt.json"
        seeds[seed][str(receipt)] = _save(receipt, dict(accepted=True, files={child.name:children[tag]}))
        scenes[tag] = [roles._digest([tag, key]) for key in roles.KEYS]
        report = dict(branch=tag, parent=parents[tag], output=children[tag], scenes=scenes[tag],
                      account=dict(executed_ticks=11520), gradient=dict(update=10, steps=11520),
                      pairs={k:dict(first_load_tick=404) for k in roles.KEYS},
                      brake_change=.02, plan=plans[str(plan)], manifest=_hash(manifest),
                      training_only=True, promote=False)
        name = tag+".json"
        review[name] = seeds[seed][name] = _save(kit/name, report)
    monkeypatch.setattr(roles, "V9", parents)
    for seed, sums in seeds.items():
        review[seed+".ok"] = _sums(kit/(seed+".ok"), sums)
    registration = _save(setup/"registered.json", dict(parents=parents, scenes=scenes))
    monkeypatch.setattr(roles, "REGISTRATION", registration)
    preflight = _sums(setup/"preflight.ok", dict(plans, **{"registered.json":registration}))
    monkeypatch.setattr(roles, "PREFLIGHT", preflight)
    review["../v2-brake780/preflight.ok"] = preflight
    review["files.sha256"] = _sums(kit/"files.sha256", {"audit.py":_save(kit/"audit.py", "audit")})
    monkeypatch.setattr(roles, "AUDIT_FILES", review["files.sha256"])
    review["status.json"] = _save(kit/"status.json", dict(
        controller="plant738", next_trial="paired_public_screen", parent=parents,
        training_only=True, promote=False, ticks=46080, paired_scenes=32, weights=children))
    _save(kit/"chain.rc", "0\n")
    review_pin = _sums(kit/"review.ok", review)
    args = dict(base=base, top=top, review_sha256=review_pin, public=public, public_sha256=pin)
    receipt = tmp_path/"go2_gen2_brake_v10.json"
    monkeypatch.setattr(roles, "RECEIPT", receipt)
    _save(receipt, roles.freeze(**args))
    return SimpleNamespace(**args, args=args, kit=kit, weights=paths, cases=cases, receipt=receipt)


def test_signed_training_proof_required(study):
    for file in [study.public, study.kit/"chain.rc", study.kit/"review.ok", study.kit/"status.json",
                 study.kit/"226102.ok", study.kit/"audit.py", study.kit/"dr226101.json",
                 study.base/"v2-brake780/registered.json", study.weights["nom226101"],
                 study.top/"brake780-dr226102/plans/d2.json",
                 study.top/"jobs-brake780-nom226102/optimized/work/trials/receipt.json"]:
        original = file.read_bytes()
        file.write_bytes(original+b" ")
        with pytest.raises(ValueError):
            roles.freeze(**study.args)
        file.write_bytes(original)
    with pytest.raises(ValueError):
        roles.freeze(**(study.args | {"review_sha256":"0"*64}))
    study.receipt.unlink()
    with pytest.raises(ValueError):
        roles.expand(study.cases[:8], study.weights)


def test_two_public_panels_and_separate_controls(study):
    for start in (0, 8):
        half = study.cases[start:start+8]
        dr = {t:study.weights[t] for t in ("dr226101", "dr226102")}
        first = roles.expand(half, dr)
        assert len(first) == 16
        assert [r["key"] for r in first[::2]] == list(roles.KEYS)
        for c in first:
            assert c["robust"]["path"].endswith("-v10.npz") and "ablate" not in c
            roles.check_role(dict(c, boot=True), c["gen2_screen"])
        combined = roles.expand(half, study.weights, batch="all")
        assert len(combined) == 72
        first_group = {r["gen2_screen"]:r for r in combined[:9]}
        assert "robust" not in first_group["base"]
        for seed in roles.SEEDS:
            assert first_group["off"+seed]["ablate"] == "off"
            assert first_group["off"+seed]["robust"] == first_group["dr"+seed]["robust"]
            assert first_group["prev"+seed]["robust"]["path"].endswith(f"dr{seed}-v9.npz")
            assert first_group["nom"+seed]["robust"]["path"].endswith(f"nom{seed}-v10.npz")
        assert len(roles.expand(half, study.weights, batch="controls")) == 56
        assert len(roles.expand(half, study.weights, batch="off_prev")) == 32
        assert all("gen2_screen" not in c for c in half)


def test_panel_membership_and_actor_aliases(study, tmp_path):
    first, second = study.cases[:8], study.cases[8:]
    for wrong in (first[::-1], first[:-1], study.cases, first[:7]+second[7:]):
        with pytest.raises(ValueError):
            roles.expand(wrong, study.weights)
    rows = roles.expand(first, study.weights, batch="all")
    other = roles.expand(second, study.weights, batch="all")
    for bad in (rows[:-1], rows[::-1], rows[:8]+rows[9:]+rows[8:9], other[:9]+rows[9:],
                [dict(rows[0], boot=True), *rows[1:]]):
        with pytest.raises(ValueError):
            roles.check_panel(bad)
    copy = tmp_path/"dr226101-v10.npz"
    copy.write_bytes(study.weights["dr226101"].read_bytes())
    rows[2]["robust"]["path"] = str(copy)
    with pytest.raises(ValueError):
        roles.check_panel(rows)
    copy.unlink()
    copy.symlink_to(study.weights["dr226101"])
    with pytest.raises(ValueError):
        roles.check_role(rows[2], "off226101")


def test_trace_replay_rejects_actor_scene_and_receipt_substitutions(study):
    rows = roles.expand(study.cases[:8], study.weights, batch="all")
    base, dr, off = rows[:3]
    bad = [dict(base, robust=dr["robust"]), dict(dr, boot=False), dict(dr, split="B"),
           dict(dr, gen2_brake_only=True), dict(dr, promote=True), dict(dr, train_block=0),
           dict(dr, robust=dict(dr["robust"], sigma=.12)), dict(dr, robust=rows[7]["robust"]),
           dict(off, ablate="off_decel"), dict(dr, n=dr["n"]+1)]
    changed = deepcopy(dr)
    changed["gen2_carry"]["expected"]["payload"]["mass_kg"] = .25
    for row in [*bad, changed]:
        with pytest.raises(ValueError):
            roles.check_role(row, row["gen2_screen"])
    receipt = json.loads(study.receipt.read_text())
    receipt["weights"]["dr226101"] = "b"*64
    _save(study.receipt, receipt)
    with pytest.raises(ValueError, match="audit decision"):
        roles.expand(study.cases[:8], study.weights)
