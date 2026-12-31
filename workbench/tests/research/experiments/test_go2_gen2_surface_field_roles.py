"""Exercise the isolated worker with synthetic rows and temporary checkpoints."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_surface_field_roles as field
from workbench.research.experiments import go2_gen2_surface_roles as public


TRIAL = "dev3Afriction_load_arm0"


def _rows(split, stratum, index):
    loaded = stratum == "friction_load_arm"
    kind = "carry" if loaded else stratum
    for key in field.KEYS:
        row = dict(name=f"surface3-{split}-{kind}-{index}-{key}", key=key,
                   split=split, seed=42 if split == "A" else 43, stratum=stratum,
                   path="D2", gen2_surface_field=True, analysis_only=True, promote=False,
                   gen2_surface=dict(before=.5, after=.8), n=490)
        if loaded:
            row["gen2_carry"] = dict(expected=dict(mode="GHGH"[index]))
        if stratum == "friction_reverse":
            row["switch"] = [[220, [.8, 0., -.8]]]
        yield row


def _panel(cases):
    return public._digest([public._digest(c) for c in cases])


@pytest.fixture
def registration(tmp_path, monkeypatch):
    paths, parents, weights = {}, {}, {}
    for i, key in enumerate(public.V9):
        w = np.full(actor.SHAPE, (i+1)/100.)
        paths[key] = tmp_path/f"{key}-v15.npz"
        weights[key] = actor.save(paths[key], w, np.zeros_like(w), updates=15)
        if key.startswith("dr"):
            old = tmp_path/f"{key}-v9.npz"
            paths["prev"+key[2:]] = old
            parents[key] = actor.save(old, -w, np.zeros_like(w), updates=9)
    proof = tmp_path/public.V15_RECEIPT.name
    proof.write_text(json.dumps(dict(version=15, parents=parents, weights=weights)))
    monkeypatch.setattr(public, "V9", dict(public.V9, **parents))
    monkeypatch.setattr(public, "V15_RECEIPT", proof)
    jobs = {f"dev3{split}{kind}{i}": list(_rows(split, kind, i))
            for split in ("A", "B") for kind in ("friction", "friction_reverse", "friction_load_arm")
            for i in range(4)}
    pins = dict(weights, **{"prev"+tag[2:]: pin for tag, pin in parents.items()})
    record = dict(stage=3, version=15, registration_sha256="a"*64,
                  weights_sha256=public._digest(pins),
                  panels={job: _panel(cases) for job, cases in jobs.items()})
    receipt = tmp_path/field.FIELD_RECEIPT.name
    receipt.write_text(json.dumps(record))
    monkeypatch.setattr(field, "FIELD_RECEIPT", receipt)
    return jobs, paths, record


def test_all_synthetic_field_panels_round_trip(registration):
    jobs, paths, record = registration
    assert len(jobs) == 24
    for job, cases in jobs.items():
        before = deepcopy(cases)
        rows = json.loads(json.dumps(field.expand(cases, paths, trial=job)))
        assert len(rows) == len({r["name"] for r in rows}) == 72 and cases == before
        field.check_panel(rows)
        field.check_panel([dict(c, boot=True) for c in rows])
        for i, case in enumerate(cases):
            group = {c["gen2_screen"]: c for c in rows[9*i:9*i+9]}
            assert set(group) == {"base", "off226101", "off226102", *paths}
            assert "robust" not in group["base"]
            for label, row in group.items():
                assert row["name"] == label+"-"+case["name"]
                assert all(row[k] == v for k, v in case.items() if k != "name")
                proof = row["gen2_field_roles"]
                assert proof["trial"] == job and proof["registration_sha256"] == record["registration_sha256"]
                assert ("ablate" in row) == label.startswith("off")
                if label in paths:
                    assert row["robust"]["path"] == str(paths[label])
            for seed in ("226101", "226102"):
                assert group["off"+seed]["robust"] == group["dr"+seed]["robust"]
                assert group["off"+seed]["ablate"] == "off"
                assert group["prev"+seed]["robust"]["sha256"] == public.V9["dr"+seed]


def test_only_registered_ordered_assignments(registration):
    jobs, paths, _ = registration
    cases = jobs[TRIAL]
    for batch in (cases[:-1], cases[::-1], [cases[0], *cases[:-1]],
                  [dict(cases[0], n=1), *cases[1:]], jobs["dev3Bfriction_load_arm0"]):
        with pytest.raises(ValueError):
            field.expand(batch, paths, trial=TRIAL)
    rows = field.expand(cases, paths, trial=TRIAL)
    other = field.expand(jobs["dev3Afriction0"], paths, trial="dev3Afriction0")
    for batch in ([], rows[:-1], [rows[0], *rows], [rows[0], rows[2], rows[1], *rows[3:]],
                  [other[0], *rows[1:]], [dict(rows[0], boot=True), *rows[1:]]):
        with pytest.raises(ValueError):
            field.check_panel(batch)
    with pytest.raises(ValueError):
        field.expand(cases, paths, trial="dev3Afriction_load_arm4")


def test_replay_rejects_actor_or_proof_substitution(registration):
    jobs, paths, _ = registration
    rows = field.expand(jobs[TRIAL], paths, trial=TRIAL)
    group = {r["gen2_screen"]: r for r in rows[:9]}
    for tag, candidate in group.items():
        field.check_role(candidate, tag)
        field.check_role(dict(candidate, boot=True), tag)
    row = group["dr226101"]
    proof = row["gen2_field_roles"]
    for change in (dict(boot=False), dict(boot=1), dict(gen2_screen="dr226102"), dict(name="base"),
                   dict(gen2_surface={}), dict(ablate="off"), dict(robust=group["prev226101"]["robust"]),
                   dict(robust=group["dr226102"]["robust"]), dict(robust=group["nom226101"]["robust"]),
                   *(dict(gen2_field_roles=dict(proof, **d)) for d in
                     (dict(trial="dev3Bfriction_load_arm0"), dict(version=15.), dict(version=9),
                      dict(weights_sha256="0"*64), dict(registration_sha256="1"*64),
                      dict(rows=proof["rows"][::-1]), dict(extra=True)))):
        with pytest.raises(ValueError):
            field.check_role(dict(row, **change), "dr226101")
    with pytest.raises(ValueError):
        field.check_role(row, "dr226102")
    with pytest.raises(ValueError):
        field.check_role(dict(group["base"], robust=row["robust"]), "base")
    with pytest.raises(ValueError):
        field.check_role(dict(group["off226101"], ablate=False), "off226101")
    row["gen2_surface"]["before"] = .9
    assert group["base"]["gen2_surface"] == jobs[TRIAL][0]["gen2_surface"]
    with pytest.raises(ValueError):
        field.check_panel(rows)


def test_disallow_foreign_roles_even_in_a_rehashed_registration(registration):
    jobs, paths, record = registration
    cases = jobs[TRIAL]
    for change in (dict(boot=True), dict(robust={}), dict(ablate="off"), dict(gen2_screen="base"),
                   dict(gen2_surface_roles={}), dict(gen2_free_roles={}), dict(gen2_field_roles={}),
                   dict(train_block=0), dict(gen2_surface_field=1), dict(split="B"), dict(seed=True),
                   dict(seed=888), dict(path="D0"), dict(promote=True), dict(analysis_only=False),
                   dict(stratum="friction"), dict(name="surface3-A-carry-0-DE")):
        batch = [dict(cases[0], **change), *cases[1:]]
        record["panels"][TRIAL] = _panel(batch)
        field.FIELD_RECEIPT.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            field.expand(batch, paths, trial=TRIAL)


def test_require_complete_fixed_worker_inventory(registration, tmp_path):
    jobs, paths, record = registration
    row = field.expand(jobs[TRIAL], paths, trial=TRIAL)[0]
    panels = record["panels"]
    for change in (dict(extra=1), dict(stage=2), dict(version=9), dict(weights_sha256="1"*64),
                   dict(registration_sha256="abc"), dict(registration_sha256="b"*64),
                   dict(panels={TRIAL: panels[TRIAL]}), dict(panels=dict(panels, other="c"*64)),
                   dict(panels=dict(panels, dev3Bfriction3=panels[TRIAL]))):
        field.FIELD_RECEIPT.write_text(json.dumps(dict(record, **change)))
        with pytest.raises(ValueError):
            field.check_role(row, "base")
    field.FIELD_RECEIPT.write_text('{"stage": 3, '+json.dumps(record)[1:])
    with pytest.raises(ValueError):
        field.check_role(row, "base")
    field.FIELD_RECEIPT.unlink()
    with pytest.raises(ValueError):
        field.check_role(row, "base")
    target = tmp_path/"untrusted.json"
    target.write_text(json.dumps(record))
    field.FIELD_RECEIPT.symlink_to(target)
    with pytest.raises(ValueError):
        field.check_role(row, "base")


def test_require_identical_off_and_dr_files_and_exact_branches(registration, tmp_path):
    jobs, paths, _ = registration
    for weights in (dict(paths, off226101=paths["dr226101"]),
                    dict(paths, prev226101=paths["dr226101"]),
                    dict(paths, dr226101=paths["nom226101"])):
        with pytest.raises(ValueError):
            field.expand(jobs[TRIAL], weights, trial=TRIAL)
    rows = field.expand(jobs[TRIAL], paths, trial=TRIAL)
    off = next(r for r in rows if r["gen2_screen"] == "off226101")
    original = paths["dr226101"]
    duplicate = tmp_path/"copy"/original.name
    duplicate.parent.mkdir()
    duplicate.write_bytes(original.read_bytes())
    off["robust"]["path"] = str(duplicate)
    with pytest.raises(ValueError):
        field.check_panel(rows)
    original.write_bytes(b"changed")
    with pytest.raises(ValueError):
        field.check_panel(rows)
