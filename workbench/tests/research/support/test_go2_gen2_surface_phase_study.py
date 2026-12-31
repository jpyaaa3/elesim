"""Temporary v9 specimens and signed parent files. Never dispatch a worker."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from workbench.research.experiments import go2_gen2_surface_roles as public
from workbench.research.support import go2_gen2_surface_phase_study as study
from workbench.tests.research.experiments.test_go2_gen2_surface_phase_roles import inputs


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))
    return study.fingerprint(path)


def _sign(path, paths):
    path.write_text("".join(f"{study.fingerprint(path.parent/name)}  {name}\n" for name in paths))
    return study.fingerprint(path)


def test_isolated_carrier_changes_exactly_the_four_imports(monkeypatch):
    raw = (b"# keep go2_gen2_surface_roles here\n"
           b"from go2_gen2_surface_roles import check_panel\n"
           b"from go2_gen2_surface_roles import check_role\n"
           b"from .go2_gen2_surface_roles import check_panel\n"
           b"from .go2_gen2_surface_roles import check_role\n")
    monkeypatch.setattr(study, "ORIGINAL", sha256(raw).hexdigest())
    updated = study.carry(raw)
    assert updated.count(b"go2_gen2_surface_phase_roles") == 4
    assert updated.replace(b"go2_gen2_surface_phase_roles", b"go2_gen2_surface_roles") == raw
    with pytest.raises(ValueError, match="different public carrier"):
        study.carry(raw+b"\n")
    missing = raw.rsplit(b"from ", 1)[0]
    monkeypatch.setattr(study, "ORIGINAL", sha256(missing).hexdigest())
    with pytest.raises(ValueError, match="role imports"):
        study.carry(missing)


def test_bind_only_approved_replacements_gpu_and_weights(inputs, monkeypatch):
    _, paths = inputs
    monkeypatch.setattr(study, "V9", public.V9)
    gpu1, gpu2 = (next(k for k,v in study.GPUS.items() if v == i) for i in (1, 2))
    device = dict(gpu_uuid=gpu2, screen="arc222tip", weights=public.V9)
    before = dict(research={study.CARRY: dict(sha256=study.ORIGINAL)}, engine={"rev": 1})
    files = {study.CARRY: b"isolated", study.CHECKER: b"phase"}
    active = deepcopy(before)
    for name, raw in files.items():
        active["research"][name] = dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
    actors = {k: study.inventory(p) for k,p in paths.items()}
    bundle = study.digest([{**active, **actors}, gpu2, study.IMAGE])
    assert study.binding(active, before, files, paths, device) == dict(device, screen_bundle=bundle)
    for wrong in (dict(device, gpu_uuid=gpu1), dict(device, weights={}), dict(device, screen="other")):
        with pytest.raises(ValueError, match="reference device"):
            study.binding(active, before, files, paths, wrong)
    for wrong in (dict(active, engine={"rev": 2}),
                  dict(active, research={**active["research"], "extra.py": {}})):
        with pytest.raises(ValueError, match="changed physical inputs"):
            study.binding(wrong, before, files, paths, device)
    with pytest.raises(ValueError, match="different v9 actors"):
        study.binding(active, before, files, dict(paths, dr226102=paths["dr226101"]), device)


@pytest.fixture
def prior_tree(tmp_path, inputs, monkeypatch):
    groups, paths = inputs
    monkeypatch.setattr(study, "V9", public.V9)
    cases = groups[3]
    tag = "v9probe264toe259f3"
    work, job = tmp_path/tag, tmp_path/("jobs-"+tag)
    folder = tmp_path/"v2-role265"
    folder.mkdir()
    (folder/"run.rc").write_text("0\n")
    _save(work/"plans/public.json", cases)
    plan_pin = _save(work/"plans/d2.json", public.expand(cases, paths, version=9))
    records = {}
    for actor in ("dr226101", "off226101", "dr226102", "off226102"):
        records[actor] = {}
        for c in cases:
            name = c["name"]
            row = records[actor][name] = dict(passed=actor.startswith("off") or c["key"] != "AQ")
            if c["key"] == "AQ":
                path = job/f"optimized/work/trials/results/{actor}-{name}.npz"
                row["sha256"] = _save(path, [actor, name])
    prior = dict(panel=3, version=9, weights=public.V9, training=False, promote=False,
                 analysis_only=True, plan=plan_pin, records=dict(friction_load_arm=records))

    def seal():
        _save(job/"transport.json", prior)
        _sign(folder/"probe3.ok", (f"../{tag}/plans/public.json", f"../{tag}/plans/d2.json",
                                    f"../jobs-{tag}/transport.json"))
        pin = _sign(folder/"review.ok", ["probe3.ok"])
        monkeypatch.setattr(study, "REVIEW", pin)

    seal()
    return cases, paths, job, prior, seal


def test_two_seed_parent_requires_intact_dr_and_off_originals(tmp_path, prior_tree):
    cases, paths, job, prior, _ = prior_tree
    checked, plan, previous = study.prior(tmp_path, 3, paths)
    assert checked == cases and previous == prior
    assert [(row["gen2_screen"], row["ablate"]) for row in plan] == [
        (actor, mask) for actor in ("dr226101", "dr226102") for mask in study.MASKS]
    for actor in ("dr226101", "off226102"):
        raw = job/f"optimized/work/trials/results/{actor}-surface3-carry-3-AQ.npz"
        data = raw.read_bytes()
        raw.write_bytes(data+b"x")
        with pytest.raises(ValueError, match="fingerprint"):
            study.prior(tmp_path, 3, paths)
        raw.write_bytes(data)
    (job/"transport.json").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        study.prior(tmp_path, 3, paths)


def test_reject_other_failure_even_with_matching_receipts(tmp_path, prior_tree):
    _, paths, _, prior, seal = prior_tree
    records = prior["records"]["friction_load_arm"]
    for actor, key, status in (("dr226102", "SE", False), ("off226101", "AQ", False),
                               ("dr226101", "AQ", True)):
        row = records[actor][f"surface3-carry-3-{key}"]
        row["passed"] = status
        seal()
        with pytest.raises(ValueError, match="unregistered loss"):
            study.prior(tmp_path, 3, paths)
        row["passed"] = not status
    prior["promote"] = True
    seal()
    with pytest.raises(ValueError, match="unverified parent"):
        study.prior(tmp_path, 3, paths)
