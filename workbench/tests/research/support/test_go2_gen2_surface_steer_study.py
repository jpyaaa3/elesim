"""Public loss receipts and temporary worker trees. No simulator or GPU."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import shutil

import pytest

from workbench.research.experiments import go2_gen2_surface_roles as public
from workbench.research.support import go2_gen2_surface_evidence as evidence
from workbench.research.support import go2_gen2_surface_steer_study as study
from workbench.tests.research.support.test_go2_gen2_surface_phase_study import (
    _save, _sign, inputs, prior_tree,
)


EXPERIMENTS = Path(public.__file__).parent
GPU2, = (uuid for uuid, i in study.GPUS.items() if i == 2)
CARRIER = (b"# go2_gen2_surface_roles in comments must stay intact\n"
           b"if __package__:\n"
           b"    from .go2_gen2_surface_roles import check_role\n"
           b"    from .go2_gen2_surface_roles import check_panel\n"
           b"else:\n"
           b"    from go2_gen2_surface_roles import check_role\n"
           b"    from go2_gen2_surface_roles import check_panel\n")
ACTOR = b"class Actor:\n    pass\n"


def test_public_panel_has_the_two_original_dr_losses_only(tmp_path, prior_tree):
    cases, paths, _, report, _ = prior_tree
    original = public.expand(cases, paths, version=9)
    expected = [row for row in original if row["key"] == "AQ" and row["gen2_screen"].startswith("dr")]
    assert study.panel(tmp_path, 3, paths) == (cases, expected, report)
    assert [r["gen2_screen"] for r in expected] == ["dr226101", "dr226102"]
    assert all("ablate" not in row for row in expected)


def test_panel_rechecks_parent_receipt_and_target_assignment(tmp_path, prior_tree, monkeypatch):
    _, paths, job, _, _ = prior_tree
    with monkeypatch.context() as patch:
        patch.setattr(study, "TARGETS", {3: ("AQ", ("dr226102",))})
        with pytest.raises(ValueError, match="public losses"):
            study.panel(tmp_path, 3, paths)
    (job/"optimized/work/trials/results/off226101-surface3-carry-3-AQ.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        study.panel(tmp_path, 3, paths)


@pytest.fixture
def donor(tmp_path, monkeypatch):
    parent = tmp_path/study.phase.parent(3)/evidence.PATHS["research"]
    parent.mkdir(parents=True)
    (parent/study.phase.CARRY).write_bytes(CARRIER)
    (parent/study.ACTOR).write_bytes(ACTOR)
    monkeypatch.setattr(study.phase, "ORIGINAL", sha256(CARRIER).hexdigest())
    monkeypatch.setattr(study, "PARENT", sha256(ACTOR).hexdigest())
    return parent


def test_source_change_is_limited_to_four_imports_and_one_actor_wrapper(donor):
    baseline = study.sources(donor, EXPERIMENTS, limited=False)
    limited = study.sources(donor, EXPERIMENTS, limited=True)
    assert set(baseline) == {study.phase.CARRY, study.CHECKER}
    expected = CARRIER.replace(b"go2_gen2_surface_roles import", b"go2_gen2_surface_steer_roles import")
    assert baseline[study.phase.CARRY] == expected
    assert baseline[study.CHECKER] == (EXPERIMENTS/study.CHECKER).read_bytes()
    assert limited == {**baseline, study.ACTOR: ACTOR+study.WRAP,
                       study.WINDOW: (EXPERIMENTS/study.WINDOW).read_bytes()}
    assert (donor/study.ACTOR).read_bytes() == ACTOR
    assert (donor/study.phase.CARRY).read_bytes() == CARRIER
    assert not (donor/study.WINDOW).exists()


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("name", [study.ACTOR, study.phase.CARRY, study.WINDOW])
def test_reject_changed_or_previously_wrapped_parent(donor, name, limited):
    (donor/name).write_bytes(b"unexpected = True\n")
    with pytest.raises(ValueError):
        study.sources(donor, EXPERIMENTS, limited=limited)


@pytest.mark.parametrize("value", [0, 1, "limited", None])
def test_explicit_arm_selection_required(donor, value):
    with pytest.raises(ValueError, match="steering choice"):
        study.sources(donor, EXPERIMENTS, limited=value)


@pytest.fixture
def specimen(tmp_path, donor, inputs, monkeypatch):
    _, paths = inputs
    monkeypatch.setattr(study, "V9", public.V9)
    monkeypatch.setattr(evidence, "V9", public.V9)
    reference = tmp_path/study.phase.parent(3)
    for kind, rel in evidence.PATHS.items():
        if kind != "research":
            _save(reference/rel/"specimen.json", dict(source=kind))
    for tag, path in paths.items():
        copy = tmp_path/f"jobs-upper112-edge-{tag}/optimized/work/trials/results/{tag}-v9.npz"
        copy.parent.mkdir(parents=True)
        shutil.copyfile(path, copy)
    original = study.worker_inputs(reference)
    actors = {tag: study.inventory(path) for tag, path in paths.items()}
    bundle = study.digest([{**original, **actors}, GPU2, study.IMAGE])
    device = dict(gpu_uuid=GPU2, weights=public.V9, screen="arc222tip", screen_bundle=bundle)
    receipt = tmp_path/"v2-role265/preflight.ok"
    _save(receipt.parent/"toe259f.json", device)
    monkeypatch.setattr(evidence, "PUBLIC", _sign(receipt, ["toe259f.json"]))

    def prepare(limited):
        files = study.sources(donor, EXPERIMENTS, limited=limited)
        work = tmp_path/("limited" if limited else "control")
        shutil.copytree(reference, work)
        for name, body in files.items():
            (work/evidence.PATHS["research"]/name).write_bytes(body)
        return work, files, study.worker_inputs(work)

    return original, device, actors, paths, prepare


def test_both_proofs_use_gpu1_with_unchanged_plant_and_checkpoint_bytes(tmp_path, specimen):
    original, device, actors, paths, prepare = specimen
    pins = set()
    for limited in (False, True):
        work, files, active = prepare(limited)
        expected = study.digest([{**active, **actors}, study.GPU, study.IMAGE])
        actual = study.proof(tmp_path, work, 3, EXPERIMENTS, paths, limited=limited)
        assert actual == study.binding(active, original, files, paths, device, limited=limited)
        assert actual == dict(device, gpu_uuid=study.GPU, screen="bow223tip", screen_bundle=expected)
        assert study.GPUS[actual["gpu_uuid"]] == 1
        pins.add(expected)
        with pytest.raises(ValueError, match="probe sources"):
            study.binding(active, original, files, paths, device, limited=not limited)
    assert len(pins) == 2 and device["screen_bundle"] not in pins


@pytest.mark.parametrize("limited", [False, True])
def test_binding_rejects_wrong_device_extra_worker_edits_or_substituted_actors(specimen, limited):
    original, device, _, paths, prepare = specimen
    _, files, active = prepare(limited)
    for wrong in (dict(device, weights={}), dict(device, screen="bow223tip"),
                  dict(device, gpu_uuid=study.GPU)):
        with pytest.raises(ValueError, match="public reference"):
            study.binding(active, original, files, paths, wrong, limited=limited)
    swapped = dict(paths, dr226102=paths["dr226101"])
    with pytest.raises(ValueError, match="different v9 actors"):
        study.binding(active, original, files, swapped, device, limited=limited)
    changed = deepcopy(active)
    changed["research"][study.ACTOR]["sha256"] = study.digest("another actor")
    for wrong in (changed, dict(active, sim_yaml={}), dict(active, engine={}),
                  dict(active, research={**active["research"], "extra.py": {}})):
        with pytest.raises(ValueError, match="unapproved change"):
            study.binding(wrong, original, files, paths, device, limited=limited)
    with pytest.raises(ValueError, match="probe sources"):
        study.binding(active, original, dict(files, extra=b"pass"), paths, device, limited=limited)


def test_proof_rechecks_installed_sources_and_signed_gpu2_reference(tmp_path, specimen):
    _, _, _, paths, prepare = specimen
    work, _, _ = prepare(True)
    window = work/evidence.PATHS["research"]/study.WINDOW
    window.write_bytes(window.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="unapproved change"):
        study.proof(tmp_path, work, 3, EXPERIMENTS, paths, limited=True)
    (tmp_path/"v2-role265/toe259f.json").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        study.proof(tmp_path, work, 3, EXPERIMENTS, paths, limited=True)
