"""Synthetic file trees only. The worker installer must never launch a job."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from workbench.research.analysis import go2_gen2_surface_screen as screen
from workbench.research.support import go2_gen2_surface_keep_worker as worker
from workbench.research.support.go2_gen2_stage_two_dispatch import physical_inputs


def _file(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True))
    return worker.fingerprint(path)


@pytest.fixture
def study(tmp_path, monkeypatch):
    source = tmp_path/"go2-gen2-v2"
    root = tmp_path/"go2-gen2-v2-keep301"
    field = tmp_path/"go2-gen2-v2-field248"
    old = source/"v9probe264toe259f0"
    ex = old/worker.PATHS["research"]
    for key, path in worker.PATHS.items():
        if key != "research":
            _file(old/path, "GPU2" if key == "engine" else key)
    for name in (worker.TRIAL, worker.CARRY, "go2_gen2_run.py", "go2_gen2_surface_roles.py"):
        _file(ex/name, "public/"+name)
    _file(old/"plans/d2.json", "not part of a new worker")
    _file(field/"engine-input", "GPU1")
    root.mkdir()
    (root/"engine-input").symlink_to(field/"engine-input")
    baseline = worker.worker_inputs(old)
    gpu1, gpu2 = (next(k for k, v in worker.GPUS.items() if v == i) for i in (1, 2))
    prior = dict(screen="arc222tip", gpu_uuid=gpu2)
    changes = {name: ("retention/"+name).encode()
               for name in (worker.CARRY, worker.TRIAL, worker.KEEP_ROLES)}

    def replacements(experiments, free, *, tag):
        assert tag == "toe259f"
        assert experiments == worker._EXPERIMENTS and free == source/"v2-free274"
        return changes.copy()

    def specimen(folder, tag):
        assert folder == source and tag == "toe259f"
        return baseline, prior

    monkeypatch.setattr(worker, "sources", replacements)
    monkeypatch.setattr(worker, "specimen", specimen)
    paths = {tag: str(source/(tag+".npz")) for tag in worker.ACTORS}
    weights = {tag: _file(Path(path), tag) for tag, path in paths.items()}
    parents = {"dr"+k[4:]: v for k, v in weights.items() if k.startswith("prev")}
    monkeypatch.setattr(screen, "V9", {**screen.V9, **parents})
    monkeypatch.setattr(screen, "PARENTS", {"prev"+k[2:]: v for k, v in parents.items()})
    record = dict(version=15, parents=parents, weights={k: weights[k] for k in screen.V9})
    _file(source/"v2-cert271"/worker.RECORD, record)
    _file(root/worker.RECORD, record)

    def actors(folder, tag):
        assert folder == source and tag == "toe259f"
        return paths

    monkeypatch.setattr(worker, "actors", actors)

    # Give GPU1 a different engine and previous controller. All other
    # non-research inputs must match the public specimen byte for byte.
    job = field/"jobs-first248arm"
    run = job/"optimized"
    _file(run/"work/trials/engine.json", dict(native=worker.NATIVE))
    approved = deepcopy(baseline)
    approved["engine"] = worker.inventory(field/"engine-input")
    approved["research"] = {"older-controller.py": {"bytes": 123, "sha256": "e"*64}}
    approved.update({k: worker.inventory(Path(p)) for k, p in paths.items()})
    bundle = worker.digest([approved, gpu1, worker.IMAGE])
    plan = _file(field/"first248arm/plans/d2.json", "original")
    approved["cases"] = worker.inventory(field/"first248arm/plans/d2.json")
    meta = dict(accepted=True, complete=True, inputs=approved,
                executor=dict(gpu_uuid=gpu1, roles=dict(sim=dict(image_id=worker.IMAGE))))
    _file(run/"manifest.json", meta)
    transport = _file(job/"transport.json", dict(trial="first248arm", public_only=True, promote=False,
                                               plan=plan, weights=weights))
    decision = _file(field/"first248arm-decision.json",
                     dict(inputs={"first248arm": transport}, weights=weights))
    approval = dict(stage=2, criteria_version=2, screen="first248arm", gpu_uuid=gpu1,
                    registration_sha256=worker.FIELD_REGISTRATION, eligible=True, promote=False,
                    weights=weights, screen_sha256=decision, screen_bundle=bundle)
    monkeypatch.setattr(worker, "APPROVAL", _file(field/"select/approval.json", approval))

    def verify(folder):
        assert folder == run
        return worker.read(folder/"manifest.json")

    monkeypatch.setattr(worker, "verify", verify)
    panels, plans = {}, {}
    for i in range(3):
        trial = f"keep3-{i:03d}"
        cases = [dict(name=f"synthetic-{i}", n=i+300)]
        panels[trial] = worker._digest([worker._digest(c) for c in cases])
        if i < 2:
            plans[trial] = _file(root/trial/"plans/public.json", cases)
        else:
            # An unopened sibling is deliberately unavailable.
            plans[trial] = "d"*64
    manifest = dict(stage=3, criteria_version=2, version=15, controller="toe259f", weights=weights,
                    promote=False, final_accepted=False, panels=panels, plans=plans)
    pin = _file(root/"registration.json", manifest)
    receipt = _file(root/worker.RECEIPT, worker._worker_record(manifest, pin))
    return SimpleNamespace(source=source, root=root, field=field, prior=prior, gpu1=gpu1, gpu2=gpu2,
                           ex=ex, old=old, baseline=baseline, work=root/"keep3-000", paths=paths,
                           run=run, meta=meta, pin=pin, receipt=receipt, changes=changes,
                           manifest=manifest, weights=weights)


def _install(s, trial="keep3-000"):
    return worker.install(s.source, s.root, trial)


def _unpublished(s):
    assert set(s.work.iterdir()) == {s.work/"plans"}
    assert not list(s.root.glob(".keep3-*"))
    assert worker.worker_inputs(s.old) == s.baseline


def test_exact_five_private_files_two_trials_share_one_dispatch_bundle(study):
    s = study
    old = {p.name: p.stat().st_ino for p in s.ex.iterdir()}
    public = s.work/"plans/public.json"
    original = public.stat().st_ino
    proof = _install(s)
    assert proof == _install(s, "keep3-001")
    assert proof == dict(screen="first248arm", gpu_uuid=s.gpu1, controller="toe259f",
                         registration_sha256=s.pin, receipt_sha256=s.receipt, weights=s.weights,
                         screen_bundle=proof["screen_bundle"])
    for path in (s.work, s.root/"keep3-001"):
        inputs = physical_inputs(path, s.paths, proof)
        assert set(inputs) == set(worker.PATHS) | set(s.paths)
        assert inputs["engine"] == str(s.field/"engine-input")
        assert set(path.iterdir()) == {path/k for k in ("plans", "payload", "workbench")}
        assert set((path/"plans").iterdir()) == {path/"plans/public.json"}
    assert public.stat().st_ino == original
    assert {p.name: p.stat().st_ino for p in s.ex.iterdir()} == old
    assert worker.worker_inputs(s.old) == s.baseline
    folder = s.work/worker.PATHS["research"]
    files = worker.inventory(folder)
    prior = s.baseline["research"]
    assert {k for k in files if files[k] != prior.get(k)} == {
        worker.TRIAL, worker.CARRY, worker.KEEP_ROLES, worker.RECORD, worker.RECEIPT}
    for name, data in s.changes.items():
        assert (folder/name).read_bytes() == data
        assert (folder/name).stat().st_nlink == 1
    for name in (worker.RECORD, worker.RECEIPT):
        assert (s.root/name).read_bytes() == (folder/name).read_bytes()
        assert not (s.root/name).samefile(folder/name)
    assert (s.ex/"go2_gen2_run.py").samefile(folder/"go2_gen2_run.py")
    with pytest.raises(ValueError, match="already staged"):
        _install(s)
    assert worker.inventory(folder) == files


@pytest.mark.parametrize("change", [
    "approval", "decision", "transport", "manifest", "executor", "image", "engine", "native",
    "public_gpu", "payload", "trial", "script", "path", "actor", "receipt", "v15", "case",
    "panel", "captured", "indirect", "registration",
])
def test_partial_or_mismatched_inputs_never_published(study, change):
    s = study
    trial = s.work.name
    if change == "approval":
        _file(s.field/"select/approval.json", {})
    elif change == "decision":
        _file(s.field/"first248arm-decision.json", {})
    elif change == "transport":
        _file(s.run.parent/"transport.json", {})
    elif change == "manifest":
        _file(s.run/"manifest.json", dict(s.meta, accepted=False))
    elif change == "executor":
        s.meta["executor"]["gpu_uuid"] = s.gpu2
        _file(s.run/"manifest.json", s.meta)
    elif change == "image":
        s.meta["executor"]["roles"]["sim"]["image_id"] = "wrong"
        _file(s.run/"manifest.json", s.meta)
    elif change == "engine":
        (s.root/"engine-input").unlink()
        (s.root/"engine-input").symlink_to(s.source/"engine-input")
    elif change == "native":
        _file(s.run/"work/trials/engine.json", dict(native="wrong"))
    elif change == "public_gpu":
        s.prior["gpu_uuid"] = s.gpu1
    elif change == "payload":
        s.baseline["model"]["."]["sha256"] = "9"*64
    elif change == "trial":
        trial = "../keep3-000"
    elif change == "script":
        s.changes[worker.TRIAL] = (s.ex/worker.TRIAL).read_bytes()
    elif change == "path":
        s.changes["../payload.py"] = b"extra"
    elif change == "actor":
        _file(Path(s.paths["dr226101"]), "changed")
    elif change == "receipt":
        _file(s.root/worker.RECEIPT, {})
    elif change == "v15":
        _file(s.root/worker.RECORD, {})
    elif change == "case":
        _file(s.work/"plans/public.json", [{"name": "replaced"}])
    elif change == "panel":
        s.manifest["panels"][trial] = "a"*64
        pin = _file(s.root/"registration.json", s.manifest)
        _file(s.root/worker.RECEIPT, worker._worker_record(s.manifest, pin))
    elif change == "captured":
        (s.root/"jobs-keep3-000").mkdir()
    elif change == "indirect":
        original = s.ex.rename(s.source/"original")
        s.ex.symlink_to(original, target_is_directory=True)
    else:
        _file(s.root/"registration.json", dict(s.manifest, promote=True))
    before = worker.worker_inputs(s.old)
    with pytest.raises(ValueError):
        _install(s, trial)
    assert worker.worker_inputs(s.old) == before
    assert set(s.work.iterdir()) == {s.work/"plans"}
    assert not list(s.root.glob(".keep3-*"))


def test_failed_publication_rolls_back_both_trees_and_releases_lock(study, monkeypatch):
    s = study
    rename = Path.rename

    def fail(path, target):
        if target == s.work/"workbench":
            raise OSError("synthetic publication failure")
        return rename(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail)
        with pytest.raises(OSError, match="synthetic publication"):
            _install(s)
    _unpublished(s)
    assert _install(s)["gpu_uuid"] == s.gpu1


def test_changed_registration_during_staging_never_published(study, monkeypatch):
    s = study
    prepare = worker._prepare

    def change(*args):
        prepare(*args)
        _file(s.root/worker.RECEIPT, {})

    monkeypatch.setattr(worker, "_prepare", change)
    with pytest.raises(ValueError, match="registration"):
        _install(s)
    _unpublished(s)


@pytest.mark.parametrize("tag,ledger,pins", [
    ("toe370", "v2-bank372", worker.BUFFER_PREFLIGHT),
    ("toe413", "v2-bank415", worker.JOINT_PREFLIGHT),
])
def test_replacement_requires_matching_ledger_hardware_and_promotion(study, monkeypatch, tag, ledger, pins):
    s = study
    profile = worker.replay_for(tag)
    field = s.source.with_name("go2-gen2-v2-"+profile.prior)
    registration = _file(field/"registration.json", dict(replacements=40))
    job = field/("jobs-"+profile.screen)
    run = job/"optimized"
    _file(run/"work/trials/engine.json", dict(native=worker.NATIVE))
    meta = deepcopy(s.meta)
    meta["executor"]["gpu_uuid"] = s.gpu2
    physical = {k: v for k, v in meta["inputs"].items() if k != "cases"}
    bundle = worker.digest([physical, s.gpu2, worker.IMAGE])
    plan = meta["inputs"]["cases"]["."]["sha256"]
    transport = _file(job/"transport.json", dict(trial=profile.screen, public_only=True,
                                                 promote=False, weights=s.weights, plan=plan))
    decision = _file(field/(profile.screen+"-decision.json"),
                     dict(inputs={profile.screen: transport}, weights=s.weights))
    approval = dict(stage=2, criteria_version=2, screen=profile.screen, gpu_uuid=s.gpu2,
                    registration_sha256=registration, eligible=True, promote=False,
                    weights=s.weights, screen_sha256=decision, screen_bundle=bundle)
    pin = _file(field/"select/approval.json", approval)
    identity = _file(s.source/"identity.json", approval)
    manifest = dict(approval_sha256=pin, promotion_sha256="b"*64)

    def review(root, select, folder, digest):
        assert (root, select, folder, digest) == (field, field/"select", s.source/profile.seal, pin)
        return approval, "b"*64

    def bank(root, name, preflight):
        assert (root, name, preflight) == (s.source, ledger, pins)
        return registration

    def verify(path):
        assert path == run
        return meta

    monkeypatch.setattr(worker, "_replacement_registration", bank)
    monkeypatch.setattr(worker, "_review", review)
    monkeypatch.setattr(worker, "verify", verify)
    monkeypatch.setitem(worker.FIELD_BRAKES, profile.study.brake,
                        SimpleNamespace(identity="identity.json", identity_sha256=identity))
    assert worker._reference(s.source, profile, manifest) == (s.gpu2, meta["inputs"])
    with pytest.raises(ValueError, match="different buffer reference"):
        worker._reference(s.source, profile, dict(manifest, promotion_sha256="a"*64))
    approval["gpu_uuid"] = s.gpu1
    with pytest.raises(ValueError, match="different buffer reference"):
        worker._reference(s.source, profile, manifest)
