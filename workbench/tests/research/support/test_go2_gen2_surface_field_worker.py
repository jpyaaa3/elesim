"""Stage synthetic file trees without registering or launching any scenes."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from workbench.research.support import go2_gen2_surface_field_inventory as inventory
from workbench.research.support import go2_gen2_surface_field_registration as registration
from workbench.research.support import go2_gen2_surface_field_worker as worker


def _file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))
    return inventory.fingerprint(path)


@pytest.fixture(params=["toe259f", "toe370"])
def sample(tmp_path, monkeypatch, request):
    root, run = tmp_path/"public", tmp_path/"field"
    tag = request.param
    study = worker.STUDIES[tag]
    old = root/study.public
    ex = old/inventory.PATHS["research"]
    for key, path in inventory.PATHS.items():
        if key != "research":
            _file(old/path, key)
    for name in (inventory.CARRY, inventory.TRIAL, "go2_gen2_run.py", "go2_gen2_surface_roles.py",
                 "go2_gen2_surface_rail.py", "go2_gen2_physics.py", "go2_gen2_pitch_support.py"):
        _file(ex/name, "old/"+name)
    _file(old/"plans/d2.json", "old plan must remain outside the field worker")
    _file(run/"engine-input", "engine")
    baseline = inventory.worker_inputs(old)
    prior = dict(screen=study.screen, gpu_uuid=next(k for k, v in inventory.GPUS.items() if v == study.gpu))

    def specimen(folder, selection):
        assert folder == root and selection == tag
        return baseline, prior

    def trial(folder, selection):
        assert folder == root/study.free and selection == tag
        return b"synthetic field trial"

    monkeypatch.setattr(inventory, "specimen", specimen)
    monkeypatch.setattr(worker, "trial_source", trial)
    monkeypatch.setitem(inventory.FIELD, "plain.py", sha256(b"synthetic field trial").hexdigest())
    actors = {name: str(root/(name+".npz")) for name in (*inventory.V9, "prev226101", "prev226102")}
    weights = {key: _file(Path(path), key) for key, path in actors.items()}
    parents = {"dr"+k[4:]: v for k, v in weights.items() if k.startswith("prev")}
    monkeypatch.setattr(inventory, "PARENTS", parents)
    monkeypatch.setattr(inventory, "actors", lambda *args: actors)
    _file(root/study.certificate/inventory.RECORD,
          dict(version=15, parents=parents, weights={k: weights[k] for k in inventory.V9}))

    # Only one placeholder plan exists. Other jobs are represented by opaque
    # digests so looking up an adjacent scene would fail this test.
    monkeypatch.setattr(registration, "SEEDS", {"A": 19, "B": 20})
    batch = next(registration.batches())
    work = run/batch.name
    panels = {b.name: inventory._digest(b.name) for b in registration.batches()}
    plans = dict(panels)
    plans[batch.name] = _file(work/"plans/public.json", "synthetic")
    manifest = dict(stage=3, version=15, criteria_version=2, promote=False, seeds=registration.SEEDS,
                    controller=tag, weights=weights, panels=panels, plans=plans)
    pin = _file(run/"registration.json", manifest)
    receipt = _file(run/inventory.RECEIPT, registration._worker_record(manifest, pin))
    return SimpleNamespace(root=root, run=run, tag=tag, old=old, work=work, ex=ex, batch=batch,
                           prior=prior, baseline=baseline, actors=actors, registration=pin, receipt=receipt)


def _stage(s):
    return worker.stage(s.root, s.tag, s.run, s.batch)


def _unchanged(s):
    assert set(s.work.iterdir()) == {s.work/"plans"}
    assert not list(s.run.glob("."+s.batch.name+"-*"))
    assert inventory.worker_inputs(s.old) == s.baseline


def test_exact_seven_file_publication_and_dispatch_proof(sample):
    s = sample
    public = s.work/"plans/public.json"
    before = public.stat().st_ino
    work = _stage(s)
    assert work == s.work and public.stat().st_ino == before
    assert set(work.iterdir()) == {work/k for k in ("workbench", "payload", "plans")}
    assert set(public.parent.iterdir()) == {public}
    active = inventory.worker_inputs(work)
    old, new = s.baseline["research"], active["research"]
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    assert changed == {*inventory.SOURCES, inventory.TRIAL, inventory.RECORD, inventory.RECEIPT}
    assert len(changed) == 7
    ex = work/inventory.PATHS["research"]
    for name in (inventory.CARRY, inventory.TRIAL):
        assert not (s.ex/name).samefile(ex/name)
    assert not (ex/inventory.RECEIPT).samefile(s.run/inventory.RECEIPT)
    assert not (ex/inventory.RECORD).samefile(s.root/worker.STUDIES[s.tag].certificate/inventory.RECORD)
    assert inventory.worker_inputs(s.old) == s.baseline
    paths, proof = inventory.device(s.root, s.tag, work,
                                    registration_sha256=s.registration, receipt_sha256=s.receipt)
    assert paths == s.actors and inventory.GPUS[proof["gpu_uuid"]] == worker.STUDIES[s.tag].gpu
    with pytest.raises(ValueError, match="already staged"):
        _stage(s)
    assert inventory.worker_inputs(work) == active


@pytest.mark.parametrize("bad", ["receipt", "plan", "job", "gpu", "trial", "batch", "tag"])
def test_no_publication_on_invalid_input(sample, monkeypatch, bad):
    s = sample
    if bad == "receipt":
        _file(s.run/inventory.RECEIPT, {})
    elif bad == "plan":
        _file(s.work/"plans/public.json", "changed")
    elif bad == "job":
        (s.run/("jobs-"+s.batch.name)).mkdir()
    elif bad == "gpu":
        s.prior["gpu_uuid"] = next(k for k, v in inventory.GPUS.items() if v != worker.STUDIES[s.tag].gpu)
    elif bad == "trial":
        monkeypatch.setattr(worker, "trial_source", lambda *a: b"wrong trial")
    elif bad == "batch":
        s.batch = replace(s.batch, seed=999)
    elif bad == "tag":
        s.tag = "level259f"
    with pytest.raises(ValueError):
        _stage(s)
    _unchanged(s)


def test_unpublished_payload_is_removed_if_worker_rename_fails(sample, monkeypatch):
    s = sample
    rename = Path.rename

    def fail(self, target):
        if target == s.work/"workbench":
            raise OSError("synthetic publication failure")
        return rename(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail)
        with pytest.raises(OSError, match="synthetic publication"):
            _stage(s)
    _unchanged(s)
    assert _stage(s) == s.work


def test_indirect_experiment_folder_cannot_redirect_replacements(sample):
    s = sample
    direct = s.ex.rename(s.root/"original")
    s.ex.symlink_to(direct, target_is_directory=True)
    with pytest.raises(ValueError, match="indirect"):
        _stage(s)
    _unchanged(s)
