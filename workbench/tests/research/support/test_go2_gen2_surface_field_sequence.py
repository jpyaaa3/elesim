"""Exercise field orchestration using temporary files and synthetic decisions.

The fixture replaces registration, admission, capture evidence and replay.
It never builds a physical scene or contacts an executor.
"""
from dataclasses import replace
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from workbench.research.analysis import go2_gen2_surface_field_review as review
from workbench.research.support import go2_gen2_surface_field_sequence as seq


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True))
    return seq.fingerprint(path)


def _status(n, *, stop=False):
    complete = n == len(seq.ORDER) and not stop
    return dict(inputs={b.name: seq.digest(b.name) for b in seq.ORDER[:n]},
                splits={"A": {"executed": 8*min(n, seq.SPLIT)},
                        "B": {"executed": 8*max(0, n-seq.SPLIT)}},
                next_trial=None if complete or stop else seq.ORDER[n].name, stop=stop,
                executed=8*n, physical_runs=72*n, eligible_for_B=n >= seq.SPLIT and not stop,
                promote=False, training=False, final_accepted=False, paired_motion=complete)


def _prefix(root, n, *, stop=False):
    for i in range(1, n+1):
        seq.frozen(root/f"approvals/{i:02d}.json", _status(i, stop=stop and i == n))


@pytest.fixture
def plant(tmp_path, monkeypatch):
    source, root = tmp_path/"source", tmp_path/"field"
    gpu = next(g for g, index in seq.GPUS.items() if index == 2)
    other = next(g for g, index in seq.GPUS.items() if index == 1)
    prior = dict(gpu_uuid=gpu, screen="arc222tip")
    engine = Path("jobs-arc222tip/optimized/work/trials/engine.json")
    _write(source/engine, "native engine receipt")
    _write(source/"engine-input/solver", "synthetic engine")
    _write(source/"go2-gen2-gpu2.lock", "shared lock")
    executor = dict(gpu_uuid=gpu, roles={"sim": dict(image_id=seq.IMAGE)})
    manifest = dict(accepted=True, complete=True, executor=executor)

    def verify(folder):
        assert folder == source/"jobs-arc222tip/optimized"
        return manifest

    monkeypatch.setattr(seq, "verify", verify)
    return SimpleNamespace(source=source, root=root, gpu=gpu, other=other,
                           engine=engine, prior=prior, manifest=manifest)


def test_buffer_uses_only_the_authenticated_gpu1_lock(plant, monkeypatch):
    p = plant
    p.root.mkdir()
    lock = "go2-gen2-gpu1.lock"
    _write(p.source/lock, "shared lock")
    _write(p.source/"jobs-bow223tip/optimized/work/trials/engine.json", "GPU1")
    p.manifest["executor"]["gpu_uuid"] = p.other
    monkeypatch.setattr(seq, "verify", lambda folder: p.manifest)
    with pytest.raises(ValueError):
        seq._plant(p.source, p.root, p.prior, tag="toe370")
    seq._plant(p.source, p.root, dict(gpu_uuid=p.other, screen="bow223tip"), tag="toe370")
    assert (p.root/lock).samefile(p.source/lock)
    assert not (p.root/"go2-gen2-gpu2.lock").exists()


def test_plant_links_real_engine_and_exclusive_lock(plant):
    p = plant
    p.root.mkdir()
    seq._plant(p.source, p.root, p.prior)
    for name in ("engine-input", p.engine, "go2-gen2-gpu2.lock"):
        assert (p.root/name).samefile(p.source/name)
    lock = "go2-gen2-gpu2.lock"
    with (p.source/lock).open() as held, (p.root/lock).open() as other:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("change", ["screen", "gpu", "executor", "image", "complete", "lock"])
def test_plant_rejects_unrelated_reference(plant, change):
    p = plant
    p.root.mkdir()
    if change == "screen":
        p.prior["screen"] = "other"
    elif change == "gpu":
        p.prior["gpu_uuid"] = p.other
    elif change == "executor":
        p.manifest["executor"]["gpu_uuid"] = p.other
    elif change == "image":
        p.manifest["executor"]["roles"]["sim"]["image_id"] = "other"
    elif change == "complete":
        p.manifest["complete"] = False
    else:
        _write(p.root/"go2-gen2-gpu2.lock", "shared lock")
    with pytest.raises(ValueError):
        seq._plant(p.source, p.root, p.prior)


@pytest.fixture
def study(plant, tmp_path, monkeypatch):
    p = plant
    score = tmp_path/"score"
    score.mkdir()
    monkeypatch.setattr(seq, "FIELD_RECEIPT", score/seq.RECEIPT)
    monkeypatch.setattr(seq, "V15_RECEIPT", score/seq.RECORD)
    monkeypatch.setattr(seq, "ORDER", tuple(replace(b, seed=40+(b.split == "B")) for b in seq.ORDER))
    p.history = _write(p.source/"v2-history286/review.ok", "synthetic history")
    _write(p.source/"v2-cert271"/seq.RECORD, "synthetic actor receipt")
    p.paths = {"fake": "synthetic"}
    p.staged, p.expanded, p.booted = [], [], []
    p.device = dict(controller=seq.TAG, gpu_uuid=p.gpu, screen=p.prior["screen"],
                    screen_bundle="b"*64, weights={"fake": "c"*64})
    history = dict(controller=seq.TAG, promote=False)

    def build(folder, *, root, history_pin, brake):
        assert brake == "first248"
        assert (folder, root, history_pin) == (p.root, p.source, p.history)
        reg = _write(p.root/"registration.json", "synthetic registration")
        receipt = _write(p.root/seq.RECEIPT, "synthetic field receipt")
        p.device.update(registration_sha256=reg, receipt_sha256=receipt)
        return reg, receipt

    def stage(source, tag, root, batch):
        assert (source, tag, root) == (p.source, seq.TAG, p.root)
        p.staged.append(batch.name)
        folder = root/batch.name
        (folder/"workbench").mkdir(parents=True)
        (folder/"plans").mkdir()
        return folder

    def device(source, tag, folder, **pins):
        assert source == p.source and tag == seq.TAG and (folder/"workbench").is_dir()
        assert pins == {k: p.device[k] for k in ("receipt_sha256", "registration_sha256")}
        return p.paths, p.device

    def authorized(root, *, device, history_pin, authorization):
        path, pin = authorization
        assert root == p.root and device == p.device and history_pin == p.history
        prior = seq.read(seq.checked_path(path.parent, path.name, pin))
        return prior["next_trial"], list(prior["inputs"])

    def registered(work, **inputs):
        p.expanded.append((work, inputs))
        return [{"name": f"synthetic-{i}"} for i in range(72)]

    def check_panel(rows):
        assert len(rows) == 72 and all(row["boot"] is True for row in rows)
        p.booted.append(rows)

    monkeypatch.setattr(seq, "_verified_history", lambda *args, brake: (history, "d"*64))
    monkeypatch.setattr(seq, "specimen", lambda *args: ({}, p.prior))
    monkeypatch.setattr(seq, "build", build)
    monkeypatch.setattr(seq, "stage", stage)
    monkeypatch.setattr(seq, "device", device)
    monkeypatch.setattr(seq, "preflight", lambda *a, **kw: _status(0))
    monkeypatch.setattr(seq, "authorized", authorized)
    monkeypatch.setattr(seq, "registered", registered)
    monkeypatch.setattr(seq, "check_panel", check_panel)
    p.pin = seq.initialize(p.source, p.root, p.history)
    p.binding = seq.read(p.root/"binding.json")
    p.args = (p.source, p.root, p.pin)
    return p


def test_load_requires_exact_prefix_and_immutable_first_decision(study):
    s = study
    _prefix(s.root, 2)
    path = s.root/"approvals/02.json"
    assert seq._load(*s.args, 2) == (s.binding, (path, seq.fingerprint(path)))
    for n in (0, 1, 3, -1, True, len(seq.ORDER)+1):
        with pytest.raises(ValueError):
            seq._load(*s.args, n)
    with pytest.raises(ValueError):
        seq.initialize(s.source, s.root, s.history)
    _write(s.root/"approvals/00.json", dict(_status(0), stop=True))
    with pytest.raises(ValueError, match="initial approval"):
        seq._load(*s.args, 2)


@pytest.mark.parametrize("change", ["receipt", "history", "registration", "engine", "lock", "approval"])
def test_load_rejects_replaced_files_and_indirect_approval(study, change):
    s = study
    if change == "engine":
        engine = s.root/"engine-input"
        engine.unlink()
        _write(engine/"solver", "synthetic engine")
    elif change == "lock":
        lock = s.root/"go2-gen2-gpu2.lock"
        lock.unlink()
        _write(lock, "shared lock")
    elif change == "approval":
        path = s.root/"approvals/00.json"
        path.symlink_to(path.rename(s.root/"copy.json"))
    else:
        path = {"receipt": seq.FIELD_RECEIPT, "history": s.source/"v2-history286/review.ok",
                "registration": s.root/"registration.json"}[change]
        _write(path, "changed")
    with pytest.raises(ValueError):
        seq._load(*s.args, 0)


def test_prepare_binds_the_authorized_row_order_and_boot_only_for_validation(study):
    s = study
    name, pin = seq.prepare(*s.args, 0)
    record = s.root/name/"capture.json"
    target = s.root/name/"plans/d2.json"
    approval = s.root/"approvals/00.json"
    assert name == seq.ORDER[0].name and pin == seq.fingerprint(record)
    assert seq.read(record) == dict(binding=s.pin, index=0, trial=name,
                                    authorization=seq.fingerprint(approval),
                                    plan=seq.fingerprint(target), training=False, promote=False)
    assert s.staged == [name] and len(s.booted) == 1
    assert s.expanded == [(s.root/name, dict(registration_sha256=s.device["registration_sha256"],
                                             history_pin=s.history, weights=s.paths,
                                             authorization=(approval, seq.fingerprint(approval))))]
    assert all("boot" not in c for c in seq.read(target))
    assert seq.prepare(*s.args, 0) == (name, pin)
    assert s.staged == [name]


@pytest.mark.parametrize("bad", ["trial", "count", "actor", "rows"])
def test_prepare_stops_on_wrong_next_trial_prefix_or_worker(study, monkeypatch, bad):
    s = study
    if bad == "trial":
        monkeypatch.setattr(seq, "authorized", lambda *a, **k: (seq.ORDER[1].name, []))
    elif bad == "count":
        monkeypatch.setattr(seq, "authorized", lambda *a, **k: (seq.ORDER[0].name, ["extra"]))
    elif bad == "actor":
        s.paths["fake"] = "changed"
    else:
        monkeypatch.setattr(seq, "registered", lambda *a, **k: [{}]*71)
    with pytest.raises(ValueError):
        seq.prepare(*s.args, 0)
    assert not (s.root/seq.ORDER[0].name/"capture.json").exists()


@pytest.mark.parametrize("link", ["job", "plan"])
def test_prepare_rejects_dangling_job_or_plan_link(study, link):
    s = study
    name = seq.ORDER[0].name
    path = s.root/("jobs-"+name) if link == "job" else s.root/name/"plans/d2.json"
    path.symlink_to(s.root/"nonexistent")
    with pytest.raises(ValueError, match="repeated physical|indirect field plan"):
        seq.prepare(*s.args, 0)
    assert path.is_symlink() and not (s.root/name/"capture.json").exists()


def _capture(s):
    name, capture = seq.prepare(*s.args, 0)
    job = s.root/("jobs-"+name)
    manifest = _write(job/"optimized/manifest.json", "observed manifest")
    result = _write(job/"optimized/work/trials/receipt.json", "observed receipt")
    state = dict(binding=s.pin, approval=seq.fingerprint(s.root/"approvals/00.json"),
                 capture=capture, gpu=s.gpu, training=False, promote=False,
                 verified=dict(manifest=manifest, result=result))
    _write(job/"state.json", state)
    return job, state


def test_captured_job_can_only_be_rescored_after_interruption(study, monkeypatch):
    s = study
    job, state = _capture(s)
    attempts = []

    def advance(root, **kwargs):
        assert root == s.root and kwargs["source"] == s.source and kwargs["device"] == s.device
        assert kwargs["paths"] == s.paths and kwargs["history_pin"] == s.history
        assert kwargs["authorization"] == (s.root/"approvals/00.json", state["approval"])
        attempts.append(state)
        if len(attempts) == 1:
            raise RuntimeError("synthetic scoring interruption")
        return _status(1)

    monkeypatch.setattr(seq, "advance", advance)
    with pytest.raises(RuntimeError, match="interruption"):
        seq.score(*s.args, 0)
    with pytest.raises(ValueError, match="repeated physical batch"):
        seq.prepare(*s.args, 0)
    assert not (s.root/"approvals/01.json").exists()
    assert seq.score(*s.args, 0) == _status(1) == seq.read(s.root/"approvals/01.json")
    assert seq.read(job/"state.json") == state and len(s.expanded) == 1 and len(s.staged) == 1
    with pytest.raises(ValueError, match="prefix"):
        seq.score(*s.args, 0)
    assert len(attempts) == 2


@pytest.mark.parametrize("bad", ["manifest", "result", "training", "promote", "capture", "approval",
                                  "binding", "gpu"])
def test_score_rejects_wrong_capture_or_physical_record(study, monkeypatch, bad):
    s = study
    job, state = _capture(s)
    if bad in ("manifest", "result"):
        _write(job/"optimized"/("manifest.json" if bad == "manifest" else "work/trials/receipt.json"),
               "different bytes")
    else:
        state[bad] = True if bad in ("training", "promote") else "changed"
        _write(job/"state.json", state)
    monkeypatch.setattr(seq, "advance", lambda *a, **kw: pytest.fail("scored unbound evidence"))
    with pytest.raises(ValueError, match="physical evidence"):
        seq.score(*s.args, 0)
    assert not (s.root/"approvals/01.json").exists()


@pytest.mark.parametrize("change", [dict(executed=7), dict(physical_runs=71), dict(promote=True)])
def test_score_requires_full_eight_by_nine_batch(study, monkeypatch, change):
    _capture(study)
    monkeypatch.setattr(seq, "advance", lambda *a, **kw: dict(_status(1), **change))
    with pytest.raises(ValueError, match="field count"):
        seq.score(*study.args, 0)
    assert not (study.root/"approvals/01.json").exists()


def _replay(s, monkeypatch, n, *, stop=False):
    def independent(root, *, source, device, paths, history_pin, approvals):
        assert root == s.root and source == s.source and device == s.device
        assert paths == s.paths and history_pin == s.history
        assert approvals == [_status(i, stop=stop and i == n) for i in range(n+1)]
        pins = {f"approvals/{i:02d}.json": seq.fingerprint(root/f"approvals/{i:02d}.json")
                for i in range(n+1)}
        boundary = n == seq.SPLIT and not stop
        return dict(approvals[-1], can_enter_B=boundary, analysis_only=True,
                    approval_pins=pins, motion_passed=n == len(seq.ORDER) and not stop,
                    retention_required=True, binding="unused", prefix=[],
                    next_action="stop" if stop else "evaluate_B" if boundary else "retention")

    monkeypatch.setattr(review, "review", independent)
    return seq.replay(*s.args, n)


def test_b_requires_independent_a_review_and_all_original_prefix_pins(study, monkeypatch):
    s, n = study, seq.SPLIT
    _prefix(s.root, n)
    with pytest.raises(ValueError, match="direct A replay"):
        seq.prepare(*s.args, n)
    assert len(s.staged) == 1 and not s.expanded
    report = _replay(s, monkeypatch, n)
    path = s.root/"split-A.json"
    assert seq.read(path) == report and report["binding"] == seq.digest(s.binding)
    assert report["prefix"] == [seq.fingerprint(s.root/f"approvals/{i:02d}.json") for i in range(n+1)]
    assert not (s.root/"review.json").exists()
    moved = path.rename(s.root/"alternate.json")
    path.symlink_to(moved)
    with pytest.raises(ValueError, match="direct A replay"):
        seq.prepare(*s.args, n)
    moved.replace(path)
    for change in (dict(binding="different"), dict(can_enter_B=False), dict(next_action="stop"),
                   dict(motion_passed=True), dict(retention_required=False), dict(prefix=[]),
                   dict(promote=True), dict(final_accepted=True), dict(stop=True),
                   dict(analysis_only=False), dict(executed=95), dict(physical_runs=863),
                   dict(approval_pins={}), dict(inputs={}), dict(splits={})):
        _write(path, dict(report, **change))
        with pytest.raises(ValueError, match="authorize B"):
            seq.prepare(*s.args, n)
    _write(path, report)
    name, _ = seq.prepare(*s.args, n)
    assert name == seq.ORDER[n].name and seq.ORDER[n].split == "B"
    assert s.staged == [seq.ORDER[0].name, name]
    _prefix(s.root, n+1)
    _write(s.root/"approvals/04.json", dict(_status(4), stop=True))
    with pytest.raises(ValueError, match="authorize B"):
        seq.prepare(*s.args, n+1)
    assert len(s.staged) == 2


@pytest.mark.parametrize("n,stop", [(1, True), (len(seq.ORDER), False)])
def test_rejected_or_complete_motion_is_recorded_without_opening_b(study, monkeypatch, n, stop):
    s = study
    _prefix(s.root, n, stop=stop)
    report = _replay(s, monkeypatch, n, stop=stop)
    assert report == seq.read(s.root/"review.json")
    assert not (s.root/"split-A.json").exists() and not report["can_enter_B"]
    assert report["next_action"] == ("stop" if stop else "retention")
    assert report["retention_required"] and not report["promote"] and not report["final_accepted"]
