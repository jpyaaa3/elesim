"""Two synthetic retention batches. No registered study or GPU is accessed."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_keep_audit as audit
from workbench.research.analysis import go2_gen2_surface_keep_gate as gate
from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_surface_keep_roles as roles
from workbench.research.experiments import go2_gen2_surface_roles as public
from workbench.research.support import go2_gen2_surface_keep_registration as reg
from workbench.research.support import go2_gen2_surface_keep_sequence as seq
from workbench.research.support import go2_gen2_surface_keep_worker as worker
from workbench.tests.research.analysis.test_go2_gen2_surface_keep_gate import _fail, _group


ORDER = ("keep3-000", "keep3-001")


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False))
    return seq.fingerprint(path)


def _recipe(monkeypatch):
    # Shrink only the population. Exercise actual selection structure, assembly
    # grouping, nine roles, Stand windows, per-seed decisions and rejection.
    monkeypatch.setattr(gate, "KEEP", 5)
    monkeypatch.setattr(gate, "COMMANDS", ("WQ",))
    seeds = list(map(str, gate.SEEDS))
    common = dict(key="WQ", path="D2", gen2_terminal="angular135", arm_diagnostics=True)
    cases, info, directional = [], {}, {}
    for i in range(gate.KEEP):
        c = dict(common, name=f"flat{i}", n=350+i, tail=220, gen2_ideal=True,
                 gen2_walk_support="gravity")
        cases.append(c)
        info[c["name"]] = dict(previous_success=seeds, scene=gate.scene_id(c),
                               source="legacy", reasons=["retained/2"])
    for split in "AB":
        panel = directional[split] = {s: {"WQ": {}} for s in seeds}
        for i in range(2):
            name = f"arm-{split}-{i}"
            c = dict(common, name=name, split=split, stratum="arm_switch", dynamic=True, n=600,
                     tail=300, domain="gen2-arm", gen2_first=True, release_arm_servo=True,
                     gen2_dynamic_support="carriage", gen2_restart="stand", event_stop=True,
                     switch=[[180, [0., 0., 0.]], [400, [.8, 0., .8]]],
                     gen2_probe=dict(q=[[0.]*4, [-.001*len(cases), 0., 0., 0.]]))
            c["scene"] = gate.scene_id(c)
            cases.append(c)
            info[name] = dict(previous_success=seeds, scene=c["scene"], source="stage2/"+split,
                              reasons=[f"margin/2/{split}/{s}" for s in seeds])
            for seed in seeds:
                panel[seed]["WQ"][name] = dict(minimum=.04)
    return dict(stage=3, criteria_version=2, scope="prior_stage_retention", analysis_only=True,
                replay_required=True, promote=False, promotion_sha256="a"*64, cases=cases,
                directional=directional, by_name=info)


@pytest.fixture(params=("toe259f", "toe370", "toe413"))
def origin(tmp_path, monkeypatch, request):
    profile = seq.replay_for(request.param)
    source = tmp_path/"go2-gen2-v2"
    field = tmp_path/("go2-gen2-v2-"+profile.field)
    prior = tmp_path/("go2-gen2-v2-"+profile.prior)
    root = tmp_path/"go2-gen2-v2-keep301"
    gpu1, gpu2 = (next(k for k, v in seq.GPUS.items() if v == i) for i in (profile.gpu, profile.study.gpu))
    for folder in (source, prior):
        _write(folder/"engine-input/native/config.json", {"test": "identical"})
    lock = profile.lock
    (source/lock).touch()
    os.link(source/lock, prior/lock)
    original = prior/("jobs-"+profile.screen)/"optimized"
    _write(original/"work/trials/engine.json", {"synthetic": True})
    executor = dict(gpu_uuid=gpu1, roles=dict(sim=dict(image_id=seq.IMAGE)))

    def verify(folder):
        assert folder == original
        return dict(executor=executor, accepted=True, complete=True)

    monkeypatch.setattr(seq, "verify", verify)
    # Redirect every receipt, including the local scorer's, into this test.
    exp = tmp_path/"synthetic"
    exp.mkdir()
    for module, attr in ((roles, "KEEP_RECEIPT"), (seq, "KEEP_RECEIPT"),
                         (public, "V15_RECEIPT"), (seq, "V15_RECEIPT")):
        monkeypatch.setattr(module, attr, exp/getattr(module, attr).name)
    paths, weights = {}, {}
    for i, key in enumerate(sorted(reg.ACTORS)):
        old = key.startswith("prev")
        paths[key] = str(tmp_path/(f"dr{key[4:]}-v9.npz" if old else f"{key}-v15.npz"))
        weights[key] = actor.save(paths[key], np.full(actor.SHAPE, float(i)), np.zeros(actor.SHAPE),
                                  9 if old else 15)
    parents = {"dr"+k[4:]: v for k, v in weights.items() if k.startswith("prev")}
    monkeypatch.setattr(public, "V9", {**public.V9, **parents})
    actor_pin = _write(source/profile.study.certificate/seq.RECORD, dict(version=15, parents=parents,
                       weights={k: weights[k] for k in public.V9}))
    recipe = _recipe(monkeypatch)
    recipe["approval_sha256"] = reg.APPROVAL
    recipe["parents"] = {k: v for k, v in weights.items() if k.startswith("prev")}
    pin = _write(source/profile.keep/"recipe.json", recipe)
    keep = _write(source/profile.keep/"review.ok", "prior review")
    history = source/profile.study.history/"review.ok"
    history.parent.mkdir()
    history.write_text(f"{keep}  ../{profile.keep}/review.ok\n")
    tag = profile.tag
    device = dict(controller=tag, gpu_uuid=gpu2, weights=weights, screen_bundle="b"*64,
                  registration_sha256=_write(field/"registration.json", "synthetic field"))
    start = dict(stop=False, promote=False, inputs={}, bundle=device["screen_bundle"])
    bound = dict(controller=tag, training=False, promote=False, paths=paths, actors=actor_pin,
                 history=seq.fingerprint(history), device=device, first=_write(field/"approvals/00.json", start))
    field_pin = _write(field/"binding.json", bound)
    kit = source/("v2-"+profile.field)
    attr = {"toe259f": "FIELD_DRY", "toe370": "BUFFER_DRY", "toe413": "JOINT_DRY"}[profile.tag]
    monkeypatch.setattr(seq, attr, _write(kit/"preflight.ok", "field dry"))
    _write(kit/"registration.ok", field_pin)
    s = SimpleNamespace(profile=profile, source=source, root=root, field=field, field_pin=field_pin,
                        kit=kit, prior=prior, weights=weights, paths=paths, recipe=recipe,
                        reviewed=[], installed=[], audited=[], failures=set(), executor=executor)

    def selection(folder, proof, *, tag=seq.CONTROLLER):
        assert tag == profile.tag
        assert folder == source and proof == keep
        s.reviewed.append(proof)
        return deepcopy(s.recipe), pin

    def actors(folder, controller):
        assert (folder, controller) == (source, tag)
        return paths

    def verified(folder, proof, *, brake):
        assert brake == profile.study.brake
        assert folder == source and proof == bound["history"]
        return dict(controller=tag, weights=weights, promote=False), "e"*64

    def install(folder, run, trial):
        assert (folder, run) == (source, root)
        s.installed.append(trial)
        (run/trial/"workbench").mkdir()
        return dict(controller=tag, screen=profile.screen, gpu_uuid=gpu1, weights=weights,
                    screen_bundle="c"*64, registration_sha256=seq.fingerprint(run/"registration.json"),
                    receipt_sha256=seq.fingerprint(run/seq.RECEIPT))

    def physical(work, files, approval):
        assert work.name in s.installed and files == paths
        assert approval["gpu_uuid"] == gpu1 and approval["weights"] == weights

    def rescore(folder, run, trial, cases, device, files):
        assert (folder, run, files) == (source, root, paths)
        assert cases == seq.group(recipe)[trial]
        s.audited.append(trial)
        scores = {c["name"]: _group(c) for c in cases}
        for name in s.failures.intersection(scores):
            row = scores[name]["dr226101"]
            _fail(row, tick=row["windows"][0]["end"])
        return dict(trial=trial, stage=3, split="retention", version=15, criteria_version=2,
                    scores=scores, weights=weights, controller=tag, screen=profile.screen,
                    gpu_uuid=gpu1, bundle=device["screen_bundle"], promote=False, final_accepted=False,
                    analysis_only=True, training=False, registration_sha256=device["registration_sha256"],
                    receipt_sha256=device["receipt_sha256"], actor_receipt_sha256=actor_pin,
                    public_sha256=seq.fingerprint(root/trial/"plans/public.json"),
                    plan=seq.fingerprint(root/trial/"plans/d2.json"))

    monkeypatch.setattr(seq, "_verified_history", verified)
    for module in (seq, reg):
        monkeypatch.setattr(module, "_verified_recipe", selection)
        monkeypatch.setattr(module, "actors", actors)
    monkeypatch.setattr(worker, "install", install)
    monkeypatch.setattr(seq, "physical_inputs", physical)
    monkeypatch.setattr(audit, "audit", rescore)
    return s


@pytest.fixture
def study(origin):
    s = origin
    s.pin, count = seq.initialize(s.source, s.root, s.field_pin, tag=s.profile.tag)
    assert count == 2 and s.installed == [ORDER[0]] and len(s.reviewed) == 1
    s.args = s.source, s.root, s.pin
    s.binding = seq.read(s.root/"binding.json")
    return s


def _capture(s, i):
    trial, capture = seq.prepare(*s.args, i)
    assert trial == ORDER[i]
    packet = seq.read(s.root/trial/"capture.json")
    job = s.root/("jobs-"+trial)
    result = _write(job/"optimized/work/trials/receipt.json", "receipt")
    manifest = _write(job/"optimized/manifest.json", "capture")
    state = dict(approval=packet["authorization"], binding=s.pin, training=False, promote=False,
                 gpu=s.binding["device"]["gpu_uuid"], capture=capture,
                 verified=dict(result=result, manifest=manifest))
    _write(job/"state.json", state)
    return job


def _score(s, i):
    _capture(s, i)
    return seq.score(*s.args, i)


def test_two_batches_first_approval_final_independent_replay_and_no_promotion(study):
    s = study
    first = seq.read(s.root/"approvals/000.json")
    assert not first["stop"] and not first["retained"] and first["next_trial"] == ORDER[0]
    assert (s.root/s.profile.lock).samefile(s.source/s.profile.lock)
    assert not (s.source/"engine-input").samefile(s.prior/"engine-input")
    assert (s.root/"engine-input").samefile(s.prior/"engine-input")
    assert (s.root/seq.RECEIPT).samefile(seq.KEEP_RECEIPT)
    assert (s.root/seq.RECORD).samefile(seq.V15_RECEIPT)
    assert s.binding["order"] == list(ORDER)
    assert first["missing"] == first["total"] == 9
    a = _score(s, 0)
    assert a["next_trial"] == ORDER[1] and not a["retained"] and not a["stop"]
    assert (a["executed"], a["missing"], a["physical_runs"]) == (5, 4, 45)
    with pytest.raises(ValueError, match="unfinished replay"):
        seq.replay(*s.args, 1)
    assert not (s.root/"review.json").exists()
    b = _score(s, 1)
    assert b["retained"] and b["next_trial"] is None and not b["stop"]
    assert (b["executed"], b["missing"], b["physical_runs"]) == (9, 0, 81)
    assert s.installed == list(ORDER)
    s.audited.clear()
    report = seq.replay(*s.args, 2)
    assert s.audited == list(ORDER) and len(s.reviewed) == 3
    assert len(report["prefix"]) == 3 and report["binding"] == s.pin
    assert report["retained"] and report["independently_rescored"] and report["field_review_required"]
    assert not report["promote"] and not report["final_accepted"]
    assert seq.read(s.root/"review.json") == report
    assert seq.replay(*s.args, 2) == report
    with pytest.raises(ValueError):
        seq.prepare(*s.args, 2)
    with pytest.raises(ValueError):
        seq.initialize(s.source, s.root, s.field_pin, tag=s.profile.tag)


def test_rejected_first_batch_never_opens_second_even_for_replay(study):
    s = study
    s.failures.add("flat0")
    (s.root/ORDER[1]/"plans/public.json").unlink()
    early = _score(s, 0)
    assert early["stop"] and early["next_trial"] is None and not early["retained"]
    assert early["seeds"]["226101"]["historical_lost"] == ["flat0"]
    with pytest.raises(ValueError, match="not authorized"):
        seq.prepare(*s.args, 1)
    report = seq.replay(*s.args, 1)
    assert s.installed == [ORDER[0]] and s.audited == [ORDER[0]]*2
    assert report["stop"] and not report["retained"] and not report["promote"]
    assert report["missing"] == 4 and report["physical_runs"] == 45
    assert not (s.root/ORDER[1]/"capture.json").exists()


def test_finished_second_batch_can_still_reject_retention(study):
    s = study
    _score(s, 0)
    s.failures.add("arm-B-1")
    last = _score(s, 1)
    assert last["stop"] and last["next_trial"] is None
    assert last["missing"] == 0 and not last["retained"]
    verified = seq.replay(*s.args, 2)
    assert s.audited == list(ORDER)*2
    assert verified["seeds"]["226101"]["historical_lost"] == ["arm-B-1"]
    assert not verified["seeds"]["226102"]["reject"] and not verified["promote"]


@pytest.mark.parametrize("change", ["dry", "marker", "pin", "approval", "selection", "actors",
                                    "gpu", "first_stop"])
def test_prerequisites_precede_registration_and_worker_install(origin, change):
    s = origin
    if change == "dry":
        _write(s.kit/"preflight.ok", "different study")
    elif change == "marker":
        (s.kit/"registration.ok").unlink()
    elif change == "pin":
        s.field_pin = "0"*64
    elif change == "approval":
        _write(s.field/"approvals/00.json", {})
    elif change == "selection":
        _write(s.source/s.profile.study.history/"review.ok", "forged")
    elif change == "actors":
        _write(Path(s.paths["prev226101"]), "replaced actor")
    else:
        binding = seq.read(s.field/"binding.json")
        if change == "gpu":
            binding["device"]["gpu_uuid"] = s.executor["gpu_uuid"]
        else:
            path = s.field/"approvals/00.json"
            binding["first"] = _write(path, dict(seq.read(path), stop=True))
        s.field_pin = _write(s.field/"binding.json", binding)
    with pytest.raises(ValueError):
        seq.initialize(s.source, s.root, s.field_pin, tag=s.profile.tag)
    assert not s.root.exists() and not s.installed and not s.reviewed


@pytest.mark.parametrize("change", ["extra", "different", "missing"])
def test_separate_engine_directories_require_identical_files_before_install(origin, change):
    s = origin
    folder = s.prior/"engine-input/native"
    if change == "different":
        _write(folder/"config.json", {"test": "different"})
    elif change == "extra":
        _write(folder/"second.json", {})
    else:
        (folder/"config.json").unlink()
    with pytest.raises(ValueError, match="different lock or engine"):
        seq.initialize(s.source, s.root, s.field_pin, tag=s.profile.tag)
    assert not s.installed and not (s.root/"binding.json").exists()
    assert not (s.root/"engine-input").is_symlink()


@pytest.mark.parametrize("n", [True, -1, 1, 2, 3])
def test_no_skipped_batch_or_noninteger_position(study, n):
    with pytest.raises(ValueError):
        seq.prepare(*study.args, n)
    assert study.installed == [ORDER[0]]
    assert not (study.root/ORDER[0]/"capture.json").exists()


@pytest.mark.parametrize("name", ["plans/d2.json", "capture.json", "jobs-keep3-000"])
def test_dangling_link_cannot_enable_a_retry(study, name):
    s = study
    folder = s.root if name.startswith("jobs-") else s.root/ORDER[0]
    (folder/name).symlink_to(s.root/"missing")
    with pytest.raises(ValueError):
        seq.prepare(*s.args, 0)
    assert (folder/name).is_symlink() and not (s.root/"missing").exists()


def test_different_device_after_first_batch_never_expands_new_plan(study, monkeypatch):
    s = study
    _score(s, 0)
    install = worker.install

    def wrong_bundle(*args):
        return dict(install(*args), screen_bundle="d"*64)

    monkeypatch.setattr(worker, "install", wrong_bundle)
    with pytest.raises(ValueError, match="changed worker"):
        seq.prepare(*s.args, 1)
    assert not (s.root/ORDER[1]/"plans/d2.json").exists()


@pytest.mark.parametrize("change", ["first", "extra", "receipt", "lock", "engine", "source", "plan"])
def test_replaced_or_detached_inputs_rejected_before_capture(study, change):
    s = study
    if change == "first":
        path = s.root/"approvals/000.json"
        _write(path, dict(seq.read(path), next_trial=ORDER[1]))
    elif change == "extra":
        _write(s.root/"approvals/001.json", {})
    elif change in ("receipt", "lock"):
        path = seq.KEEP_RECEIPT if change == "receipt" else s.root/s.profile.lock
        prior = path.read_bytes()
        path.unlink()
        path.write_bytes(prior)
    elif change == "engine":
        path = s.root/"engine-input"
        path.unlink()
        # Equivalent bytes after installation cannot override the GPU1 link.
        path.symlink_to(s.source/"engine-input", target_is_directory=True)
    elif change == "source":
        _write(s.source/s.profile.keep/"recipe.json", {})
    else:
        _write(s.root/ORDER[0]/"plans/public.json", [])
    with pytest.raises(ValueError):
        seq.prepare(*s.args, 0)
    assert not (s.root/ORDER[0]/"capture.json").exists() and not s.audited


def test_interrupted_scoring_recovers_once_without_repeating_capture(study, monkeypatch):
    s = study
    first = seq.prepare(*s.args, 0)
    assert first == seq.prepare(*s.args, 0)
    job = _capture(s, 0)
    with pytest.raises(ValueError, match="repeated physics"):
        seq.prepare(*s.args, 0)
    target = s.root/"approvals/001.json"

    def fail(path, data):
        if path == target:
            raise OSError("synthetic interruption")
        return original(path, data)

    original = seq.frozen
    with monkeypatch.context() as patch:
        patch.setattr(seq, "frozen", fail)
        with pytest.raises(OSError, match="interruption"):
            seq.score(*s.args, 0)
    stamp = (job/"transport.json").stat().st_ino
    assert not target.exists()
    assert seq.score(*s.args, 0)["next_trial"] == ORDER[1]
    assert (job/"transport.json").stat().st_ino == stamp
    assert s.audited == [ORDER[0]]*2 and s.installed == [ORDER[0]]
    with pytest.raises(ValueError):
        seq.score(*s.args, 0)


@pytest.mark.parametrize("change", ["binding", "gpu", "capture", "approval", "training", "manifest",
                                    "result", "plan", "omitted", "role"])
def test_invalid_capture_or_incomplete_replay_cannot_advance(study, monkeypatch, change):
    s = study
    job = _capture(s, 0)
    if change in ("manifest", "result"):
        name = "manifest.json" if change == "manifest" else "work/trials/receipt.json"
        _write(job/"optimized"/name, "different raw evidence")
    elif change == "plan":
        _write(s.root/ORDER[0]/"plans/d2.json", [])
    elif change in ("omitted", "role"):
        original = audit.audit

        def omit(*args):
            report = original(*args)
            if change == "omitted":
                del report["scores"]["flat2"]
            else:
                del report["scores"]["flat2"]["off226102"]
            return report

        monkeypatch.setattr(audit, "audit", omit)
    else:
        path = job/"state.json"
        state = seq.read(path)
        state[change] = True if change == "training" else "1"*64
        _write(path, state)
    with pytest.raises(ValueError):
        seq.score(*s.args, 0)
    assert not (job/"transport.json").exists()
    assert not (s.root/"approvals/001.json").exists()
    assert not (s.root/ORDER[1]/"capture.json").exists()
    if change in ("omitted", "role"):
        monkeypatch.setattr(audit, "audit", original)
        assert seq.score(*s.args, 0)["next_trial"] == ORDER[1]
        assert s.audited == [ORDER[0]]*2 and s.installed == [ORDER[0]]


@pytest.mark.parametrize("change", ["transport", "trial", "state_sha256", "bundle", "gpu_uuid",
                                    "promote", "decision", "lost"])
def test_untrusted_prefix_does_not_authorize_second_batch_even_when_rehashed(study, change):
    s = study
    decision = _score(s, 0)
    target = s.root/"approvals/001.json"
    report = s.root/("jobs-"+ORDER[0])/"transport.json"
    if change == "decision":
        _write(target, dict(decision, executed=9))
    elif change == "lost":
        target.unlink()
    elif change == "transport":
        _write(report, {})
    else:
        data = seq.read(report)
        data[change] = True if change == "promote" else "0"*64
        decision["inputs"][ORDER[0]] = _write(report, data)
        _write(target, decision)
    with pytest.raises(ValueError):
        seq.prepare(*s.args, 1)
    assert s.installed == [ORDER[0]] and not (s.root/ORDER[1]/"capture.json").exists()


@pytest.mark.parametrize("change", ["reselected", "disagreement", "missing", "forged"])
def test_final_replay_reconstructs_original_selection_and_all_evidence(study, change):
    s = study
    _score(s, 0)
    _score(s, 1)
    if change == "reselected":
        s.recipe["by_name"]["flat0"]["reasons"].append("different selection")
    elif change == "disagreement":
        s.failures.add("flat0")
    elif change == "missing":
        (s.root/("jobs-"+ORDER[1])/"transport.json").unlink()
    else:
        target = s.root/"approvals/002.json"
        _write(target, dict(seq.read(target), promote=True))
    with pytest.raises(ValueError):
        seq.replay(*s.args, 2)
    assert not (s.root/"review.json").exists()
