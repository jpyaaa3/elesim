"""Verify explicit stage-two requalification without relabelling the old dry run."""
from dataclasses import replace

import pytest

from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint
from workbench.research.support import go2_gen2_surface_admission as gate
from workbench.tests.research.support.test_go2_gen2_surface_admission import (
    delivered, floor, receipt, write,
)


def physical(worker):
    return {k: gate.inventory(worker/p) for k, p in gate.PATHS.items()}


def motion(selector):
    receipt(selector, "complete-motion.ok", ("approval.json", "result.json",
                                              "development-24.json", "retention-10.json"))


def seal(review):
    receipt(review, "review.ok", ["completed/"+n for n in (
        "promotion.json", "scenes.jsonl", "scores.jsonl", "pairs.jsonl")])


def field(delivered, monkeypatch, prefix):
    base, _, _ = delivered
    root = base/"go2-gen2-v2"
    bound = prefix == "bound320"
    brace = prefix == "brace355"
    joint = prefix == "joint413"
    buffer = prefix == "buffer370"
    suffix, admit, audit = {
        "joint413": ("413", "416", "417"),
        "buffer370": ("370", "373", "374"),
        "brace355": ("355", "361", "362"),
        "bound320": ("320", "324", "325"),
    }.get(prefix, ("248", "253", "254"))
    stage2 = root.with_name("go2-gen2-v2-field"+suffix)
    root.mkdir()
    stage2.mkdir()
    for path in base.iterdir():
        if path in (stage2, root):
            continue
        target = stage2 if path.name.startswith(("jobs-dev2", "jobs-keep2")) else root
        path.rename(target/path.name)
    worker = root/"worker"
    selector = stage2/"select"
    review = root/("v2-seal"+audit)
    (root/"v2-select224").rename(selector)
    (root/"v2-review225").rename(review)
    (selector/"run.rc").rename(root/"run.rc")
    write(root/("v2-admit"+admit)/"run.rc", "0")
    monkeypatch.setitem(gate.PATHS, "research", "experiments")
    rel = "experiments/"+gate.BRAKE
    write(worker/rel, "original")
    write(root/"surface231"/rel, "original")
    write(worker/"experiments/other.py", "unchanged")
    dry, check = root/"v2-audit231", root/"v2-check232"
    data = gate.read(dry/"checked.json")
    for plan in data["plans"].values():
        plan["digest"] = gate.digest([physical(worker), plan["uuid"], gate.IMAGE])
    write(dry/"checked.json", data)
    receipt(dry, "preflight.ok", ("files.sha256", "checked.json"))
    receipt(check, "upstream.ok", ("../v2-audit231/preflight.ok", "../v2-audit231/checked.json"))
    monkeypatch.setattr(gate, "PREFLIGHT", receipt(check, "review.ok", ("upstream.ok",)))
    registration = write(stage2/"registration.json", {"fresh": True})
    if brace or buffer or joint:
        pins = {"joint413": gate.JOINT_PREFLIGHT, "buffer370": gate.BUFFER_PREFLIGHT,
                "brace355": gate.BRACE_PREFLIGHT}[prefix]
        for name in pins:
            write(root/name/"run.rc", "0")
            monkeypatch.setitem(pins, name, write(root/name/"preflight.ok", name))
        bank = root/next(name for name in pins if name.startswith("v2-bank"))
        write(bank/"summary.json", dict(inventory=gate.BRACE_INVENTORY, previous=gate.BOUND_REGISTRATION,
              registration=registration, excluded=1220, changed=40, untouched=152,
              physical=0, training=False, promote=False))
        write(bank/"bank/registration.json", {"fresh": True})
        receipt(bank, "registered.ok", ("preflight.ok", "summary.json", "bank/registration.json"))
    else:
        monkeypatch.setattr(gate, "BOUND_REGISTRATION" if bound else "FIELD_REGISTRATION", registration)
    brake = gate.FIELD_BRAKES[prefix]
    pin = write(root/brake.source/rel, prefix)
    write(worker/rel, prefix)
    auth = gate.read(selector/"approval.json")
    gpu = data["plans"]["bow223" if prefix == "first248" else "arc222"]["uuid"]
    auth.update(screen=prefix+"arm", stage=2, criteria_version=2, gpu_uuid=gpu,
                registration_sha256=registration, screen_bundle=prefix+"-physical",
                decisions={prefix+"arm": "test"})
    identity = write(root/brake.identity, auth)
    monkeypatch.setitem(gate.FIELD_BRAKES, prefix,
                        replace(brake, sha256=pin, identity_sha256=identity))
    approval = write(selector/"approval.json", auth)
    if bound:
        monkeypatch.setattr(gate, "BOUND_APPROVAL", approval)
    write(selector/"selected", prefix+" "+approval)
    result = gate.read(selector/"result.json")
    write(selector/"result.json", dict(result, approval=approval))
    for path in (selector/"development-24.json", selector/"retention-10.json",
                 review/"completed/promotion.json"):
        record = gate.read(path)
        record.update(approval_sha256=approval, gpu_uuid=gpu, bundle=auth["screen_bundle"],
                      registration_sha256=registration)
        if "subtests" in record:
            record.update(subtests=auth["decisions"])
        write(path, record)
    motion(selector)
    seal(review)
    return root, worker, selector, review, approval


@pytest.mark.parametrize("prefix", ["first248", "smooth248", "bound320", "brace355", "buffer370", "joint413"])
def test_requalified_brake_keeps_bow_parents_on_both_gpus(delivered, monkeypatch, prefix):
    root, worker, selector, review, pin = field(delivered, monkeypatch, prefix)
    for device, screen in ((1, "bow223tip"), (2, "arc222tip")):
        before = gate.preflight_field(root, worker, device, prefix)
        assert before["source"] == "bow223" and before["screen"] == screen
        assert before["physical_sha256"] == gate.digest([physical(worker), before["gpu_uuid"], gate.IMAGE])
        assert gate.GPUS[before["gpu_uuid"]] == device
        assert all(fingerprint(p) == before["weights"][s] for s, p in before["parents"].items())
        assert "approval_sha256" not in before and "promotion_sha256" not in before
        assert gate.admit_field(root, worker, device, prefix, pin) == dict(
            before, approval_sha256=pin, promotion_sha256=fingerprint(review/"completed/promotion.json"))
    with pytest.raises(ValueError):
        gate.preflight(root, worker, 1, "bow223")
    with pytest.raises(ValueError):
        gate.admit_field(root, worker, 1, prefix, gate.SELECTION)
    with pytest.raises(ValueError):
        gate.admit_field(root, worker, 1, "first248" if prefix == "smooth248" else "smooth248", pin)


@pytest.mark.parametrize("file", ["v2-admit361/run.rc", "v2-seal362/run.rc", "v2-bank358/run.rc",
                                  "v2-bank358/bank/registration.json", "v2-static351/static3510.json",
                                  "v2-admit361/preflight.ok", "v2-seal362/preflight.ok",
                                  "../go2-gen2-v2-field355/registration.json"])
def test_brace_requires_replacement_and_complete_motion(delivered, monkeypatch, file):
    root, worker, _, _, pin = field(delivered, monkeypatch, "brace355")
    (root/file).write_text("3")
    with pytest.raises(ValueError):
        gate.admit_field(root, worker, 1, "brace355", pin)


@pytest.mark.parametrize("file", ["v2-admit373/run.rc", "v2-seal374/run.rc", "v2-bank372/run.rc",
                                  "v2-bank372/bank/registration.json", "v2-static367/static3670.json",
                                  "v2-admit373/preflight.ok", "v2-seal374/preflight.ok",
                                  "../go2-gen2-v2-field370/registration.json"])
def test_buffer_cannot_use_brace_evidence(delivered, monkeypatch, file):
    root, worker, _, _, pin = field(delivered, monkeypatch, "buffer370")
    for name in gate.BRACE_PREFLIGHT:
        write(root/name/"run.rc", "0")
    (root/file).write_text("3")
    with pytest.raises(ValueError):
        gate.admit_field(root, worker, 2, "buffer370", pin)


@pytest.mark.parametrize("file", ["v2-admit416/run.rc", "v2-seal417/run.rc", "v2-bank415/run.rc",
                                  "v2-bank415/bank/registration.json", "v2-static411/static4110.json",
                                  "v2-admit416/preflight.ok", "v2-seal417/preflight.ok",
                                  "../go2-gen2-v2-field413/registration.json"])
def test_joint_cannot_use_buffer_evidence(delivered, monkeypatch, file):
    root, worker, _, _, pin = field(delivered, monkeypatch, "joint413")
    for name in gate.BUFFER_PREFLIGHT:
        write(root/name/"run.rc", "0")
    (root/file).write_text("3")
    with pytest.raises(ValueError):
        gate.admit_field(root, worker, 2, "joint413", pin)


def test_brace_rejects_relabelled_previous_panel(delivered, monkeypatch):
    root, worker, _, _, pin = field(delivered, monkeypatch, "brace355")
    bank = root/"v2-bank358"
    write(bank/"summary.json", dict(gate.read(bank/"summary.json"), changed=32, untouched=160))
    receipt(bank, "registered.ok", ("preflight.ok", "summary.json", "bank/registration.json"))
    with pytest.raises(ValueError, match="different replacement"):
        gate.admit_field(root, worker, 2, "brace355", pin)


@pytest.mark.parametrize("file", ["v2-admit324/run.rc", "v2-seal325/run.rc",
                                   "../go2-gen2-v2-field320/registration.json",
                                   "v2-legacy317/legacy317a.json"])
def test_bound_requires_its_own_completed_study(delivered, monkeypatch, file):
    root, worker, _, _, pin = field(delivered, monkeypatch, "bound320")
    write(root/"v2-admit253/run.rc", "0")
    (root/file).write_text("3")
    with pytest.raises(ValueError):
        gate.admit_field(root, worker, 2, "bound320", pin)


@pytest.mark.parametrize("file", [
    "surface231/experiments/go2_repair_finish.py", "worker/experiments/other.py",
    "launch243/experiments/go2_repair_finish.py", "worker/experiments/go2_repair_finish.py",
    "worker/model", "v2-admit253/run.rc", "v2-seal254/run.rc", "v2-retry244/retry244a.json",
    "v2-audit231/226101-floor.json", "v2-check232/run.rc",
    "jobs-upper112-edge-dr226101/optimized/work/trials/results/dr226101-v9.npz",
    "../go2-gen2-v2-field248/registration.json", "../go2-gen2-v2-field248/jobs-keep2-09/transport.json",
    "../go2-gen2-v2-field248/select/selected", "../go2-gen2-v2-field248/select/result.json",
])
def test_field_input_drift(delivered, monkeypatch, file):
    root, worker, _, _, pin = field(delivered, monkeypatch, "first248")
    write(root/file, "3")
    with pytest.raises(ValueError):
        gate.admit_field(root, worker, 2, "first248", pin)


@pytest.mark.parametrize("item", ["incomplete", "unsafe", "wrong parent", "no promotion"])
def test_reissued_field_review_does_not_hide_failure(delivered, monkeypatch, item):
    root, worker, _, review, pin = field(delivered, monkeypatch, "smooth248")
    path = review/"completed/promotion.json"
    report = gate.read(path)
    if item == "incomplete":
        report["splits"]["B"]["226101"]["direction"]["WQ"]["executed"] -= 1
    elif item == "unsafe":
        report["splits"]["retention"]["226102"]["unsafe"] = ["WE"]
    elif item == "wrong parent":
        report["weights"]["dr226101"] = report["weights"]["dr226102"]
    else:
        report["promote"] = False
    write(path, report)
    seal(review)
    with pytest.raises(ValueError):
        gate.admit_field(root, worker, 1, "smooth248", pin)
