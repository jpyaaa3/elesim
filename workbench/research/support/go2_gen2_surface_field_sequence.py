"""Stage-three Sim-only sequence, driven by immutable per-batch decisions.

The caller holds the same device lock for capture and scoring. The registrar
sees both unexpanded splits once, after the public evidence passes. Separate
processes handle plan expansion, acquisition, scoring and independent replay.
"""
from pathlib import Path
import os

from ..analysis.go2_gen2_public_record import frozen
from ..analysis.go2_gen2_surface_field_admission import advance, authorized, preflight
from ..analysis.go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from ..experiments.go2_gen2_surface_field_roles import FIELD_RECEIPT, check_panel
from ..experiments.go2_gen2_surface_roles import V15_RECEIPT
from .go2_gen2_stage_two_dispatch import GPUS, IMAGE, verify
from .go2_gen2_surface_evidence import specimen
from .go2_gen2_surface_field_inventory import device
from .go2_gen2_surface_field_source import STUDIES
from .go2_gen2_surface_field_registration import (
    RECEIPT, _verified_history, batches, build, registered,
)
from .go2_gen2_surface_field_worker import stage
from .go2_gen2_surface_public import RECORD

TAG = "toe259f"
ORDER = tuple(batches())
SPLIT = sum(b.split == "A" for b in ORDER)


def _link(source, destination):
    require(source.is_file() and not source.is_symlink(), "indirect field input")
    if not destination.exists():
        os.link(source, destination)
    require(not destination.is_symlink() and destination.samefile(source), "different field input")


def _plant(source, root, prior, *, tag=TAG):
    """Use the same native engine and lock inode under a separate study root."""
    study = STUDIES[tag]
    require(source.parent == root.parent and source != root
            and all(p.is_dir() and not p.is_symlink() for p in (source, root))
            and GPUS[prior["gpu_uuid"]] == study.gpu and prior["screen"] == study.screen,
            "different study location or selected reference")
    engine = (source/"engine-input").resolve(strict=True)
    require(engine.is_dir(), "missing native engine")
    (root/"engine-input").symlink_to(engine, target_is_directory=True)
    _link(source/study.lock, root/study.lock)
    base = Path("jobs-"+prior["screen"])/"optimized"
    manifest = verify(source/base)
    executor = manifest["executor"]
    require(manifest["accepted"] and manifest["complete"]
            and executor["gpu_uuid"] == prior["gpu_uuid"]
            and executor["roles"]["sim"]["image_id"] == IMAGE, "different reference executor")
    record = base/"work/trials/engine.json"
    (root/record).parent.mkdir(parents=True)
    _link(source/record, root/record)


def _approvals(root, count):
    require(type(count) is int and 0 <= count <= len(ORDER), "invalid field position")
    folder = root/"approvals"
    paths = [folder/f"{i:02d}.json" for i in range(count+1)]
    require(not folder.is_symlink() and set(folder.iterdir()) == set(paths)
            and all(p.is_file() and not p.is_symlink() for p in paths), "incomplete field prefix")
    return paths


def _bound(source, root, binding):
    tag = binding["controller"]
    require(tag in STUDIES and binding["device"]["controller"] == tag
            and binding["promote"] is False and binding["training"] is False
            and root.parent == source.parent and root != source
            and not source.is_symlink() and not root.is_symlink()
            and GPUS[binding["device"]["gpu_uuid"]] == STUDIES[tag].gpu
            and binding["device"]["screen"] == STUDIES[tag].screen, "wrong field binding")
    study = STUDIES[tag]
    history = source/study.history
    checked_path(history, "review.ok", binding["history"])
    checked_path(root, "registration.json", binding["device"]["registration_sha256"])
    checked_path(root, RECEIPT, binding["device"]["receipt_sha256"])
    require(FIELD_RECEIPT.samefile(root/RECEIPT)
            and not FIELD_RECEIPT.is_symlink() and not V15_RECEIPT.is_symlink()
            and V15_RECEIPT.samefile(source/study.certificate/RECORD)
            and fingerprint(V15_RECEIPT) == binding["actors"]
            and (root/"engine-input").samefile(source/"engine-input")
            and (root/study.lock).samefile(source/study.lock),
            "changed field receipts, engine or shared device lock")


def initialize(source, root, history_pin, *, tag=TAG):
    """Open the field exactly once. Neither manifest grants physical access."""
    source, root = Path(source), Path(root)
    require(not root.exists() and not root.is_symlink() and root.parent == source.parent,
            "field directory already exists or is elsewhere")
    require(tag in STUDIES, "unknown field study")
    study = STUDIES[tag]
    history, excluded_pin = _verified_history(source, history_pin, brake=study.brake)
    require(history["controller"] == tag and history["promote"] is False, "wrong support choice")
    _, prior = specimen(source, tag)
    registration, receipt = build(root, root=source, history_pin=history_pin, brake=study.brake)
    _plant(source, root, prior, tag=tag)
    _link(source/study.certificate/RECORD, V15_RECEIPT)
    _link(root/RECEIPT, FIELD_RECEIPT)
    first = stage(source, tag, root, ORDER[0])
    paths, proof = device(source, tag, first, registration_sha256=registration,
                          receipt_sha256=receipt)
    initial = preflight(root, device=proof, history_pin=history_pin, history=history,
                        excluded_pin=excluded_pin)
    require(initial["next_trial"] == ORDER[0].name and not initial["stop"]
            and not initial["promote"] and not initial["inputs"], "unexpected first batch")
    (root/"approvals").mkdir()
    frozen(root/"approvals/00.json", initial)
    binding = dict(history=history_pin, actors=fingerprint(V15_RECEIPT), device=proof, paths=paths,
                   controller=tag, training=False, promote=False, first=fingerprint(root/"approvals/00.json"))
    _bound(source, root, binding)
    frozen(root/"binding.json", binding)
    return fingerprint(root/"binding.json")


def _load(source, root, pin, n):
    bound = read(checked_path(root, "binding.json", pin))
    _bound(source, root, bound)
    paths = _approvals(root, n)
    require(fingerprint(paths[0]) == bound["first"], "different initial approval")
    return bound, (paths[-1], fingerprint(paths[-1]))


def _proof(source, root, binding, batch):
    proof = binding["device"]
    paths, active = device(source, binding["controller"], root/batch.name,
                           registration_sha256=proof["registration_sha256"],
                           receipt_sha256=proof["receipt_sha256"])
    require(paths == binding["paths"] and active == proof, "different actor or field assembly")


def _checked_order(root, binding, authorization, n):
    proof = binding["device"]
    name, completed = authorized(root, device=proof, history_pin=binding["history"],
                                  authorization=authorization)
    require(n < len(ORDER) and name == ORDER[n].name and len(completed) == n,
            "different authorized batch")
    if n >= SPLIT:
        _permission(root, binding, SPLIT)
    return ORDER[n]


def _permission(root, binding, count):
    report = root/"split-A.json"
    require(count == SPLIT and report.is_file() and not report.is_symlink(), "missing direct A replay")
    review = read(report)
    pins = {f"approvals/{i:02d}.json": fingerprint(root/f"approvals/{i:02d}.json")
            for i in range(count+1)}
    boundary = read(root/f"approvals/{count:02d}.json")
    require(review["can_enter_B"] is True and review["motion_passed"] is False
            and review["next_action"] == "evaluate_B" and review["promote"] is False
            and review["final_accepted"] is False and review["retention_required"] is True
            and review["stop"] is False and review["analysis_only"] is True
            and review["executed"] == 8*count and review["physical_runs"] == 72*count
            and review["approval_pins"] == pins
            and all(review[k] == boundary[k] for k in ("inputs", "splits"))
            and review["binding"] == digest(binding)
            and review["prefix"] == list(pins.values()), "A replay did not authorize B")


def prepare(source, root, pin, n):
    """Only a checked prefix may receive the next physical plan."""
    bound, approval = _load(source, root, pin, n)
    batch = _checked_order(root, bound, approval, n)
    work = root/batch.name
    job = root/("jobs-"+batch.name)
    require(not job.exists() and not job.is_symlink(), "refusing a repeated physical batch")
    if not (work/"workbench").exists():
        stage(source, bound["controller"], root, batch)
    _proof(source, root, bound, batch)
    rows = registered(work, registration_sha256=bound["device"]["registration_sha256"],
                      history_pin=bound["history"], weights=bound["paths"], authorization=approval)
    require(len(rows) == 72, "incomplete nine-role plan")
    check_panel([dict(c, boot=True) for c in rows])
    target = work/"plans/d2.json"
    require(not target.is_symlink(), "indirect field plan")
    frozen(target, rows)
    details = dict(binding=pin, index=n, trial=batch.name, authorization=approval[1],
                   plan=fingerprint(target), training=False, promote=False)
    frozen(work/"capture.json", details)
    return batch.name, fingerprint(work/"capture.json")


def score(source, root, pin, n):
    """A scorer interruption must not cause an already acquired job to run again."""
    bound, approval = _load(source, root, pin, n)
    batch = _checked_order(root, bound, approval, n)
    _proof(source, root, bound, batch)
    record = root/batch.name/"capture.json"
    evidence = root/("jobs-"+batch.name)
    state = read(evidence/"state.json")
    verified = state["verified"]
    require(state["binding"] == pin and state["approval"] == approval[1]
            and state["capture"] == fingerprint(record)
            and state["gpu"] == bound["device"]["gpu_uuid"]
            and state["training"] is state["promote"] is False
            and verified["manifest"] == fingerprint(evidence/"optimized/manifest.json")
            and verified["result"] == fingerprint(evidence/"optimized/work/trials/receipt.json"),
            "capture or physical evidence changed")
    result = advance(root, source=source, device=bound["device"], paths=bound["paths"],
                     history_pin=bound["history"], authorization=approval)
    require(result["executed"] == 8*(n+1) and result["physical_runs"] == 72*(n+1)
            and not result["promote"], "wrong field count")
    frozen(root/f"approvals/{n+1:02d}.json", result)
    return result


def replay(source, root, pin, n):
    """Reconstruct the physical evidence independently at A, at B or on first rejection."""
    from ..analysis.go2_gen2_surface_field_review import review
    bound, _ = _load(source, root, pin, n)
    paths = _approvals(root, n)
    report = review(root, source=source, device=bound["device"], paths=bound["paths"],
                    history_pin=bound["history"], approvals=[read(p) for p in paths])
    report.update(binding=digest(bound), prefix=[fingerprint(p) for p in paths])
    name = "split-A.json" if report["can_enter_B"] else "review.json"
    frozen(root/name, report)
    return report
