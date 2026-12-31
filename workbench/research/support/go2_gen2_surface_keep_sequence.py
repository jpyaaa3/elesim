"""Recheck preserved successes on the original stage-two device with the registered field actors.

Each physics batch needs the decision for the immediately preceding prefix.
A separate process reproduces that prefix from the raw evidence after a
rejection or the final batch. Neither outcome grants promotion.
"""
from pathlib import Path

from ..analysis.go2_gen2_public_record import frozen
from ..analysis.go2_gen2_surface_keep_gate import summarize
from ..analysis.go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from ..experiments.go2_gen2_surface_keep_roles import KEEP_RECEIPT, check_panel, expand
from ..experiments.go2_gen2_surface_roles import V15_RECEIPT
from .go2_gen2_stage_two_dispatch import GPUS, IMAGE, inventory, physical_inputs, verify
from .go2_gen2_surface_admission import _receipt
from .go2_gen2_surface_field_registration import _verified_history
from .go2_gen2_surface_field_sequence import _link
from .go2_gen2_surface_keep_registration import (
    CONTROLLER, RECEIPT, _verified_recipe, _worker_record, build, group, replay_for,
)
from .go2_gen2_surface_public import RECORD, actors


FIELD_DRY = "688d276f36346cc7382969cc26a7de44422e07bbb0ac66ccccb42ae5e872f702"
JOINT_DRY = "a5b2d87e4a6d524745674b013b15cefd1831c0ad6e8891f0af1d4bbe26a2f4f1"
BUFFER_DRY = "1cb6780b444de0ee268e359160a42c29896b4ed19668dbf534116ccd0e669e17"


def _field(source, pin, replay):
    kit = source/("v2-"+replay.field)
    dry = {"toe259f": FIELD_DRY, "toe370": BUFFER_DRY, "toe413": JOINT_DRY}[replay.tag]
    checked_path(kit, "preflight.ok", dry)
    require((kit/"registration.ok").is_file() and not (kit/"registration.ok").is_symlink(),
            "unconfirmed field registration")
    field = source.with_name("go2-gen2-v2-"+replay.field)
    bound = read(checked_path(field, "binding.json", pin))
    device = bound["device"]
    require(not field.is_symlink() and not kit.is_symlink()
            and GPUS[device["gpu_uuid"]] == replay.study.gpu
            and device["controller"] == bound["controller"] == replay.tag
            and bound["training"] is bound["promote"] is False
            and checked_path(source/replay.study.certificate, RECORD, bound["actors"]).is_file(),
            "different field registration")
    checked_path(field, "registration.json", device["registration_sha256"])
    approval = read(checked_path(field, "approvals/00.json", bound["first"]))
    require(approval["stop"] is approval["promote"] is False
            and approval["bundle"] == device["screen_bundle"] and not approval["inputs"],
            "no positive initial field decision")
    return bound


def _inputs(source, root, bound):
    replay = replay_for(bound["controller"])
    prior = source.with_name("go2-gen2-v2-"+replay.prior)
    require(source.parent == root.parent and len({source, prior, root}) == 3
            and all(p.is_dir() and not p.is_symlink() for p in (source, root, prior)),
            "wrong retention location")
    lock = replay.lock
    engine = (prior/"engine-input").resolve(strict=True)
    public_engine = (source/"engine-input").resolve(strict=True)
    require(engine.is_dir() and public_engine.is_dir() and inventory(engine) == inventory(public_engine)
            and (source/lock).samefile(prior/lock), "different lock or engine")
    (root/"engine-input").symlink_to(engine, target_is_directory=True)
    _link(prior/lock, root/lock)
    base = Path("jobs-"+replay.screen)/"optimized"
    manifest = verify(prior/base)
    executor = manifest["executor"]
    require(manifest["accepted"] and manifest["complete"]
            and GPUS[executor["gpu_uuid"]] == replay.gpu and executor["roles"]["sim"]["image_id"] == IMAGE,
            "wrong retention reference")
    record = base/"work/trials/engine.json"
    (root/record).parent.mkdir(parents=True)
    _link(prior/record, root/record)
    _link(checked_path(source/replay.study.certificate, RECORD, bound["actors"]), root/RECORD)
    _link(root/RECORD, V15_RECEIPT)
    _link(root/RECEIPT, KEEP_RECEIPT)


def _origin(source, field_pin, replay):
    bound = _field(source, field_pin, replay)
    history, _ = _verified_history(source, bound["history"], brake=replay.study.brake)
    tag = history["controller"]
    paths = actors(source, tag)
    require(tag == replay.tag and history["promote"] is False and paths == bound["paths"]
            and {k: fingerprint(Path(p)) for k, p in paths.items()} == bound["device"]["weights"],
            "different actor set")
    pins = _receipt(source/replay.study.history, "review.ok", pin=bound["history"])
    return bound, pins[f"../{replay.keep}/review.ok"]


def _decision(binding, recipe, scores, inputs):
    order = binding["order"]
    n = len(inputs)
    require(len(order) == len(set(order)) and n <= len(order)
            and set(inputs) == set(order[:n]), "nonsequential retention")
    report = summarize(recipe, scores)
    require(report["executed"] == len(scores)
            and (report["missing"] == 0) == (n == len(order))
            and report["physical_runs"] == len(scores)*9
            and report["retained"] == (not report["stop"] and n == len(order))
            and report["final_accepted"] is report["promote"] is False, "wrong replay count")
    trial = order[n] if not report["stop"] and n < len(order) else None
    return dict(report, inputs=inputs.copy(), next_trial=trial, field=binding["field"],
                bundle=binding["device"]["screen_bundle"], weights=binding["device"]["weights"])


def initialize(source, root, field_pin, *, tag=CONTROLLER):
    from .go2_gen2_surface_keep_worker import install
    require(root.parent == source.parent and not root.exists() and not root.is_symlink(),
            "refusing an existing replay")
    replay = replay_for(tag)
    bound, keep = _origin(source, field_pin, replay)
    weights = bound["device"]["weights"]
    registration, receipt = build(root, source=source, keep_pin=keep, weights=weights, tag=tag)
    registry = read(checked_path(root, "registration.json", registration))
    recipe = read(checked_path(source/replay.keep, "recipe.json", registry["recipe_sha256"]))
    _inputs(source, root, bound)
    order = sorted(registry["plans"])
    require(order and order == [f"keep3-{i:03d}" for i in range(len(order))], "wrong replay order")
    device = install(source, root, order[0])
    require(device["controller"] == replay.tag and device["screen"] == replay.screen
            and GPUS[device["gpu_uuid"]] == replay.gpu and device["weights"] == weights
            and device["registration_sha256"] == registration and device["receipt_sha256"] == receipt,
            "different replay device or receipt")
    binding = dict(device=device, field=field_pin, keep=keep, paths=bound["paths"], order=order,
                   actors=bound["actors"], training=False, promote=False)
    start = _decision(binding, recipe, {}, {})
    require(start["next_trial"] == order[0], "no authorized replay")
    (root/"approvals").mkdir()
    frozen(root/"approvals/000.json", start)
    binding["first"] = fingerprint(root/"approvals/000.json")
    frozen(root/"binding.json", binding)
    return fingerprint(root/"binding.json"), len(order)


def _load(source, root, pin, n, *, independent=False):
    binding = read(checked_path(root, "binding.json", pin))
    order = binding["order"]
    require(type(n) is int and 0 <= n <= len(order)
            and not source.is_symlink() and not root.is_symlink()
            and source.parent == root.parent and root != source
            and binding["training"] is binding["promote"] is False, "wrong replay prefix")
    device = binding["device"]
    replay = replay_for(device["controller"])
    bound = _field(source, binding["field"], replay)
    registration = device["registration_sha256"]
    registry = read(checked_path(root, "registration.json", registration))
    receipt = checked_path(root, RECEIPT, device["receipt_sha256"])
    record = checked_path(root, RECORD, binding["actors"])
    require(device["screen"] == replay.screen and GPUS[device["gpu_uuid"]] == replay.gpu
            and registry["controller"] == device["controller"] == replay.tag
            and device["weights"] == bound["device"]["weights"] == registry["weights"]
            and binding["paths"] == bound["paths"] and binding["actors"] == bound["actors"]
            and registry["keep_sha256"] == binding["keep"] and order == sorted(registry["plans"])
            and read(receipt) == _worker_record(registry, registration)
            and not V15_RECEIPT.is_symlink() and not KEEP_RECEIPT.is_symlink()
            and V15_RECEIPT.samefile(record) and KEEP_RECEIPT.samefile(receipt)
            and record.samefile(source/replay.study.certificate/RECORD)
            and (root/"engine-input").samefile(source.with_name("go2-gen2-v2-"+replay.prior)/"engine-input")
            and (root/replay.lock).samefile(source/replay.lock),
            "changed binding or replay receipts")
    checked_path(source/replay.keep, "review.ok", binding["keep"])
    recipe = read(checked_path(source/replay.keep, "recipe.json", registry["recipe_sha256"]))
    batches = group(recipe)
    require(list(batches) == order, "different retention grouping")
    if independent:
        origin, keep = _origin(source, binding["field"], replay)
        recomputed, recipe_pin = _verified_recipe(source, keep, tag=replay.tag)
        require(origin == bound and binding["keep"] == keep and recipe_pin == registry["recipe_sha256"]
                and digest(recipe) == digest(recomputed), "different original selection")
    folder = root/"approvals"
    approvals = [folder/f"{k:03d}.json" for k in range(n+1)]
    require(not folder.is_symlink() and set(folder.iterdir()) == set(approvals)
            and all(p.is_file() and not p.is_symlink() for p in approvals)
            and fingerprint(approvals[0]) == binding["first"], "incomplete retention prefix")
    return binding, recipe, batches, registry, approvals


def _catalog(root, trial, cases, registry):
    panel = read(checked_path(root, f"{trial}/plans/public.json", registry["plans"][trial]))
    require(digest(panel) == digest(cases), "changed retention cases")
    return panel


def _evidence(root, pin, binding, trial, approval):
    path = root/("jobs-"+trial)
    state_pin = fingerprint(path/"state.json")
    state = read(checked_path(path, "state.json", state_pin))
    verified = state["verified"]
    record = root/trial/"capture.json"
    packet = read(checked_path(root, trial+"/capture.json", state["capture"]))
    device = binding["device"]
    require(state["approval"] == packet["authorization"] == fingerprint(approval)
            and state["binding"] == packet["binding"] == pin
            and state["gpu"] == device["gpu_uuid"]
            and state["training"] is state["promote"] is False
            and packet["index"] == binding["order"].index(trial) and packet["trial"] == trial
            and packet["training"] is packet["promote"] is False
            and packet["plan"] == fingerprint(record.parent/"plans/d2.json")
            and verified["manifest"] == fingerprint(path/"optimized/manifest.json")
            and verified["result"] == fingerprint(path/"optimized/work/trials/receipt.json"),
            "unbound retention evidence")
    return dict(binding=pin, capture=state["capture"], state_sha256=state_pin, plan=packet["plan"])


def _collect(source, root, pin, binding, trial, cases, approval):
    from ..analysis.go2_gen2_surface_keep_audit import audit
    identity = _evidence(root, pin, binding, trial, approval)
    device = binding["device"]
    physical_inputs(root/trial, binding["paths"], device)
    report = audit(source, root, trial, cases, device, binding["paths"])
    require(report["plan"] == identity["plan"]
            and report["weights"] == device["weights"] and report["promote"] is False
            and set(report["scores"]) == {c["name"] for c in cases}, "different audited cases")
    return dict(report, **identity)


def _prefix(source, root, pin, n, *, independent=False):
    binding, recipe, batches, registry, approvals = _load(
        source, root, pin, n, independent=independent)
    inputs, scores = {}, {}
    current = _decision(binding, recipe, scores, inputs)
    for i, approval in enumerate(approvals):
        require(digest(read(approval)) == digest(current), "different retention decision")
        if i == n:
            break
        trial = binding["order"][i]
        require(not current["stop"] and current["next_trial"] == trial,
                "unexpected execution after rejection")
        cases = _catalog(root, trial, batches[trial], registry)
        name = f"jobs-{trial}/transport.json"
        expected = read(approvals[i+1])["inputs"][trial]
        report = read(checked_path(root, name, expected))
        if independent:
            rebuilt = _collect(source, root, pin, binding, trial, cases, approval)
            require(digest(rebuilt) == digest(report), "independent physical replay mismatch")
        else:
            identity = _evidence(root, pin, binding, trial, approval)
            require(all(report[k] == value for k, value in identity.items()), "changed physical evidence")
        require(report["binding"] == pin and report["weights"] == binding["device"]["weights"]
                and report["trial"] == trial and report["gpu_uuid"] == binding["device"]["gpu_uuid"]
                and report["bundle"] == binding["device"]["screen_bundle"]
                and report["training"] is report["promote"] is report["final_accepted"] is False
                and set(report["scores"]) == {c["name"] for c in cases}
                and scores.keys().isdisjoint(report["scores"]), "reused or substituted scores")
        inputs[trial] = expected
        scores.update(report["scores"])
        current = _decision(binding, recipe, scores, inputs)
    return binding, recipe, batches, registry, approvals, scores, current


def _next(source, root, pin, n):
    data = _prefix(source, root, pin, n)
    binding, recipe, batches, registry, approvals, scores, current = data
    trial = current["next_trial"]
    require(not current["stop"] and n < len(batches) and trial == binding["order"][n],
            "retention not authorized")
    cases = _catalog(root, trial, batches[trial], registry)
    return binding, recipe, approvals[-1], scores, current["inputs"], trial, cases


def prepare(source, root, pin, n):
    from .go2_gen2_surface_keep_worker import install
    binding, _, approval, _, _, trial, cases = _next(source, root, pin, n)
    job, work = root/("jobs-"+trial), root/trial
    require(not job.exists() and not job.is_symlink(), "refusing repeated physics")
    if not (work/"workbench").exists():
        require(install(source, root, trial) == binding["device"], "changed worker")
    physical_inputs(work, binding["paths"], binding["device"])
    rows = expand(cases, binding["paths"], trial=trial)
    require(len(rows) == 9*len(cases), "incomplete nine-role plan")
    check_panel(rows)
    check_panel([dict(c, boot=True) for c in rows])
    target = work/"plans/d2.json"
    packet = work/"capture.json"
    require(not target.is_symlink() and not packet.is_symlink(), "indirect retry")
    frozen(target, rows)
    frozen(packet, dict(index=n, binding=pin, authorization=fingerprint(approval), trial=trial,
                        plan=fingerprint(target), training=False, promote=False))
    return trial, fingerprint(packet)


def score(source, root, pin, n):
    binding, recipe, approval, scores, inputs, trial, cases = _next(source, root, pin, n)
    report = _collect(source, root, pin, binding, trial, cases, approval)
    target = root/("jobs-"+trial)/"transport.json"
    scores.update(report["scores"])
    # Validate every role before publishing a replay record. An incomplete
    # scorer result must not block a corrected read of the same acquisition.
    inputs[trial] = None
    result = _decision(binding, recipe, scores, inputs)
    frozen(target, report)
    result["inputs"][trial] = fingerprint(target)
    frozen(root/f"approvals/{n+1:03d}.json", result)
    return result


def replay(source, root, pin, n):
    *_, approvals, _, current = _prefix(source, root, pin, n, independent=True)
    require(n > 0 and current["next_trial"] is None
            and current["stop"] != current["retained"], "unfinished replay")
    report = dict(current, binding=pin, prefix=[fingerprint(p) for p in approvals],
                  independently_rescored=True, field_review_required=True)
    frozen(root/"review.json", report)
    return report
